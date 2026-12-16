import unittest
from unittest.mock import patch

from fastapi import BackgroundTasks

from api.routers.search import query
from api.schemas import QueryRequest
from pipeline.search.followups import build_followups


def event(n, summary):
    return {
        "id": n, "video_id": "test-video", "summary": summary,
        "start_time": n * 10, "end_time": n * 10 + 3, "confidence": 0.9,
        "source_frames": [{
            "frame_id": f"f{n}", "timestamp": n * 10,
            "s3_key": f"frames/test-video/test-video_000_frame_{n * 10}.jpg",
        }],
    }


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            event(1, "강아지가 물을 마셔요"),
            event(2, "강아지가 거실에서 걸어가요"),
            event(3, "강아지가 물을 마셔요"),
            event(4, "강아지가 바닥에 누워요"),
        ]
        self.response = {"query": "물 마시는 장면 보여줘", "results": [
            {"video_id": "test-video", "source_event_id": 3, "s3_key": self.events[2]["source_frames"][0]["s3_key"]}
        ]}
        for module in ("pipeline.search.followups", "pipeline.search.rag_chain", "db.behavior_events"):
            mock = patch(module + ".get_behavior_events_for_aggregation", return_value=self.events)
            mock.start()
            self.addCleanup(mock.stop)

    def test_query_and_all_three_clicks_stay_on_recording_and_correct_episode(self):
        hours = {"start_hour": 0, "end_hour": 24}
        with patch("pipeline.search.rag_chain.run_rag_query",
                   return_value={**self.response, "used_llm": False, "answer": "물을 마셔요."}):
            response = query(QueryRequest(query=self.response["query"], time_range=hours), BackgroundTasks())
        items = response["followups"]
        self.assertEqual(len({item["query"] for item in items}), 3)
        answers = []
        for item in items:
            self.assertEqual(item["video_id"], "test-video")
            self.assertEqual(item["time_range"], hours)
            answer = query(QueryRequest(**item), BackgroundTasks())
            self.assertEqual(len(answer["followups"]), 3)
            self.assertNotIn(item["query"], [q["query"] for q in answer["followups"]])
            answers.append(answer)
        self.assertEqual(answers[0]["aggregate_result"]["count"], 2)
        self.assertEqual([a["results"][0]["source_event_id"] for a in answers[1:]], [2, 4])

    def test_filtered_or_unplayable_evidence_is_not_offered(self):
        self.assertEqual(build_followups({**self.response, "recording_date": "2026-12-17"}, None), [])
        for item in self.events:
            item["source_frames"] = []
        self.assertEqual(build_followups(self.response, None), [])

    def test_frame_only_search_does_not_mix_chunks(self):
        frame = self.response["results"][0]
        del frame["source_event_id"]
        frame.update(timestamp=31, s3_key="frames/test-video/test-video_000_frame_31.jpg")
        items = build_followups(self.response, None)
        self.assertEqual([q["source_event_id"] for q in items], [None, 3, 3])
        frame["s3_key"] = "frames/test-video/test-video_001_frame_31.jpg"
        self.assertFalse(any(q["source_event_id"] for q in build_followups(self.response, None)))

    def test_first_scene_has_no_previous_question(self):
        self.response["results"][0]["source_event_id"] = 1
        items = build_followups(self.response, None)
        self.assertEqual(len(items), 3)
        self.assertFalse(any("전에는" in item["query"] for item in items))

    def test_recommendation_failure_preserves_answer(self):
        with patch("pipeline.search.rag_chain.run_rag_query",
                   return_value={**self.response, "used_llm": False, "answer": "물을 마셔요."}), \
             patch("pipeline.search.followups.get_behavior_events_for_aggregation", side_effect=RuntimeError):
            response = query(QueryRequest(query=self.response["query"]), BackgroundTasks())
        self.assertEqual(response["followups"], [])
        self.assertEqual(response["answer"], "물을 마셔요.")


class LlmFollowupTests(FollowupTests):
    """LLM 후보는 기록에 없는 이벤트·중복·검증 실패 질문을 걸러야 한다."""

    def _llm(self, items):
        import json
        from types import SimpleNamespace
        client = SimpleNamespace(responses=SimpleNamespace(
            create=lambda **kw: SimpleNamespace(output_text=json.dumps({"questions": items}))))
        return patch.dict("os.environ", {"OPENAI_API_KEY": "x"}), patch("openai.OpenAI", return_value=client)

    def _run(self, items, rag):
        env, client = self._llm(items)
        with env, client, patch("pipeline.search.rag_chain.run_rag_query", side_effect=rag):
            return build_followups(self.response, None)

    def test_verified_llm_questions_come_first_and_templates_fill_the_rest(self):
        ok = lambda q, **kw: {"results": [{"video_id": "test-video", "s3_key": "k"}]}
        items = self._run([{"query": "누워 있기 전엔 뭐 했어?", "event_id": 4},
                           {"query": "걸어간 건 언제야?", "event_id": 2},
                           {"query": "없는 장면 보여줘", "event_id": 99},
                           {"query": "누워 있기 전엔 뭐 했어?", "event_id": 4}], ok)
        self.assertEqual([i["query"] for i in items[:2]], ["누워 있기 전엔 뭐 했어?", "걸어간 건 언제야?"])
        self.assertEqual(len(items), 3)
        self.assertEqual(len({i["query"] for i in items}), 3)
        self.assertTrue(all(i["video_id"] == "test-video" for i in items))

    def test_unverified_llm_questions_are_dropped(self):
        empty = lambda q, **kw: {"results": [], "clarification": None}
        items = self._run([{"query": "누워 있기 전엔 뭐 했어?", "event_id": 4}], empty)
        self.assertNotIn("누워 있기 전엔 뭐 했어?", [i["query"] for i in items])
        self.assertEqual(len(items), 3)

    def test_llm_failure_falls_back_to_templates(self):
        def boom(q, **kw):
            raise RuntimeError
        items = self._run([{"query": "누워 있기 전엔 뭐 했어?", "event_id": 4}], boom)
        self.assertEqual(len(items), 3)

    def test_no_api_key_skips_llm(self):
        with patch.dict("os.environ", {}, clear=False) as env:
            env.pop("OPENAI_API_KEY", None)
            self.assertEqual(len(build_followups(self.response, None)), 3)
