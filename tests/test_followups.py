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
