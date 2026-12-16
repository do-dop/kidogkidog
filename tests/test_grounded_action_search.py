import unittest
from unittest.mock import patch

from pipeline.search import grounded_action_search, rag_chain


def event(event_id, start, end, action, target):
    return {
        "id": event_id,
        "video_id": "video",
        "start_time": start,
        "end_time": end,
        "subject": "반려동물",
        "action": action,
        "target_object": target,
        "summary": action,
        "confidence": 0.7,
        "source_frames": [{
            "frame_id": f"frame-{event_id}",
            "s3_key": f"frames/video/frame_{event_id}.jpg",
            "timestamp": start,
        }],
    }


class GroundedActionSearchTests(unittest.TestCase):
    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(grounded_action_search, "_incident_indices")
    def test_model_selects_multiple_incidents_and_can_abstain(self, classify):
        rows = [event(1, 1, 3, "소파가 뒤집어졌어요", "소파"),
                event(2, 20, 22, "강아지가 신발을 물어뜯었어요", "신발"),
                event(3, 30, 32, "강아지가 공을 가지고 놀아요", "공")]
        def ask():
            return rag_chain.run_rag_query("사고치는 장면들 찾아줘", "video", 3)
        with patch.object(grounded_action_search, "get_behavior_events_for_aggregation", return_value=rows):
            classify.return_value = [0, 1]
            result = ask()
            self.assertTrue(result["used_llm"])
            self.assertEqual(result["query_type"], "incident")
            self.assertIn("2개", result["answer"])
            self.assertEqual([r["source_event_id"] for r in result["results"]], [1, 2])
            self.assertTrue(all(r["match_level"] == "incident_candidate" for r in result["results"]))
            classify.return_value = [1]
            self.assertIn("1개", ask()["answer"])
            classify.return_value = []
            self.assertEqual(ask()["results"], [])
            classify.side_effect = TimeoutError
            fallback = ask()
            self.assertFalse(fallback["used_llm"])
            self.assertEqual([r["source_event_id"] for r in fallback["results"]], [1])

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test"})
    @patch.object(grounded_action_search, "_incident_indices", return_value=[0])
    def test_spaced_incident_query_is_not_split_into_before_and_after(self, _classify):
        # "사고 친"을 "~하고 ~"로 나누면 "사"가 선행 행동이 되어 첫 이벤트인 사고가 탈락한다.
        rows = [event(1, 21, 23, "소파가 뒤집어졌어요", "소파")]
        with patch.object(grounded_action_search, "get_behavior_events_for_aggregation", return_value=rows):
            for query in ("사고 친 장면 찾아줘", "강아지가 사고 친 장면 있어?"):
                result = rag_chain.run_rag_query(query, "video", 3)
                self.assertEqual(result["query_type"], "incident", query)
                self.assertEqual([r["source_event_id"] for r in result["results"]], [1], query)

    @patch.dict("os.environ", {"OPENAI_API_KEY": ""})
    def test_incidents_across_videos_have_short_grounded_names(self):
        from pipeline.search.scene_answer import build_scene_answer
        sofa = event(1, 21, 23, "소파가 뒤집어졌어요", "소파")
        spill = event(2, 22, 25, "줄을 당겨 수납걸이가 떨어지면서 물건들이 바닥에 쏟아졌어요", "수납걸이")
        spill["video_id"] = "other"
        spill["source_frames"][0]["s3_key"] = "frames/other/frame_2.jpg"
        rows = [sofa, spill, event(3, 1, 3, "소파가 넘어지지 않았어요", "소파"),
                event(4, 6, 9, "고양이가 장난감을 떨어뜨렸어요", "장난감")]
        with patch.object(grounded_action_search, "get_behavior_events_for_aggregation", return_value=rows):
            result = grounded_action_search.find_action_event_scenes("사고치는 장면 찾아줘", None, 3)
        self.assertEqual({r["source_event_id"] for r in result["results"]}, {1, 2})
        answer = build_scene_answer(result["results"])
        self.assertIn("소파가 넘어지는 장면", answer)
        self.assertIn("물건이 쏟아지는 장면", answer)
        self.assertNotIn("‘", answer)

    def test_freeform_camera_query_merges_overlapping_episodes(self):
        events = [
            event(1, 28, 33, "반려동물이 카메라 쪽으로 다가옴", "카메라"),
            event(2, 31, 33, "반려동물이 카메라 쪽으로 다가옴", "카메라"),
            event(3, 41, 43, "반려동물이 카메라 쪽으로 다가옴", "카메라"),
            event(4, 45, 46, "반려동물이 카메라를 바라봄", "카메라"),
        ]
        with patch.object(grounded_action_search, "get_behavior_events_for_aggregation", return_value=events):
            result = grounded_action_search.find_grounded_action_scenes(
                "고양이가 카메라에 얼굴 가까이한 장면 있어?", "video", 5,
            )
        self.assertEqual([item["source_event_id"] for item in result["results"]], [1, 3])
        self.assertTrue(all(item["s3_key"] for item in result["results"]))
        self.assertFalse(result["used_llm"])

    def test_paraphrased_door_and_leash_questions_find_recorded_actions(self):
        for query, source in (
            ("강아지가 문 쪽으로 가는 장면 있어?", event(5, 9, 10, "반려동물이 문 쪽으로 이동함", "문")),
            ("목줄이 떨어지는 장면 있어?", event(6, 2, 3, "목줄이 벽에서 떨어짐", "목줄")),
            ("강아지가 장난감 바라봐?", event(7, 0, 3, "반려동물이 장난감을 바라봄", "장난감")),
        ):
            with self.subTest(query=query), patch.object(
                grounded_action_search, "get_behavior_events_for_aggregation", return_value=[source]
            ):
                result = grounded_action_search.find_grounded_action_scenes(query, "video", 3)
            self.assertEqual(result["results"][0]["source_event_id"], source["id"])

    def test_title_or_object_alone_does_not_invent_action(self):
        candidate = event(1, 2, 3, "반려동물이 카메라를 바라봄", "카메라")
        with patch.object(grounded_action_search, "get_behavior_events_for_aggregation", return_value=[candidate]):
            self.assertIsNone(grounded_action_search.find_grounded_action_scenes(
                "고양이가 카메라에 가까이 왔어?", "video", 3,
            ))
        self.assertIsNone(grounded_action_search.find_grounded_action_scenes(
            "목줄을 맨 강아지 있어?", "video", 3,
        ))

    def test_aggregate_camera_query_does_not_count_close_intervals_as_separate_approaches(self):
        events = [
            event(1, 28, 33, "반려동물이 카메라 쪽으로 다가옴", "카메라"),
            event(2, 31, 33, "반려동물이 카메라 쪽으로 다가옴", "카메라"),
            event(3, 41, 43, "반려동물이 카메라 쪽으로 다가옴", "카메라"),
        ]
        with patch.object(rag_chain, "get_behavior_events_for_aggregation", return_value=events):
            result = rag_chain.run_rag_query("고양이가 카메라에 얼굴 몇 번 가까이해?", video_id="video")
        self.assertIsNone(result["aggregate_result"])
        self.assertEqual(len(result["results"]), 2)
        self.assertIn("정확한 접근 횟수는 단정하기 어려워요", result["answer"])
        self.assertFalse(result["used_llm"])


if __name__ == "__main__":
    unittest.main()


def test_incident_llm_input_mentions_json_for_json_object_format(monkeypatch):
    """json_object 형식은 입력에 'json'이 없으면 OpenAI가 400으로 거절한다."""
    import sys, types
    from pipeline.search import grounded_action_search as gas

    seen = {}

    class FakeResponses:
        def create(self, **kwargs):
            seen.update(kwargs)
            return types.SimpleNamespace(output_text='{"rows": [0]}')

    fake = types.ModuleType("openai")
    fake.OpenAI = lambda **kw: types.SimpleNamespace(responses=FakeResponses())
    monkeypatch.setitem(sys.modules, "openai", fake)
    assert gas._incident_indices("사고 친 장면 찾아줘", ["소파가 뒤집어졌어요", "물을 마셔요"]) == [0]
    assert "json" in seen["input"].lower()
