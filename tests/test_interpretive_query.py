import unittest
from unittest.mock import patch

from pipeline.search import rag_chain as rag
from pipeline.search.interpretive_query import build_interpretive_answer, interpretive_question_kind, select_context_events
from pipeline.search.result_grouping import group_results_by_video


def event(event_id, action, target="", second=10.0):
    return {
        "id": event_id,
        "video_id": "clip",
        "start_time": second - 2,
        "end_time": second + 2,
        "action": action,
        "summary": action,
        "target_object": target,
        "confidence": 0.9,
        "interestingness": 0.8,
        "source_frames": [{"timestamp": second, "s3_key": f"frames/clip/{event_id}.jpg"}],
    }


class InterpretiveQueryTests(unittest.TestCase):
    def test_four_reported_questions_are_interpretive(self):
        cases = {
            "영상 속 반려동물은 무엇을 하려고 움직이는 거야?": "intent",
            "영상 속 반려동물이 움직인 이유는 뭐야?": "cause",
            "영상 속 반려동물은 배가 고픈 것 같아?": "hunger",
            "영상 속 반려동물이 가장 행복해 보이는 순간은 언제야?": "happiness",
        }
        for question, kind in cases.items():
            self.assertEqual(interpretive_question_kind(question), kind)
        self.assertIsNone(interpretive_question_kind("강아지가 소파에 있는 이유는 뭐야?"))

    def test_food_action_is_described_without_claiming_hunger_or_cause(self):
        events = [event(1, "반려동물이 사료 그릇에 접근하여 먹이를 먹는 모습", "사료 그릇")]
        with patch.object(rag, "get_behavior_events", return_value=events):
            hunger = rag.run_rag_query("영상 속 반려동물은 배가 고픈 것 같아?", video_id="clip")
            cause = rag.run_rag_query("영상 속 반려동물이 움직인 이유는 뭐야?", video_id="clip")
            intent = rag.run_rag_query("영상 속 반려동물은 무엇을 하려고 움직이는 거야?", video_id="clip")
            happiness = rag.run_rag_query("영상 속 반려동물이 가장 행복해 보이는 순간은 언제야?", video_id="clip")

        self.assertIn("사료 그릇에 접근하여 먹이를 먹는 모습", hunger["answer"])
        self.assertIn("• 00:10 사료 그릇에 접근하여 먹이를 먹는 모습", hunger["answer"])
        self.assertIn("배고픔과 관련된 단서", hunger["answer"])
        self.assertIn("배가 고팠을 가능성이 있어 보여요", hunger["answer"])
        self.assertNotIn("찾지 못했", hunger["answer"])
        self.assertIn("사료 그릇에 다가가 먹이를 먹으려고 한 것으로 보여요", cause["answer"])
        self.assertIn("먹이를 먹으려는 움직임으로 예상돼요", intent["answer"])
        self.assertIn("행복해 보이는 순간의 후보로 예상돼요", happiness["answer"])
        for result in (hunger, cause, intent, happiness):
            for phrase in ("어려워요", "없어요", "지만", "단정", "찾지 못했"):
                self.assertNotIn(phrase, result["answer"])
            self.assertEqual(result["query_type"], "interpretive")
            self.assertEqual(len(result["results"]), 1)
            self.assertEqual(result["results"][0]["match_level"], "interpretive_context")
            self.assertEqual(result["results"][0]["timestamp"], 10.0)
            self.assertEqual(result["results"][0]["s3_key"], "frames/clip/1.jpg")

    def test_unrelated_action_is_explained_without_fabricated_state(self):
        events = [event(2, "반려동물이 소파에서 쉬는 모습", "소파")]
        with patch.object(rag, "get_behavior_events", return_value=events):
            hunger = rag.run_rag_query("영상 속 반려동물은 배가 고픈 것 같아?", video_id="clip")
            happiness = rag.run_rag_query("영상 속 반려동물이 가장 행복해 보이는 순간은 언제야?", video_id="clip")
        self.assertIn("소파에서 쉬는 모습", hunger["answer"])
        self.assertIn("휴식을 취하는 모습으로 예상돼요", hunger["answer"])
        self.assertIn("행복감을 살펴볼 참고 장면", happiness["answer"])
        self.assertEqual(len(happiness["results"]), 1)

    def test_missing_events_does_not_invent_observations(self):
        with patch.object(rag, "get_behavior_events", return_value=[]):
            result = rag.run_rag_query("영상 속 반려동물은 배가 고픈 것 같아?", video_id="clip")
        self.assertEqual(result["results"], [])
        self.assertIn("행동 분석 정보가 준비되면", result["answer"])

    def test_drinking_water_is_not_evidence_of_hunger(self):
        with patch.object(rag, "get_behavior_events", return_value=[event(3, "강아지가 물을 마시는 모습", "물그릇")]):
            result = rag.run_rag_query("영상 속 반려동물은 배가 고픈 것 같아?", video_id="clip")
        self.assertIn("물을 마시는 모습", result["answer"])
        self.assertIn("수분을 섭취하는 모습으로 예상돼요", result["answer"])
        self.assertEqual(len(result["results"]), 1)

    def test_intent_does_not_combine_target_and_action_from_different_scenes(self):
        water = event(3, "강아지가 물그릇으로 다가가 물을 마시는 모습", "물그릇")
        food = event(4, "강아지가 사료를 먹는 모습", "사료 그릇")
        answer = build_interpretive_answer("intent", [water, food])
        self.assertIn("물을 마시려는 움직임으로 예상돼요", answer)
        self.assertNotIn("물그릇에 다가가 먹이를 먹으려는", answer)

    def test_unrelated_movement_uses_positive_comparison(self):
        answer = build_interpretive_answer("hunger", [event(5, "강아지가 장애물을 넘는 모습")])
        self.assertIn("배고픔보다는 장애물을 넘는 모습에 가까워 보여요", answer)

    def test_event_lookup_error_uses_positive_retry_message(self):
        with patch.object(rag, "get_behavior_events", side_effect=RuntimeError("db unavailable")):
            result = rag.run_rag_query("영상 속 반려동물은 배가 고픈 것 같아?", video_id="clip")
        self.assertIn("잠시 후 다시 시도해 주세요", result["answer"])
        self.assertNotIn("못했", result["answer"])

    def test_generic_detection_record_is_excluded_from_explanation(self):
        drinking = event(10, "강아지가 물을 마시는 모습", "물그릇")
        generic = event(11, "반려동물이 있는 구간으로 감지됨")
        movement = event(14, "반려동물이 6.0초 동안 움직임을 보인 것으로 추정되는 구간입니다")
        selected = select_context_events("hunger", [drinking, generic, movement])
        self.assertEqual([row["id"] for row in selected], [10])

    def test_intent_and_cause_name_the_observed_action(self):
        drinking = [event(12, "강아지가 물을 마시는 모습", "물그릇")]
        obstacle = [event(13, "강아지가 장애물을 넘어서는 모습", "장애물")]
        self.assertIn("물을 마시려는 움직임으로 예상돼요", build_interpretive_answer("intent", drinking))
        self.assertIn("물을 마시기 위한 움직임으로 예상돼요", build_interpretive_answer("cause", drinking))
        self.assertIn("장애물을 넘어가려는 움직임으로 예상돼요", build_interpretive_answer("intent", obstacle))
        self.assertIn("장애물을 넘으려는 시도", build_interpretive_answer("cause", obstacle))

    def test_selected_video_is_required(self):
        result = rag.run_rag_query("영상 속 반려동물은 배가 고픈 것 같아?")
        self.assertIn("영상을 선택", result["answer"])
        self.assertEqual(result["results"], [])

    def test_mood_question_uses_positive_interpretive_answer(self):
        with patch.object(rag, "get_behavior_events", return_value=[event(6, "강아지가 소파에서 쉬는 모습", "소파")]), \
                patch.object(rag, "get_top_behavior_events", side_effect=AssertionError("old state route")):
            result = rag.run_rag_query("영상 속 반려동물의 기분은 어때 보여?", video_id="clip")
        self.assertEqual(result["query_type"], "interpretive")
        self.assertIn("편안하게 쉬는 모습으로 예상돼요", result["answer"])

    def test_state_question_uses_indexed_frames_when_events_are_missing(self):
        visual = {"query": "슬퍼 보이는 장면이 있어?", "video_id": "clip",
                  "answer": "뒤를 바라보는 자세가 슬퍼 보인다고 느껴질 수도 있어요.",
                  "results": [{"video_id": "clip", "match_level": "frame_context"}],
                  "evidence_items": [], "behavior_events": [], "used_llm": True,
                  "query_type": "interpretive"}
        with patch.object(rag, "get_top_behavior_events", return_value=[]), \
             patch("pipeline.search.state_frame_answer.answer_state_from_frames", return_value=visual) as frames:
            result = rag.run_rag_query("슬퍼 보이는 장면이 있어?", video_id="clip")
        frames.assert_called_once()
        self.assertEqual(result["answer"], visual["answer"])

    def test_answer_times_and_happiness_card_follow_returned_scene(self):
        feeding = event(7, "반려동물이 사료 그릇에 접근하여 먹이를 먹는 모습", "사료 그릇", 44)
        feeding["start_time"] = 12
        waiting = event(8, "반려동물이 배식을 기다리는 모습", "자동 급식기", 6.5)
        missing_frame = event(9, "반려동물이 주변을 탐색하는 모습", "", 62)
        missing_frame["source_frames"] = []
        with patch.object(rag, "get_behavior_events", return_value=[waiting, feeding, missing_frame]):
            result = rag.run_rag_query("영상 속 반려동물이 가장 행복해 보이는 순간은 언제야?", video_id="clip")
        self.assertIn("• 00:44 사료 그릇에 접근하여 먹이를 먹는 모습", result["answer"])
        self.assertNotIn("주변을 탐색", result["answer"])
        self.assertEqual(result["results"][0]["timestamp"], 44)
        self.assertEqual(len(result["results"]), 2)
        grouped = group_results_by_video(result["results"], 5)
        self.assertEqual(grouped[0]["timestamp"], 44)


if __name__ == "__main__":
    unittest.main()


    def test_answer_leads_with_conclusion_and_lists_scenes_in_time_order(self):
        events = [event(1, "강아지가 사료를 먹는 모습", "사료 그릇", second=370.0),
                  event(2, "강아지가 먹이를 먹는 모습", "사료 그릇", second=130.0),
                  event(3, "강아지가 먹이를 먹는 모습", "사료 그릇", second=240.0)]
        answer = build_interpretive_answer("cause", events)
        lines = answer.split("\n")
        self.assertIn("먹으려고 한 것으로 보여요", lines[0])
        bullets = [line for line in lines if line.startswith("• ")]
        self.assertEqual(len(bullets), 3)
        self.assertEqual(bullets, sorted(bullets))

    def test_scenes_are_ordered_by_displayed_video_time_across_chunks(self):
        late = event(1, "강아지가 사료를 먹는 모습", "사료 그릇", second=12.0)
        early = event(2, "강아지가 먹이를 먹는 모습", "사료 그릇", second=40.0)
        late["source_frames"][0]["s3_key"] = "frames/clip/clip_002_frame_12.jpg"
        early["source_frames"][0]["s3_key"] = "frames/clip/clip_000_frame_40.jpg"
        bullets = [line for line in build_interpretive_answer("cause", [late, early]).split("\n") if line.startswith("• ")]
        times = [line[2:7] for line in bullets]
        self.assertEqual(times, sorted(times))
        self.assertEqual(len(bullets), 2)
