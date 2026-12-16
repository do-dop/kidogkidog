import unittest
from unittest.mock import patch

from pipeline.search.ambiguous_fallback import (
    build_contextual_answer,
    choose_context_events,
    is_inferential_question,
)
from pipeline.search.rag_chain import run_rag_query


def event(action, target=None):
    return {"video_id": "video", "action": action, "summary": action,
            "start_time": 12.0, "confidence": 0.9, "interestingness": 0.8,
            "target_object": target,
            "source_frames": [{"s3_key": "frames/video/clip_000_frame_12.00.jpg",
                               "frame_id": "video__clip_000_frame_12.00", "timestamp": 12.0}]}


class AmbiguousFallbackTests(unittest.TestCase):
    def test_inference_detection_is_general_not_a_saved_question_list(self):
        for question in ("차분한 느낌이야?", "목이 마른 것 같아?", "왜 멈췄을까?",
                         "어디로 가려고 할까?", "무엇을 기다리는 것 같아?"):
            self.assertTrue(is_inferential_question(question), question)
        self.assertFalse(is_inferential_question("그거 보여줘"))

    def test_related_action_is_prioritized(self):
        events = [event("장애물을 넘어서는 모습"), event("물 그릇에서 물을 마시는 모습")]
        self.assertIn("물", choose_context_events("목이 마른 것 같아?", events)[0]["action"])

    def test_social_action_is_prioritized_when_it_exists(self):
        events = [event("물 그릇에서 물을 마시는 모습"), event("다른 강아지와 서로 교감하는 모습")]
        selected = choose_context_events("다른 동물에게 관심이 있어 보여?", events)
        self.assertIn("교감", selected[0]["action"])
        self.assertNotIn("보다는", build_contextual_answer("다른 동물에게 관심이 있어 보여?", selected))

    def test_calm_question_explains_active_observation(self):
        answer = build_contextual_answer("어느 장면에서 차분해 보여?", [event("장애물을 넘어서는 모습")])
        self.assertIn("장애물을 넘어서는", answer)
        self.assertIn("활동적인 쪽", answer)
        self.assertNotIn("영상에는", answer)
        self.assertNotIn("이 장면은 어떠세요?", answer)
        self.assertNotIn("확인하지 못했어요", answer)

    def test_low_score_gets_video_action_and_reference_card(self):
        drinking = event("물 그릇에서 물을 마시는 모습")
        base = {"query": "목이 마른 것 같아?", "video_id": "video", "answer": "맞는 장면을 찾지 못했어요.",
                "results": [], "evidence_items": [], "behavior_events": [], "used_llm": False}
        card = {"video_id": "video", "s3_key": drinking["source_frames"][0]["s3_key"],
                "timestamp": 12.0, "summary": drinking["summary"]}
        with patch("pipeline.search.rag_chain._run_rag_query", return_value=base), \
             patch("pipeline.search.rag_chain.verify_uncertain_scene", side_effect=lambda *args: args[2]), \
             patch("pipeline.search.rag_chain.get_behavior_events", return_value=[drinking]), \
             patch("pipeline.search.rag_chain.event_as_search_result", return_value=card), \
             patch("pipeline.search.question_understanding.question_clarity") as clarity:
            result = run_rag_query("목이 마른 것 같아?", video_id="video")
        clarity.assert_not_called()
        self.assertEqual(result["query_type"], "interpretive")
        self.assertEqual(result["results"][0]["match_level"], "interpretive_context")
        self.assertIn("갈증을 해소", result["answer"])

    def test_good_mood_answer_remains_intact(self):
        base = {"answer": "슬퍼 보이지는 않아요. 물을 마시는 모습이 보여요.",
                "results": [{"video_id": "video", "summary": "물을 마심", "match_level": "verified"}],
                "used_llm": True}
        with patch("pipeline.search.rag_chain._run_rag_query", return_value=base), \
             patch("pipeline.search.rag_chain.verify_uncertain_scene", side_effect=lambda *args: args[2]):
            result = run_rag_query("슬퍼 보이는 장면이 있어?", video_id="video")
        self.assertEqual(result["answer"], base["answer"])

    def test_weak_calm_scene_uses_observation_and_reference_label(self):
        base = {"answer": "다만 질문의 세부 조건까지는 확인하지 못했어요.",
                "results": [{"video_id": "video", "timestamp": 29,
                             "summary": "반려동물이 장애물을 넘어서는 모습", "match_level": "related_event"}],
                "used_llm": False}
        with patch("pipeline.search.rag_chain._run_rag_query", return_value=base), \
             patch("pipeline.search.rag_chain.verify_uncertain_scene", side_effect=lambda *args: args[2]):
            result = run_rag_query("어느 장면에서 가장 차분해 보여?", video_id="video")
        self.assertIn("활동적인 쪽", result["answer"])
        self.assertNotIn("확인하지 못했어요", result["answer"])
        self.assertEqual(result["results"][0]["match_level"], "interpretive_context")

    def test_question_types_have_different_sentence_shapes(self):
        drinking = [event("물 그릇에서 물을 마시는 모습")]
        obstacle = [event("장애물을 넘어서는 모습")]
        feeding = [event("사료 그릇에 접근해 먹이를 먹는 모습", "사료 그릇")]
        answers = [
            build_contextual_answer("목이 마른 것 같아?", drinking),
            build_contextual_answer("차분해 보여?", obstacle),
            build_contextual_answer("어디로 가려고 하는 것 같아?", feeding),
        ]
        self.assertEqual(len({answer.split(". ")[0] for answer in answers}), 3)
        self.assertTrue(all("영상에는" not in answer and "이 장면은 어떠세요?" not in answer
                            for answer in answers))

    def test_unrelated_social_question_explains_observed_action(self):
        answer = build_contextual_answer(
            "다른 동물에게 관심이 있어 보여?", [event("물 그릇에서 물을 마시는 모습")]
        )
        self.assertIn("다른 동물에게 관심을 보이는 모습보다는", answer)
        self.assertIn("물을 마시는 행동이 두드러져요", answer)
        self.assertIn("12", answer)
        self.assertIn("이 장면은 어때요?", answer)
        self.assertNotIn("질문하신 상태를 살펴볼 참고 구간", answer)

    def test_different_unsupported_questions_get_different_explanations(self):
        drinking = [event("물 그릇에서 물을 마시는 모습")]
        animal = build_contextual_answer("다른 동물에게 관심이 있어 보여?", drinking)
        waiting = build_contextual_answer("무엇을 기다리는 것 같아?", drinking)
        looking = build_contextual_answer("같은 곳을 계속 바라보는 이유는 뭐야?", drinking)
        self.assertEqual(len({animal, waiting, looking}), 3)
        self.assertTrue(all("질문하신 상태를 살펴볼 참고 구간" not in answer
                            for answer in (animal, waiting, looking)))
        self.assertIn("이 행동을 먼저 살펴보세요", looking)

    def test_rest_question_does_not_use_generic_reference_phrase(self):
        answer = build_contextual_answer("쉬고 싶어 하는 것 같아?", [event("물을 마시는 모습")])
        self.assertIn("쉬려는 모습보다는 물을 마시는 행동", answer)


if __name__ == "__main__":
    unittest.main()
