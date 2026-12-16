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
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model", return_value='{"indices": [1]}'):
            self.assertIn("물", choose_context_events("목이 마른 것 같아?", events)[0]["action"])

    def test_social_action_is_prioritized_when_it_exists(self):
        events = [event("물 그릇에서 물을 마시는 모습"), event("다른 강아지와 서로 교감하는 모습")]
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model", return_value='{"indices": [1]}'):
            selected = choose_context_events("다른 동물에게 관심이 있어 보여?", events)
        self.assertIn("교감", selected[0]["action"])

    def test_scene_selection_falls_back_to_salient_events_when_model_fails(self):
        events = [event("물 마시는 모습"), {**event("주변을 걷는 모습"), "interestingness": 0.95}]
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model", return_value=None):
            selected = choose_context_events("어떤 기분 같아?", events)
        self.assertIn("걷는", selected[0]["action"])

    def test_calm_question_explains_active_observation(self):
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model",
                   return_value="차분한 순간보다는 활동적인 장면으로 보여요. 00:12 무렵 장애물을 넘어서는 모습이 근거예요. 이 장면을 살펴보세요."):
            answer = build_contextual_answer("어느 장면에서 차분해 보여?", [event("장애물을 넘어서는 모습")])
        self.assertIn("장애물을 넘어서는", answer)
        self.assertIn("활동적인 장면", answer)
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
             patch("pipeline.search.ambiguous_fallback._ask_grounded_model",
                   return_value="갈증을 해소하려는 모습으로 예상돼요. 00:12 무렵 물 그릇에서 물을 마시는 모습이 보여요. 이 장면을 살펴보세요."), \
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
             patch("pipeline.search.ambiguous_fallback._ask_grounded_model",
                   return_value="활동적인 쪽에 가까워 보여요. 00:29 무렵 장애물을 넘어서는 모습이 보여요. 이 장면을 살펴보세요."), \
             patch("pipeline.search.rag_chain.verify_uncertain_scene", side_effect=lambda *args: args[2]):
            result = run_rag_query("어느 장면에서 가장 차분해 보여?", video_id="video")
        self.assertIn("활동적인 쪽", result["answer"])
        self.assertNotIn("확인하지 못했어요", result["answer"])
        self.assertEqual(result["results"][0]["match_level"], "interpretive_context")

    def test_answer_prompt_contains_question_and_observed_scene(self):
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model",
                   return_value="다른 동물보다 물 마시기에 집중한 것 같아요. 00:12 무렵 물을 마시는 모습이 보여요. 이 장면을 살펴보세요.") as model:
            answer = build_contextual_answer("다른 동물에게 관심이 있어 보여?", [event("물을 마시는 모습")])
        self.assertIn("다른 동물보다", answer)
        self.assertIn("다른 동물에게 관심이 있어 보여?", model.call_args.args[1])
        self.assertIn("물을 마시는 모습", model.call_args.args[1])

    def test_unrelated_social_question_explains_observed_action(self):
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model",
                   return_value="다른 동물에게 크게 관심 있어 보이진 않아요. 00:12 무렵 물 마시는 행동이 중심이에요. 이 장면은 어때요?"):
            answer = build_contextual_answer(
                "다른 동물에게 관심이 있어 보여?", [event("물 그릇에서 물을 마시는 모습")]
            )
        self.assertIn("다른 동물에게 크게 관심", answer)
        self.assertIn("12", answer)
        self.assertIn("이 장면은 어때요?", answer)
        self.assertNotIn("질문하신 상태를 살펴볼 참고 구간", answer)

    def test_invalid_generated_time_uses_observation_only_fallback(self):
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model",
                   return_value="03:40 무렵 다른 동물과 놀고 있어요."):
            answer = build_contextual_answer("다른 동물에게 관심이 있어 보여?", [event("물을 마시는 모습")])
        self.assertIn("00:12", answer)
        self.assertNotIn("03:40", answer)
        self.assertNotIn("다른 동물과 놀고", answer)

    def test_without_model_uses_only_observed_action(self):
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model", return_value=None):
            answer = build_contextual_answer("쉬고 싶어 하는 것 같아?", [event("물을 마시는 모습")])
        self.assertIn("물을 마시는", answer)
        self.assertNotIn("쉬려는 모습", answer)


if __name__ == "__main__":
    unittest.main()
