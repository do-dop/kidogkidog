import unittest
from unittest.mock import patch

from pipeline.search.ambiguous_fallback import (
    build_comparison_answer,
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
        with patch("pipeline.search.rag_chain._run_state_query", return_value=base):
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
        self.assertIn("다른 동물과의 상호작용보다", answer)
        self.assertIn("12", answer)
        self.assertNotIn("이 장면은 어때요?", answer)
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

    def test_low_score_intent_answers_from_destination(self):
        walking = {**event("반려동물이 소파 쪽으로 이동함", "소파"),
                   "summary": "반려동물이 소파 쪽으로 걸어가고 있어요"}
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model", return_value=None):
            answer = build_contextual_answer("어디로 가려고 하는 것 같아?", [walking])
        self.assertIn("소파 쪽으로 향하는 것으로 예상돼요", answer)
        self.assertNotIn("이 장면의 행동을 중심", answer)

    def test_low_score_stopping_reason_uses_eating_evidence(self):
        eating = {**event("고양이가 그릇에서 먹음", "먹이 그릇"),
                  "summary": "고양이가 영상 초반에 그릇에 고개를 숙여 먹고 있어요"}
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model", return_value=None):
            answer = build_contextual_answer("멈춰 선 이유는 뭐라고 생각해?", [eating])
        self.assertIn("먹이를 먹는 동안 잠시 한곳에 머문", answer)
        self.assertIn("고개를 숙여 먹고 있어요", answer)

    def test_pool_entry_is_not_described_as_drinking(self):
        entering = {**event("강아지가 수영장 물속으로 들어감", "수영장"),
                    "summary": "강아지가 영상 초반에 수영장 물속으로 들어갔어요"}
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model", return_value=None):
            answer = build_contextual_answer("목이 마른 것 같아?", [entering])
        self.assertIn("물속에서 움직이는 모습", answer)
        self.assertNotIn("물을 마시는 행동으로", answer)

    def test_generated_drinking_claim_is_rejected_for_pool_entry(self):
        entering = {**event("강아지가 수영장 물속으로 들어감", "수영장"),
                    "summary": "강아지가 수영장 물속으로 들어갔어요"}
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model",
                   return_value="목이 마른 것 같아요. 물을 마시는 모습이 보여요."):
            answer = build_contextual_answer("목이 마른 것 같아?", [entering])
        self.assertIn("물속에서 움직이는 모습", answer)
        self.assertNotIn("물을 마시는 모습", answer)

    def test_destination_answer_uses_observed_target_without_model_motive(self):
        walking = {**event("반려동물이 소파 쪽으로 이동함", "소파"),
                   "summary": "반려동물이 소파 쪽으로 걸어가고 있어요"}
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model",
                   return_value="소파에서 쉬고 싶어 집 밖으로 나가는 것 같아요.") as model:
            answer = build_contextual_answer("어디로 가려고 하는 것 같아?", [walking])
        model.assert_called()
        self.assertTrue(answer.startswith("소파 쪽으로 향하는 것으로 예상돼요"))
        self.assertNotIn("집 밖", answer)

    def test_stopping_reason_connects_eating_and_looking_when_both_observed(self):
        eating = {**event("고양이가 그릇에서 먹음", "먹이 그릇"),
                  "summary": "고양이가 그릇에 고개를 숙여 먹고 있어요"}
        looking = {**event("고양이가 그릇에서 고개를 듦", "고개"),
                   "summary": "고양이가 그릇에서 고개를 든 채 주변을 바라봐요"}
        answer = build_contextual_answer("멈춰 선 이유는 뭐라고 생각해?", [eating, looking])
        self.assertIn("주변을 살피려고 잠깐 멈춘", answer)
        self.assertIn("주변을 바라봐요", answer)

    def test_scene_without_summary_uses_selected_video_events(self):
        walking = {**event("반려동물이 소파 쪽으로 이동함", "소파"),
                   "summary": "반려동물이 소파 쪽으로 걸어가고 있어요"}
        base = {"answer": "가까운 장면을 함께 살펴볼까요?", "results": [
            {"video_id": "video", "timestamp": 12, "summary": "", "match_level": "related"}],
            "evidence_items": [], "behavior_events": [], "used_llm": False}
        card = {"video_id": "video", "s3_key": walking["source_frames"][0]["s3_key"],
                "timestamp": 12, "summary": walking["summary"]}
        with patch("pipeline.search.rag_chain._run_rag_query", return_value=base), \
             patch("pipeline.search.rag_chain.verify_uncertain_scene", side_effect=lambda *args: args[2]), \
             patch("pipeline.search.rag_chain.get_behavior_events", return_value=[walking]), \
             patch("pipeline.search.rag_chain.event_as_search_result", return_value=card), \
             patch("pipeline.search.ambiguous_fallback._ask_grounded_model", return_value=None):
            result = run_rag_query("어디로 가려고 하는 것 같아?", video_id="video")
        self.assertIn("소파 쪽으로 향하는", result["answer"])
        self.assertEqual(result["query_type"], "interpretive")

    def test_confident_scene_match_still_explains_inferential_question(self):
        eating = event("반려동물이 사료 그릇에서 먹이를 먹는 모습", "사료 그릇")
        base = {"answer": "밥 먹는 장면을 찾았어요. 영상 00:39쯤부터 확인해 보세요.",
                "results": [{"video_id": "video", "timestamp": 39,
                             "summary": eating["summary"], "match_level": "behavior_event"}],
                "used_llm": False}
        card = {"video_id": "video", "s3_key": eating["source_frames"][0]["s3_key"],
                "timestamp": 12.0, "summary": eating["summary"]}
        with patch("pipeline.search.rag_chain._run_rag_query", return_value=base), \
             patch("pipeline.search.rag_chain.verify_uncertain_scene", side_effect=lambda *args: args[2]), \
             patch("pipeline.search.rag_chain.get_behavior_events", return_value=[eating]), \
             patch("pipeline.search.rag_chain.event_as_search_result", return_value=card), \
             patch("pipeline.search.ambiguous_fallback._ask_grounded_model",
                   return_value="먹이를 먹는 모습이라 차분하게 느껴질 수도 있어요. 00:12 무렵 반려동물이 사료 그릇에서 먹이를 먹는 모습이 보여요."):
            result = run_rag_query("차분해 보이는 장면이 있어?", video_id="video")
        self.assertEqual(result["query_type"], "interpretive")
        self.assertIn("차분하게", result["answer"])

    def test_obstacle_movement_explains_reason_and_direction(self):
        crossing = event("반려동물이 장애물을 넘어서는 모습")
        reason = build_contextual_answer("왜 움직이는 것 같아?", [crossing])
        direction = build_contextual_answer("어디로 가려고 하는 것 같아?", [crossing])
        self.assertIn("장애물을 넘어 이동하려는 행동", reason)
        self.assertIn("장애물 너머로 이동", direction)

    def test_before_after_mood_uses_both_ends(self):
        early = {**event("강아지가 소파에서 누워 쉬는 모습"), "start_time": 2.0, "end_time": 5.0}
        late = {**event("강아지가 장난감을 물고 뛰는 모습"), "start_time": 82.0, "end_time": 86.0}
        late["source_frames"] = [{"s3_key": "frames/video/clip_000_frame_84.00.jpg", "timestamp": 84.0}]
        with patch("pipeline.search.rag_chain.get_behavior_events", return_value=[late, early]), \
             patch("pipeline.search.ambiguous_fallback._ask_grounded_model", return_value=None):
            result = run_rag_query("처음과 끝에서 기분이 어떻게 달라 보여?", video_id="video")
        self.assertEqual(result["query_type"], "comparison")
        self.assertIn("앞과 뒤", result["answer"])
        self.assertIn("누워 쉬는", result["answer"])
        self.assertIn("장난감을 물고 뛰는", result["answer"])
        self.assertEqual(len(result["results"]), 2)

    def test_comparison_rejects_informal_model_answer(self):
        early = event("강아지가 소파에서 쉬는 모습")
        late = event("강아지가 장난감을 물고 뛰는 모습")
        with patch("pipeline.search.ambiguous_fallback._ask_grounded_model",
                   return_value="앞에는 쉬었고 뒤에는 뛰어놀았어. 기분이 달라 보여."):
            answer = build_comparison_answer("앞뒤 기분이 달라 보여?", [early, late])
        self.assertIn("앞과 뒤의 분위기는 조금 달라 보여요", answer)
        self.assertNotIn("보여.", answer)
        self.assertNotIn("모습 모습", answer)

    def test_one_observation_still_answers_comparison(self):
        resting = {**event("강아지가 소파에서 쉬는 모습"), "end_time": 15.0}
        with patch("pipeline.search.rag_chain.get_behavior_events", return_value=[resting]):
            result = run_rag_query("앞부분과 뒷부분의 기분이 달라 보여?", video_id="video")
        self.assertIn("앞부분과 뒷부분의 기분 차이", result["answer"])
        self.assertIn("소파에서 쉬는", result["answer"])

    def test_unhelpful_sequence_answer_recovers_video_action(self):
        from fastapi import BackgroundTasks
        from api.schemas import QueryRequest
        from api.routers.search import query as api_query

        walking = {**event("고양이가 테이블 위에서 걸어가는 모습"), "end_time": 15.0}
        base = {"answer": "분석된 장면 중에서는 질문하신 행동을 찾지 못했어요.",
                "results": [], "evidence_items": [], "behavior_events": [],
                "used_llm": False, "query_type": "sequence"}
        with patch("pipeline.search.rag_chain.run_rag_query", return_value=base), \
             patch("db.behavior_events.get_behavior_events", return_value=[walking]), \
             patch("pipeline.search.ambiguous_fallback._ask_grounded_model", return_value=None):
            response = api_query(QueryRequest(query="처음에 어디로 갔어?", video_id="video"), BackgroundTasks())
        self.assertIn("테이블 위에서 걸어가는", response["answer"])
        self.assertNotIn("질문하신 행동을 찾지 못", response["answer"])


if __name__ == "__main__":
    unittest.main()
