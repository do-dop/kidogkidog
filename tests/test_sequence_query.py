import sys
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from pipeline.search.sequence_query import is_sequence_query, run_sequence_query


def event(event_id, chunk, second, summary):
    return {
        "id": event_id,
        "video_id": "dog-video",
        "start_time": second,
        "end_time": second + 4,
        "summary": summary,
        "confidence": 0.8,
        "source_frames": [{
            "frame_id": f"frame-{event_id}",
            "s3_key": f"frames/dog-video/petcam_20261104_090000_{chunk:03d}_frame_{second}.jpg",
            "timestamp": second,
            "source_type": "petcam",
            "captured_at": (datetime(2026, 11, 4, 9, 0, tzinfo=timezone.utc)
                            + timedelta(minutes=chunk, seconds=second)).isoformat(),
        }],
    }


def offset_event(event_id, start, end, summary, scene=False):
    """촬영 시각이 없는 영상(청크 번호와 오프셋 초만 있는 키)의 이벤트."""
    item = {
        "id": event_id, "video_id": "dog-video", "start_time": start, "end_time": end,
        "summary": summary, "action": summary, "confidence": 0.8, "subject": "반려동물",
        "source_frames": [{"frame_id": f"f{event_id}", "timestamp": end,
                           "s3_key": f"frames/dog-video/dog-video_000_frame_{end:.2f}.jpg"}],
    }
    if scene:
        item.update(subject="물건", target_object="물건", subject_type="scene")
    return item


class SequenceQueryTests(unittest.TestCase):
    def test_global_exit_candidates_are_scoped_to_matching_videos(self):
        exit_event = event(1, 0, 7, "강아지가 수영장에서 나왔어요")
        other = {**event(2, 0, 9, "고양이가 밥을 먹어요"), "video_id": "cat"}
        query = "물에서 나온 뒤에 뭘 했어?"
        result = run_sequence_query(query, video_id=None, events=[exit_event, other])
        self.assertEqual(result["video_candidates"], ["dog-video"])
        self.assertFalse(result["evidence_items"])
        second = {**exit_event, "video_id": "second"}
        result = run_sequence_query(query, video_id=None, events=[exit_event, second])
        self.assertCountEqual(result["video_candidates"], ["dog-video", "second"])

    def test_exit_anchor_matches_pool_exit_without_confusing_entry(self):
        events = [event(1, 0, 1, "강아지가 수영장 물속으로 들어감"),
                  event(2, 0, 7, "강아지가 수영장에서 나왔어요"),
                  event(3, 0, 13, "강아지가 데크를 걸어감")]
        result = run_sequence_query("물에서 나온 뒤에 뭘 했어?", video_id="dog-video", events=events)
        self.assertEqual([r["source_event_id"] for r in result["results"]], [3])

    def test_broad_timeline_keeps_one_step_per_second_and_seeks_to_each_step(self):
        events = [
            event(1, 0, 21, "반려동물이 사람 쪽으로 다가감"),
            event(2, 0, 21, "반려동물이 사람에게 접근함"),
            event(3, 0, 23, "반려동물이 천을 가지고 놂"),
        ]
        result = run_sequence_query("오늘 행동 순서 알려줘", video_id="dog-video", events=events)
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual([card["timestamp"] for card in result["results"]], [21, 23])
        self.assertEqual([card["playback_start"] for card in result["results"]], [21, 23])

        self.assertEqual(result["results"][0]["playback_end"], 23)

    def test_daily_behavior_summary_chooses_from_whole_video(self):
        events = [
            {**event(index, 0, index * 5, f"반려동물이 주변을 살펴봄 {index}"),
             "interestingness": 0.3, "confidence": 0.5}
            for index in range(1, 9)
        ]
        events.append({**event(9, 0, 50, "반려동물이 욕조에서 목욕함"),
                       "interestingness": 0.9, "confidence": 0.9})
        for query in ("오늘 행동 요약해줘", "오늘 반려동물이 뭐했는지 알려줘"):
            with self.subTest(query=query):
                self.assertTrue(is_sequence_query(query))
                result = run_sequence_query(query, video_id="dog-video", events=events, top_k=10)
                self.assertLessEqual(len(result["results"]), 5)
                self.assertIn(9, [card["source_event_id"] for card in result["results"]])
                self.assertEqual(result["results"], sorted(result["results"], key=lambda card: card["timestamp"]))
                self.assertIn("대표 행동", result["answer"])
                self.assertNotIn("처음 5개만", result["answer"])

    def test_classifies_sequence_question(self):
        self.assertTrue(is_sequence_query("강아지가 무엇을 한 다음에 쉬었어?"))
        self.assertTrue(is_sequence_query("오늘 행동 순서 알려줘"))
        self.assertTrue(is_sequence_query("강아지 행동을 시간순으로 알려줘"))
        self.assertTrue(is_sequence_query("문을 나간 다음 뭐했어?"))
        self.assertTrue(is_sequence_query("숲길을 걷기 전에 뭐했어?"))
        self.assertFalse(is_sequence_query("물을 몇 번 마셨어?"))

    def test_events_that_say_nothing_are_left_out_of_the_timeline(self):
        events = [
            event(1, 0, 2, "반려동물이 소파 근처에서 머무르며 주변을 살펴보고 있어요"),
            event(2, 0, 10, "같은 개체의 행동 전후 상태가 19.5초와 20초에 확인돼요"),
            event(3, 0, 20, "반려동물이 화면에서 사라져서 더 이상 확인할 수 없어요"),
            event(4, 0, 30, "반려동물이 화면 밖으로 나가요"),
        ]
        result = run_sequence_query("오늘 강아지가 뭐했는지 알려줘", video_id="dog-video", events=events)

        self.assertEqual([item["id"] for item in result["behavior_events"]], [1, 4])
        self.assertEqual(result["uninformative_event_count"], 2)
        self.assertNotIn("확인할 수 없", result["answer"])

    def test_when_question_about_a_scene_change_finds_the_moment(self):
        events = [
            event(1, 0, 2, "반려동물이 소파 근처에서 머무르며 주변을 살펴보고 있어요"),
            event(2, 0, 20, "소파가 뒤로 젖혀지면서 반려동물도 같이 넘어갔어요"),
        ]
        self.assertTrue(is_sequence_query("소파가 언제 넘어졌어?"))
        self.assertFalse(is_sequence_query("물 언제 마셨어?"))

        for question in ("소파가 언제 넘어졌어?", "소파가 언제 쓰러졌어?"):
            result = run_sequence_query(question, video_id="dog-video", events=events)
            self.assertEqual(result["sequence_intent"], "when")
            self.assertEqual([item["source_event_id"] for item in result["results"]], [2])
            self.assertIn("오전 9시 0분 20초쯤에 소파가 뒤로 젖혀지면서 반려동물도 같이 넘어갔어요", result["answer"])

    def test_when_question_answers_with_video_position_when_capture_time_is_unknown(self):
        # smartbench_처럼 petcam_ 형식이 아닌 이름은 촬영 시각을 못 읽는다. 그래도 프레임이 있으면 영상 안 위치로 답한다.
        def stored(event_id, second, summary, chunk=0):
            return {
                "id": event_id, "video_id": "smartbench_0518_rerun", "start_time": second, "end_time": second + 2,
                "summary": summary, "confidence": 0.8,
                "source_frames": [{"s3_key": f"frames/smartbench_0518_rerun/smartbench_0518_rerun_{chunk:03d}_frame_{second}.jpg",
                                   "timestamp": second}],
            }

        events = [stored(1, 19.02, "반려동물이 소파 위로 올라가고 있어요"), stored(2, 21.02, "소파가 뒤집어졌어요")]
        result = run_sequence_query("소파가 언제 넘어졌어?", video_id="smartbench_0518_rerun", events=events)
        self.assertEqual(result["sequence_intent"], "when")
        self.assertEqual([item["source_event_id"] for item in result["results"]], [2])
        self.assertIn("영상 21초쯤에 소파가 뒤집어졌어요", result["answer"])

        later = run_sequence_query("소파가 언제 넘어졌어?", video_id="smartbench_0518_rerun",
                                   events=[stored(3, 5.0, "소파가 뒤집어졌어요", chunk=2)])
        self.assertIn("영상 2분 5초쯤에", later["answer"])

    def test_smartbench_relative_time_supports_first_last_and_after(self):
        def stored(event_id, chunk, second, summary):
            return {
                "id": event_id, "video_id": "smartbench_sample", "start_time": second,
                "end_time": second + 2, "summary": summary, "confidence": 0.8,
                "source_frames": [{
                    "s3_key": f"frames/smartbench_sample/smartbench_sample_{chunk:03d}_frame_{second:.2f}.jpg",
                    "timestamp": second,
                }],
            }

        events = [
            stored(3, 1, 2, "바닥을 달림"),
            stored(1, 0, 40, "소파 위에 있음"),
            stored(2, 0, 50, "소파에서 내려옴"),
        ]
        timeline = run_sequence_query("행동을 시간순으로 알려줘", video_id="smartbench_sample", events=events)
        first = run_sequence_query("처음에는 뭐했어?", video_id="smartbench_sample", events=events)
        last = run_sequence_query("마지막에는 뭐했어?", video_id="smartbench_sample", events=events)
        after = run_sequence_query("소파에서 내려온 다음에는 뭐했어?", video_id="smartbench_sample", events=events)

        self.assertEqual([e["id"] for e in timeline["behavior_events"]], [1, 2, 3])
        self.assertEqual([card["source_event_id"] for card in first["results"]], [1])
        self.assertEqual([card["source_event_id"] for card in last["results"]], [3])
        self.assertEqual([card["source_event_id"] for card in after["results"]], [3])
        self.assertTrue(all(card["s3_key"] for card in after["evidence_items"]))

    def test_between_places_is_not_treated_as_a_place_named_between(self):
        events = [event(1, 0, 2, "거실 바닥을 달림"), event(2, 0, 8, "소파 위에 있음")]
        result = run_sequence_query("강아지가 거실과 소파 사이에서 움직인 순서를 알려줘",
                                    video_id="dog-video", events=events)
        self.assertEqual([card["source_event_id"] for card in result["results"]], [1, 2])

    def test_why_question_infers_cause_from_the_pet_action_right_before(self):
        # '왜'는 질문 틀 낱말이다. 이벤트에 없는 낱말이라 그대로 조건이 되면 소파 이벤트가 있어도 못 찾는다.
        scene = {**event(2, 0, 20, "소파가 뒤집어졌어요"), "subject": "소파", "target_object": "소파"}
        climb = {**event(1, 0, 17, "반려동물이 소파 위로 올라가고 있어요"), "subject": "반려동물", "target_object": "소파"}
        for question in ("소파 왜 뒤집어졌어?", "소파가 왜 넘어졌어?", "소파가 넘어진 이유가 뭐야?"):
            result = run_sequence_query(question, video_id="dog-video", events=[climb, scene])
            self.assertEqual(result["sequence_intent"], "when", question)
            self.assertEqual([item["source_event_id"] for item in result["results"]], [2], question)
            self.assertIn("소파가 뒤집어졌어요.", result["answer"])
            self.assertIn("직전에 반려동물이 소파 위로 올라가고 있었던 점을 보면", result["answer"])
            self.assertIn("그 행동이 영향을 준 것으로 보여요", result["answer"])
            self.assertNotIn("단정할 수는 없어요", result["answer"])
            self.assertEqual(result["answer"].count("."), 2)

    def test_why_question_does_not_blame_an_unrelated_or_distant_action(self):
        scene = {**event(2, 0, 30, "소파가 뒤집어졌어요"), "subject": "소파", "target_object": "소파"}
        other_object = {**event(1, 0, 27, "반려동물이 문 앞에서 서성이고 있어요"), "subject": "반려동물", "target_object": "문"}
        too_early = {**event(3, 0, 5, "반려동물이 소파 위로 올라갔어요"), "subject": "반려동물", "target_object": "소파"}
        for earlier in (other_object, too_early):
            result = run_sequence_query("소파 왜 뒤집어졌어?", video_id="dog-video", events=[earlier, scene])
            self.assertIn("왜 그랬는지는 영상만으로는 알 수 없어요", result["answer"])
            self.assertNotIn("그 때문에", result["answer"])

        only = run_sequence_query("소파 왜 뒤집어졌어?", video_id="dog-video", events=[scene])
        self.assertIn("알 수 없어요", only["answer"])
        self.assertNotIn("그 직전에는", only["answer"])

        # '언제' 질문에는 이유 문장을 붙이지 않는다.
        plain = run_sequence_query("소파가 언제 뒤집어졌어?", video_id="dog-video", events=[scene])
        self.assertNotIn("알 수 없어요", plain["answer"])
        self.assertNotIn("그 때문에", plain["answer"])

    def test_why_question_uses_the_cause_already_written_in_the_scene_description(self):
        # 장면 설명이 '강아지가 줄을 당기면서'처럼 원인을 담고 있으면 모른다고 덧붙이거나 관련 없는 직전 장면을 끌어오지 않는다.
        scene = offset_event(2, 22, 25, "강아지가 줄을 당기면서 벽에 걸려 있던 물건들이 바닥으로 떨어졌어요", scene=True)
        earlier = offset_event(1, 15, 20, "반려동물이 TV 쪽을 바라보며 서 있었어요")
        for question in ("물건들이 왜 떨어졌어?", "물건들이 떨어진 건 언제야?", "물건들이 왜, 언제 떨어졌어?"):
            result = run_sequence_query(question, video_id="dog-video", events=[earlier, scene])
            self.assertEqual([item["source_event_id"] for item in result["results"]], [2], question)
            self.assertIn("줄을 당기면서", result["answer"], question)
            self.assertIn("22~25초 사이", result["answer"], question)
            self.assertNotIn("알 수 없어요", result["answer"], question)
            self.assertNotIn("그 직전에는", result["answer"], question)

    def test_narrow_scene_change_interval_keeps_the_single_time(self):
        narrow = offset_event(3, 21, 23, "소파가 뒤집어졌어요", scene=True)
        self.assertIn("21초쯤", run_sequence_query("소파가 언제 뒤집어졌어?", video_id="dog-video", events=[narrow])["answer"])

    def test_fell_down_question_is_routed_to_stored_events(self):
        for question in ("물건들이 왜 떨어졌어?", "선반이 떨어진 건 언제야?", "물건이 떨어진 장면 보여줘"):
            self.assertTrue(is_sequence_query(question), question)

    def test_when_question_without_matching_scene_says_so(self):
        events = [event(1, 0, 2, "반려동물이 소파 위에 앉아 있어요")]
        result = run_sequence_query("소파가 언제 넘어졌어?", video_id="dog-video", events=events)

        self.assertEqual(result["results"], [])
        self.assertIn("찾지 못했어요", result["answer"])

    def test_orders_across_chunks_and_keeps_playable_evidence(self):
        events = [
            event(1, 1, 2, "잠을 잠"),
            event(2, 0, 40, "물을 마심"),
        ]
        result = run_sequence_query("무슨 순서로 행동했어?", video_id="dog-video", events=events)

        self.assertEqual([item["id"] for item in result["behavior_events"]], [2, 1])
        self.assertEqual([item["source_event_id"] for item in result["results"]], [2, 1])
        self.assertIn("먼저 물을 마셔요", result["answer"])
        self.assertIn("그다음에는 잠을 자요", result["answer"])
        self.assertEqual(result["total_event_count"], 2)

    def test_date_filter_excludes_unknown_timestamp(self):
        unknown = event(3, 0, 20, "미확인")
        unknown["source_frames"] = []
        result = run_sequence_query("행동 순서", recording_date="2026-11-05", events=[event(1, 0, 10, "움직임"), unknown])

        self.assertEqual(result["behavior_events"], [])
        self.assertIn("분석된 행동이 없어요", result["answer"])

    def test_four_event_demo_needs_larger_result_limit(self):
        events = [
            event(4, 1, 8, "다시 나타남"),
            event(2, 0, 20, "소파 위에 있음"),
            event(1, 0, 5, "바닥을 달림"),
            event(3, 1, 2, "소파에서 내려옴"),
        ]
        question = "강아지 행동을 시간순으로 알려줘"
        full = run_sequence_query(question, events=events, top_k=10)
        short = run_sequence_query(question, events=events, top_k=3)

        self.assertEqual([item["id"] for item in full["behavior_events"]], [1, 2, 3, 4])
        self.assertEqual([item["source_event_id"] for item in full["evidence_items"]], [1, 2, 3, 4])
        self.assertEqual(full["total_event_count"], 4)
        self.assertEqual(len(short["behavior_events"]), 3)
        self.assertIn("전체 4개 장면 중 처음 3개만", short["answer"])
        self.assertIn("이어서 소파에서 내려와요", short["answer"])

    def test_sequence_answer_reads_as_prose_without_changing_event_descriptions(self):
        events = [
            event(1, 0, 2, "사람과 함께 놀고 있는 모습입니다."),
            event(2, 1, 2, "사람 가까이에서 관심을 보이는 장면으로 보임."),
            event(3, 2, 2, "주인을 향해 소리를 내는 모습이다."),
        ]
        result = run_sequence_query("강아지가 어떤 순서로 행동했어?", events=events, top_k=3)

        self.assertIn("먼저 사람과 함께 놀고 있는 모습이 보여요.", result["answer"])
        self.assertIn("그다음에는 사람 가까이에서 관심을 보이는 장면으로 보여요.", result["answer"])
        self.assertIn("이어서 주인을 향해 소리를 내는 모습이 보여요.", result["answer"])
        self.assertNotIn("행동 이벤트", result["answer"])
        self.assertEqual([item["id"] for item in result["behavior_events"]], [1, 2, 3])

    def test_unreviewed_note_style_endings_read_naturally(self):
        cases = {
            "반려동물이 편안하게 누워 있는 모습이 관찰됨.": "반려동물이 편안하게 누워 있는 모습이 관찰돼요",
            "반려동물이 물 그릇에서 물을 마시는 모습을 보임.": "반려동물이 물 그릇에서 물을 마시는 모습을 보여요",
            "반려동물이 물 그릇에 다가가 물을 마시는 행동을 하고 있음.": "반려동물이 물 그릇에 다가가 물을 마시는 행동을 하고 있어요",
            "반려동물이 사료를 먹으며 식사 중인 상황으로 보인다.": "반려동물이 사료를 먹으며 식사 중인 상황으로 보여요",
            "반려동물이 사료 그릇에서 먹이를 섭취하고 있는 모습입니다.": "반려동물이 사료 그릇에서 먹이를 섭취하고 있는 모습이 보여요",
            "음식을 먹는 모습이며, 이는 건강을 유지하는 데 중요한 행동임.": "음식을 먹는 모습이며, 이는 건강을 유지하는 데 중요한 행동이에요",
            "반려동물이 6.0초 동안 움직임을 보인 것으로 추정되는 구간입니다.": "반려동물이 6.0초 동안 움직임을 보인 것으로 보여요",
            "소파에서 움직임": "소파에서 움직여요",
        }
        # 말투만 확인하므로 같은 행동이 묶이지 않도록 이벤트 사이를 충분히 띄운다.
        events = [event(i, i * 5, 2, text) for i, text in enumerate(cases, start=1)]
        result = run_sequence_query("행동 순서", events=events, top_k=10)
        for expected in cases.values():
            self.assertIn(expected + ".", result["answer"])
        self.assertNotIn("움직이에요", result["answer"])

    def test_consecutive_same_action_is_merged_into_one_step(self):
        events = [
            event(1, 0, 2, "반려동물이 침대에서 편안하게 누워 있는 모습이 관찰됨."),
            event(2, 1, 2, "반려동물이 물 그릇에서 물을 마시는 모습을 보임."),
            event(3, 2, 2, "반려동물이 물을 마시며 갈증을 해소하는 모습을 보임."),
            event(4, 3, 2, "반려동물이 물그릇에 다가가 수분을 섭취하는 행동을 보임."),
            event(5, 4, 2, "반려동물이 마당을 돌아다니며 탐색하는 모습이 관찰됨."),
        ]
        result = run_sequence_query("행동 순서 알려줘", events=events, top_k=10)

        self.assertEqual([item["source_event_id"] for item in result["results"]], [1, 2, 5])
        self.assertEqual([item["merged_count"] for item in result["results"]], [1, 3, 1])
        self.assertEqual([item["id"] for item in result["behavior_events"]], [1, 2, 3, 4, 5])
        self.assertIn("비슷한 장면이 모두 3번 이어져요.", result["answer"])
        self.assertEqual(result["total_event_count"], 5)
        self.assertEqual(result["total_step_count"], 3)

    def test_same_action_far_apart_or_unsure_is_not_merged(self):
        far = [
            event(1, 0, 2, "반려동물이 사료를 먹고 있는 모습이 보여요."),
            event(2, 6, 2, "반려동물이 사료를 먹고 있는 모습이 보여요."),
        ]
        waiting = [
            event(1, 0, 2, "반려동물이 자동 급식기 주변에서 음식을 기다리는 행동을 보여요."),
            event(2, 1, 2, "반려동물이 사료 그릇에서 먹이를 섭취하고 있는 모습이 보여요."),
        ]
        trying = [
            event(1, 0, 2, "반려동물이 물을 마시고 있는 모습이 보여요."),
            event(2, 1, 2, "반려동물이 물을 마시려고 다가가는 모습이 보여요."),
        ]
        for events in (far, waiting, trying):
            result = run_sequence_query("행동 순서 알려줘", events=events, top_k=10)
            self.assertEqual([item["merged_count"] for item in result["results"]], [1, 1])

    def test_stopped_action_between_same_actions_is_not_swallowed_into_one_step(self):
        events = [
            event(1, 0, 2, "고양이가 바닥에 놓인 그릇에서 음식을 먹는다."),
            event(2, 0, 6, "먹기를 멈추고 고개를 들어 카메라 방향을 바라본다."),
            event(3, 0, 10, "다시 고개를 숙여 그릇의 음식을 먹는다."),
        ]
        result = run_sequence_query("행동 순서 알려줘", events=events, top_k=10)

        self.assertEqual([item["source_event_id"] for item in result["results"]], [1, 2, 3])
        self.assertEqual([item["merged_count"] for item in result["results"]], [1, 1, 1])
        self.assertEqual(result["total_step_count"], 3)

    def test_model_labels_merge_only_continuing_events_of_the_same_type(self):
        def labeled(event_id, second, summary, action_type, continues, call_id="w1"):
            item = event(event_id, 0, second, summary)
            item["source_frames"][0]["event_labels"] = {
                "action_type": action_type, "continues_previous": continues, "call_id": call_id,
            }
            return item

        events = [
            labeled(1, 2, "반려동물이 거실 바닥을 빠르게 달려요.", "run", False),
            labeled(2, 6, "반려동물이 거실 곳곳을 계속 달려요.", "run", True),
            labeled(3, 10, "반려동물이 화면 오른쪽으로 걸어가요.", "walk", False),
            labeled(4, 14, "다른 반려동물이 화면 왼쪽에서 걸어와요.", "walk", False),
        ]
        result = run_sequence_query("행동 순서 알려줘", events=events, top_k=10)

        # 달리기 2개는 이어짐으로 한 단계가 되고, 타입이 같아도 이어짐이 아닌 걷기 2개는 따로 남는다.
        self.assertEqual([item["source_event_id"] for item in result["results"]], [1, 3, 4])
        self.assertEqual([item["merged_count"] for item in result["results"]], [2, 1, 1])
        self.assertEqual(result["results"][0]["merged_summaries"], [
            "반려동물이 거실 바닥을 빠르게 달려요", "반려동물이 거실 곳곳을 계속 달려요",
        ])
        self.assertIn("마지막에는 반려동물이 거실 곳곳을 계속 달려요.", result["answer"])

    def test_model_label_overrides_keyword_match_and_other_is_never_merged(self):
        def labeled(event_id, second, summary, action_type, continues, call_id="w1"):
            item = event(event_id, 0, second, summary)
            item["source_frames"][0]["event_labels"] = {
                "action_type": action_type, "continues_previous": continues, "call_id": call_id,
            }
            return item

        stopped = [
            labeled(1, 2, "고양이가 그릇에서 음식을 먹는다.", "eat", False),
            labeled(2, 6, "고양이가 그릇에서 음식을 계속 먹는다.", "look", True),
        ]
        others = [
            labeled(1, 2, "반려동물이 화분 쪽을 서성인다.", "other", False),
            labeled(2, 6, "반려동물이 화분 옆에서 서성인다.", "other", True),
        ]
        for events in (stopped, others):
            result = run_sequence_query("행동 순서 알려줘", events=events, top_k=10)
            self.assertEqual([item["merged_count"] for item in result["results"]], [1, 1])

    def test_events_from_different_model_calls_fall_back_to_keywords_unless_labeled_types_differ(self):
        def labeled(event_id, chunk, summary, action_type, call_id):
            item = event(event_id, chunk, 2, summary)
            item["source_frames"][0]["event_labels"] = {
                "action_type": action_type, "continues_previous": False, "call_id": call_id,
            }
            return item

        # 서로 다른 청크(호출)의 같은 행동은 continues_previous가 항상 false라, 기존처럼 키워드로 이어 붙인다.
        drinking = [
            labeled(1, 0, "반려동물이 물 그릇에서 물을 마시는 모습을 보임.", "drink", "chunk0"),
            labeled(2, 1, "반려동물이 물을 마시며 갈증을 해소하는 모습을 보임.", "drink", "chunk1"),
        ]
        self.assertEqual([i["merged_count"] for i in run_sequence_query("행동 순서 알려줘", events=drinking, top_k=10)["results"]], [2])
        # 둘 다 라벨이 있고 타입이 다르면 키워드가 같아 보여도 묶지 않는다.
        different = [
            labeled(1, 0, "반려동물이 물 그릇에서 물을 마시는 모습을 보임.", "drink", "chunk0"),
            labeled(2, 1, "반려동물이 물을 마시다 정면을 보는 모습을 보임.", "look", "chunk1"),
        ]
        self.assertEqual([i["merged_count"] for i in run_sequence_query("행동 순서 알려줘", events=different, top_k=10)["results"]], [1, 1])

    def test_unlabeled_next_to_labeled_event_uses_the_keyword_rule(self):
        legacy = event(1, 0, 2, "반려동물이 물 그릇에서 물을 마시는 모습을 보임.")
        labeled_next = event(2, 1, 2, "반려동물이 물을 마시며 갈증을 해소하는 모습을 보임.")
        labeled_next["source_frames"][0]["event_labels"] = {"action_type": "drink", "continues_previous": False, "call_id": "c1"}
        result = run_sequence_query("행동 순서 알려줘", events=[legacy, labeled_next], top_k=10)
        self.assertEqual([item["merged_count"] for item in result["results"]], [2])

    def test_scene_change_statement_without_when_finds_the_moment(self):
        events = [
            event(1, 0, 2, "반려동물이 소파 위에서 앞쪽을 바라보고 있어요"),
            event(2, 0, 20, "소파가 뒤집혀서 바닥에 쓰러졌어요"),
        ]
        for question in ("소파가 넘어진 장면 보여줘", "쇼파가 넘어졌어?", "소파가 쓰러진 적 있어?"):
            self.assertTrue(is_sequence_query(question), question)
            result = run_sequence_query(question, video_id="dog-video", events=events, top_k=10)
            self.assertEqual(result["sequence_intent"], "when", question)
            self.assertEqual([item["source_event_id"] for item in result["results"]], [2], question)
            self.assertIn("소파가 뒤집혀서 바닥에 쓰러졌어요", result["answer"])
        # 반려동물 자신의 동작이나 물건이 없는 질문은 장면 변화 질문으로 보지 않는다.
        self.assertFalse(is_sequence_query("강아지가 넘어졌어?"))
        self.assertEqual(run_sequence_query("소파가 넘어진 장면 보여줘", events=events, top_k=10)["query"], "소파가 넘어진 장면 보여줘")

    def test_timeline_question_with_a_place_keeps_only_that_place(self):
        events = [
            event(1, 0, 2, "반려동물이 소파 위에서 앞쪽을 바라보고 있어요"),
            event(2, 0, 10, "반려동물이 사료 그릇 앞에서 서성이고 있어요"),
            event(3, 0, 20, "반려동물이 소파에서 내려와 화면 오른쪽으로 이동하고 있어요"),
            event(4, 0, 30, "반려동물이 문 앞에서 기다리고 있어요"),
        ]
        for question in ("강아지가 소파에서 뭐했어?", "소파 위에서 뭐했어?", "쇼파에서 뭐했어?"):
            result = run_sequence_query(question, video_id="dog-video", events=events, top_k=10)
            self.assertEqual([item["source_event_id"] for item in result["results"]], [1, 3], question)
            self.assertTrue(result["answer"].startswith("소파와 관련된 행동을 모았어요."), question)
            self.assertEqual(result["total_step_count"], 2)
            self.assertEqual(result["total_event_count"], 4)

    def test_timeline_question_with_a_place_that_never_appears_says_so(self):
        events = [
            event(1, 0, 2, "반려동물이 소파 위에서 앞쪽을 바라보고 있어요"),
            event(2, 0, 10, "반려동물이 사료 그릇 앞에서 서성이고 있어요"),
        ]
        result = run_sequence_query("강아지가 의자에서 뭐했어?", video_id="dog-video", events=events, top_k=10)
        self.assertEqual(result["results"], [])
        self.assertIn("의자와 관련된 행동을 찾지 못했어요", result["answer"])

    def test_generic_or_missing_place_words_do_not_filter_the_timeline(self):
        events = [
            event(1, 0, 2, "반려동물이 소파 위에서 앞쪽을 바라보고 있어요"),
            event(2, 0, 10, "반려동물이 사료 그릇 앞에서 서성이고 있어요"),
        ]
        for question in ("오늘 집에서 뭐했어?", "오늘 강아지가 어떤 순서로 행동했어?", "행동 순서 알려줘"):
            result = run_sequence_query(question, video_id="dog-video", events=events, top_k=10)
            self.assertEqual([item["source_event_id"] for item in result["results"]], [1, 2], question)
        self.assertNotIn("관련된 행동을 모았어요", result["answer"])

    def test_reviewed_video_omits_unverified_events_and_uses_reviewed_anchor(self):
        approved = event(59, 5, 2, "잘못된 예전 설명")
        approved["video_id"] = "funny_moments"
        approved["source_frames"] = [
            {"s3_key": "frames/funny_moments/petcam_20261014_161557_005_frame_2.00.jpg", "timestamp": 2.0},
            {"s3_key": "frames/funny_moments/petcam_20261014_161557_005_frame_28.00.jpg", "timestamp": 28.0},
        ]
        rejected = event(60, 6, 2, "물이 튀는 장치와 상호작용")
        rejected["video_id"] = "funny_moments"
        result = run_sequence_query("어떤 순서로 행동했어?", video_id="funny_moments", events=[rejected, approved])
        self.assertEqual([item["id"] for item in result["behavior_events"]], [59])
        self.assertEqual(result["results"][0]["timestamp"], 2.0)
        self.assertIn("문 아래 출입구", result["answer"])
        self.assertEqual(result["excluded_event_count"], 1)

    def test_relative_questions_return_only_neighbor_or_honest_no_evidence(self):
        events = [
            event(1, 0, 2, "침대 위에 있음"),
            event(2, 1, 2, "문 아래 출입구로 몸을 내밈"),
            event(3, 2, 2, "마당에서 걸음"),
        ]
        after = run_sequence_query("문 아래로 몸을 내민 다음 뭐했어?", video_id="dog-video", events=events)
        before = run_sequence_query("문 아래로 몸을 내밀기 전에 뭐했어?", video_id="dog-video", events=events)
        last = run_sequence_query("마지막에는 뭐했어?", video_id="dog-video", events=events)
        no_next = run_sequence_query("마당에서 걸은 다음 뭐했어?", video_id="dog-video", events=events)
        self.assertEqual([item["source_event_id"] for item in after["results"]], [3])
        self.assertEqual([item["source_event_id"] for item in before["results"]], [1])
        self.assertEqual([item["source_event_id"] for item in last["results"]], [3])
        self.assertEqual(no_next["results"], [])
        self.assertIn("그 뒤로는 기록된 장면이 없어요", no_next["answer"])
        self.assertIn("먼저 문 아래 출입구로 몸을 내밀어요. 그다음에는 마당에서 걸어요.", after["answer"])
        self.assertNotIn("‘", after["answer"])

    def test_does_not_treat_pushing_through_door_as_confirmed_exit(self):
        events = [event(1, 0, 2, "문 아래 출입구로 몸을 내밈"), event(2, 1, 2, "마당에서 걸음")]
        result = run_sequence_query("문을 나간 다음 뭐했어?", video_id="dog-video", events=events)
        self.assertEqual(result["results"], [])
        self.assertIn("질문하신 행동까지는 보이지 않아요", result["answer"])

    def test_relative_question_requires_unambiguous_anchor_and_video(self):
        events = [event(1, 0, 2, "문 앞에 있음"), event(2, 1, 2, "문을 통과함")]
        ambiguous = run_sequence_query("문 다음 뭐했어?", video_id="dog-video", events=events)
        no_video = run_sequence_query("문 다음 뭐했어?", events=events)
        self.assertEqual(ambiguous["results"], [])
        self.assertIn("하나로 좁히지", ambiguous["answer"])
        self.assertIn("영상", no_video["answer"])

    def test_each_step_carries_ordered_frames_inside_playback_window(self):
        multi = event(10, 2, 10, "소파에서 내려옴")
        multi["source_frames"] = [
            {"s3_key": f"frames/dog-video/petcam_20261104_090000_002_frame_{sec}.00.jpg", "timestamp": float(sec)}
            for sec in (14, 8, 10, 11, 12, 13, 40)
        ]
        result = run_sequence_query("행동 순서", events=[multi])
        step = result["results"][0]

        self.assertEqual(step["summary"], "소파에서 내려와요")
        timestamps = [item["timestamp"] for item in step["step_frames"]]
        self.assertEqual(timestamps, sorted(timestamps))
        self.assertLessEqual(len(timestamps), 4)
        self.assertNotIn(40.0, timestamps)
        self.assertIn(step["timestamp"], timestamps)


class SequenceRoutingTests(unittest.TestCase):
    """run_rag_query가 집계형·이벤트 근거 질문·시퀀스형을 올바른 순서로 가르는지 확인한다."""

    @classmethod
    def setUpClass(cls):
        global rag
        from pipeline.search import rag_chain as rag

    def test_sequence_question_skips_frame_search_and_reads_full_timeline(self):
        events = [event(2, 0, 40, "물을 마심"), event(1, 1, 2, "잠을 잠")]
        # CLIP/torch를 불러오지 않도록 vector_store를 가짜 모듈로 바꾼다. 시퀀스 경로가 검색을 건너뛰어야 한다.
        fake_vector_store = MagicMock()
        with patch("db.behavior_events.get_behavior_events_for_aggregation", return_value=events), \
                patch.dict(sys.modules, {"pipeline.storage.vector_store": fake_vector_store}):
            result = rag.run_rag_query("오늘 강아지가 어떤 순서로 행동했어?", video_id="dog-video", top_k=5)

        fake_vector_store.search_with_query_expansion.assert_not_called()
        self.assertEqual(result["query_type"], "sequence")
        self.assertEqual([item["id"] for item in result["behavior_events"]], [2, 1])

    def test_sequence_question_shows_full_timeline_even_with_small_top_k(self):
        events = [event(i, i, 2, f"행동 {i}") for i in range(1, 7)]
        fake_vector_store = MagicMock()
        with patch("db.behavior_events.get_behavior_events_for_aggregation", return_value=events), \
                patch.dict(sys.modules, {"pipeline.storage.vector_store": fake_vector_store}):
            result = rag.run_rag_query("오늘 강아지가 어떤 순서로 행동했어?", video_id="dog-video", top_k=3)

        self.assertEqual(len(result["results"]), 6)
        self.assertNotIn("처음", result["answer"])

    def test_count_question_stays_aggregate_even_with_sequence_words(self):
        with patch.object(rag, "_run_aggregate_query", return_value={"aggregate_result": None}) as aggregate, \
                patch.object(rag, "run_sequence_query") as sequence:
            rag.run_rag_query("물 마시고 나서 몇 번 먹었어?", video_id="dog-video")

        aggregate.assert_called_once()
        sequence.assert_not_called()

    def test_suggested_question_keeps_its_source_event(self):
        source = {"id": 7, "video_id": "dog-video", "start_time": 1.0, "end_time": 5.0}
        with patch.object(rag, "_resolve_source_event", return_value=source), \
                patch.object(rag, "_run_event_grounded_query", return_value={"answer": "grounded"}) as grounded, \
                patch.object(rag, "run_sequence_query") as sequence:
            result = rag.run_rag_query("행동 순서를 알려줘", video_id="dog-video", source_event_id=7)

        grounded.assert_called_once()
        sequence.assert_not_called()
        self.assertEqual(result["answer"], "grounded")


class RouterAgreesWithSequenceHandlerTests(unittest.TestCase):
    """라우터의 SEQUENCE 판정과 실제 순서 처리의 판정이 같은 사전을 쓰는지 확인한다."""

    QUERIES = (
        "행동 순서 알려줘", "시간순으로 뭐했어?", "물 마신 뒤에 뭐했어?", "밥 먹기 전에 뭐했어?",
        "수영장 장면 다음에 뭐했어?", "문 열고 나서 뭐했어?", "먼저 한 행동이 뭐야?", "나중에 뭐했어?",
        "이전에 뭐했어?", "마지막에는 뭐했어?", "오늘 뭐했어?", "물 마시다가 뭐했어?",
        "강아지가 소파 위에 있나요?", "강아지가 물을 마셨나요?", "오전에 어디 있었어?", "뒤뜰에서 뭐했어?",
    )

    def test_router_sequence_matches_is_sequence_query(self):
        from pipeline.search.question_router import QuestionType, classify_with_rules

        for query in self.QUERIES:
            with self.subTest(query=query):
                decision = classify_with_rules(query)
                if decision.question_type == QuestionType.AGGREGATE:
                    continue
                self.assertEqual(decision.question_type == QuestionType.SEQUENCE, is_sequence_query(query))

    def test_count_question_stays_aggregate_not_sequence(self):
        from pipeline.search.question_router import QuestionType, classify_with_rules

        self.assertEqual(classify_with_rules("물을 몇 번 마시고 나서 쉬었어?").question_type, QuestionType.AGGREGATE)



class WidenStepSpanTests(unittest.TestCase):
    def _card(self, video, start, end):
        return {"video_id": video, "event_start": start, "event_end": end}

    def _group(self, end):
        return [(None, {"end_time": end})]

    def test_instant_event_is_widened_symmetrically(self):
        from pipeline.search.sequence_query import _widen_step_spans

        cards = [self._card("v", 10.0, 10.1)]
        _widen_step_spans(cards, [self._group(10.1)])
        self.assertAlmostEqual(cards[0]["event_start"], 8.55, places=2)
        self.assertAlmostEqual(cards[0]["event_end"], 11.55, places=2)
        self.assertEqual(cards[0]["raw_event_start"], 10.0)

    def test_neighbouring_steps_do_not_overlap(self):
        from pipeline.search.sequence_query import _widen_step_spans

        cards = [self._card("v", 2.0, 2.1), self._card("v", 3.0, 3.1)]
        _widen_step_spans(cards, [self._group(2.1), self._group(3.1)])
        self.assertLess(cards[0]["event_end"], 3.0)
        self.assertLessEqual(cards[0]["event_end"], cards[1]["event_start"])

    def test_long_event_and_start_of_video_are_kept(self):
        from pipeline.search.sequence_query import _widen_step_spans

        cards = [self._card("v", 0.0, 0.1), self._card("v", 20.0, 30.0)]
        _widen_step_spans(cards, [self._group(0.1), self._group(30.0)])
        self.assertEqual(cards[0]["event_start"], 0.0)
        self.assertEqual((cards[1]["event_start"], cards[1]["event_end"]), (20.0, 30.0))

    def test_event_with_real_span_is_not_widened(self):
        from pipeline.search.sequence_query import _widen_step_spans

        cards = [self._card("v", 5.5, 7.5)]
        _widen_step_spans(cards, [self._group(7.5)])
        self.assertEqual((cards[0]["event_start"], cards[0]["event_end"]), (5.5, 7.5))

    def test_merged_group_uses_last_member_end(self):
        from pipeline.search.sequence_query import _widen_step_spans

        cards = [self._card("v", 5.0, 9.0)]
        _widen_step_spans(cards, [[(None, {"end_time": 9.0}), (None, {"end_time": 14.0})]])
        self.assertEqual(cards[0]["event_end"], 14.0)

if __name__ == "__main__":
    unittest.main()
