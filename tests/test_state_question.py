from pipeline.search import rag_chain
from pipeline.search.rag_chain import _run_state_query, is_state_question


def _event(i, summary, interest=0.5):
    return {
        "id": i, "video_id": "v1", "start_time": 1.0, "end_time": 5.0,
        "summary": summary, "interestingness": interest,
        "source_frames": [{"frame_id": f"f{i}", "timestamp": 2.0, "s3_key": f"k{i}"}],
    }


def test_state_question_detection():
    assert is_state_question("기분이 어때보여?")
    assert is_state_question("코코 감정 어때?")
    assert not is_state_question("밥 먹는 장면 찾아줘")
    assert not is_state_question("오늘 뭐했어?")


def test_mood_answer_describes_appearance_not_scene(monkeypatch):
    events = [_event(1, "반려동물이 바닥에 누워 쉬고 있음"), _event(2, "반려동물이 잠을 자고 있음"),
              _event(3, "반려동물이 사료를 먹음")]
    monkeypatch.setattr(rag_chain, "get_behavior_events_for_aggregation", lambda **kw: events)
    result = _run_state_query("기분이 어때보여?", "v1", 5, None, None)
    assert "편안해 보여요" in result["answer"]  # 식사 장면이 있어도 쉬는 모습을 먼저 본다
    assert "정확히 알 수" not in result["answer"]
    assert "가장 가까운 후보" not in result["answer"]
    assert result["results"]


def test_mood_answer_without_events(monkeypatch):
    monkeypatch.setattr(rag_chain, "get_behavior_events_for_aggregation", lambda **kw: [])
    result = _run_state_query("기분이 어때보여?", "v1", 5, None, None)
    assert result["results"] == []
    assert "기록이 아직 없어서" in result["answer"]


def test_obstacle_word_is_not_a_drinking_scene():
    from pipeline.search.rag_chain import _event_state_bucket
    event = {"summary": "반려동물이 장애물을 넘으려는 시도를 하며 활동적인 모습을 보임."}
    assert _event_state_bucket(event) == "lively"


def test_global_state_keeps_behaviors_separate(monkeypatch):
    events = [_event(1, "소파에 누워 쉬는 모습", 0.9),
              _event(2, "잠을 자고 있음", 0.8),
              {**_event(3, "밖에서 달리는 모습"), "video_id": "v2"}]
    monkeypatch.setattr(rag_chain, "get_behavior_events_for_aggregation", lambda **kw: events)
    result = _run_state_query("기분이 어때?", None, 2, None, None)
    assert not result["used_llm"]
    assert [(r["video_id"], r["summary"]) for r in result["results"]] == [
        ("v1", "편안해 보여요 · 소파에 누워 쉬는 모습"), ("v2", "활기차 보여요 · 밖에서 달리는 모습")]


def test_state_uses_only_selected_playable_events(monkeypatch):
    rows = [_event(1, "누워 쉬는 모습"), {**_event(2, "달리는 모습"), "video_id": "v2"},
            {**_event(3, "짖는 모습"), "source_frames": []}]
    monkeypatch.setattr(rag_chain, "get_behavior_events_for_aggregation", lambda **kw: rows)
    result = _run_state_query("기분이 어때?", "v1", 3, None, None)
    assert result["behavior_events"] == [rows[0]]


def test_first_scene_mood_survives_video_selection(monkeypatch):
    events = [_event(1, "음식을 먹고 있어요", 0.9), _event(2, "몸을 뒤척이며 놀고 있어요")]
    monkeypatch.setattr(rag_chain, "get_behavior_events_for_aggregation", lambda **kw: events)
    preview, detail = [_run_state_query("기분이 어때?", v, 3, None, None) for v in (None, "v1")]
    assert preview["results"][0] == detail["results"][0]
    assert "특별히 불안해 보이지는 않아요" in detail["answer"]  # 먹는 장면은 기분을 단정하지 않고 중립으로 답한다
    assert "신나" in detail["results"][1]["summary"]
    assert "신나" not in detail["answer"]


def test_species_in_mixed_video_and_global_search(monkeypatch):
    unknown = _event(1, "반려동물이 음식을 먹음", 0.99)
    unknown["source_frames"][0]["object_labels"] = ["dog"]
    cat = _event(2, "고양이가 쓰레기통을 탐색", 0.9)
    dog = _event(3, "강아지가 달리는 모습")
    rows = [unknown, cat, dog]
    monkeypatch.setattr(rag_chain, "get_behavior_events_for_aggregation", lambda **kw: rows)
    for video in (None, "v1"):
        for species, expected in [("강아지", dog), ("고양이", cat)]:
            result = _run_state_query(species + " 기분이 어때?", video, 3, None, None)
            assert result["behavior_events"] == [expected]
    dog["source_frames"][0]["object_labels"] = ["cat"]
    result = _run_state_query("강아지 기분이 어때?", "v1", 3, None, None)
    assert not result["results"] and "어려워요" in result["answer"]


def test_today_does_not_use_undated_or_old_footage(monkeypatch):
    old = _event(1, "누워 쉬고 있음")
    old["source_frames"][0].update(source_type="petcam", captured_at="2020-01-01T02:00:00+09:00")
    monkeypatch.setattr(rag_chain, "get_behavior_events_for_aggregation", lambda **kw: [old, _event(2, "달리는 모습")])
    result = _run_state_query("오늘 기분이 어때 보여?", "v1", 3, None, None)
    assert not result["results"]
    assert "오늘" in result["answer"] and "어려워요" in result["answer"]


def test_eating_alone_is_not_a_mood(monkeypatch):
    monkeypatch.setattr(rag_chain, "get_behavior_events_for_aggregation", lambda **kw: [_event(1, "밥을 먹고 있어요")])
    answer = _run_state_query("기분이 어때?", "v1", 3, None, None)["answer"]
    assert "특별히 불안해 보이지는 않아요" in answer and "여유" not in answer


def test_scene_mood_answers_even_without_emotion_cue():
    from pipeline.search.rag_chain import _scene_mood
    assert _scene_mood("반려동물이 물을 마시는 것으로 보임")[0] == "특별히 불안해 보이지는 않아요"
    assert _scene_mood("강아지가 거실 바닥을 지나감")[0] == "차분해 보여요"
    assert _scene_mood("강아지가 소파 위에 올라감")[0] == "활기차 보여요"
    assert _scene_mood("뭔가를 하고 있음")[0] == "특별히 불안해 보이지는 않아요"
    assert _scene_mood("동작을 확인하지 못했음") is None  # 불분명하다고 적힌 설명은 그대로 물러선다
    assert _scene_mood("   ") is None
