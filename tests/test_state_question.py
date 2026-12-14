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
    monkeypatch.setattr(rag_chain, "get_top_behavior_events", lambda **kw: events)
    result = _run_state_query("기분이 어때보여?", "v1", 5, None, None)
    assert "편안해 보여요" in result["answer"]  # 식사 장면이 있어도 쉬는 모습을 먼저 본다
    assert "정확히 알 수" not in result["answer"]
    assert "가장 가까운 후보" not in result["answer"]
    assert result["results"]


def test_mood_answer_without_events(monkeypatch):
    monkeypatch.setattr(rag_chain, "get_top_behavior_events", lambda **kw: [])
    result = _run_state_query("기분이 어때보여?", "v1", 5, None, None)
    assert result["results"] == []
    assert "기록이 아직 없어서" in result["answer"]


def test_obstacle_word_is_not_a_drinking_scene():
    from pipeline.search.rag_chain import _event_state_bucket
    event = {"summary": "반려동물이 장애물을 넘으려는 시도를 하며 활동적인 모습을 보임."}
    assert _event_state_bucket(event) == "lively"
