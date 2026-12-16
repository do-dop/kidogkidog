from pipeline.search import query_suggester as qs


def _ev(i, **f):
    return {"id": i, "video_id": "v", "start_time": 2, "end_time": 8, "interestingness": 0.5,
            "subject": "반려동물", "action": "", "summary": "", "target_object": ""} | f


def test_one_shared_word_does_not_link_an_event():
    person = _ev(1, action="문 앞에 있는 사람에게 흥미를 보임",
                 summary="반려동물이 문 앞에 있는 사람에게 흥미를 보이는 모습입니다.")
    assert qs._question_event_score("고양이가 보이는 장면 보여줘", person) < qs._MIN_LINK_SCORE
    assert qs._best_event_for_question("고양이가 보이는 장면 보여줘", [person]) is None


def test_animal_question_links_only_to_that_animal():
    dog = _ev(1, subject="강아지", action="소파에 올라감", summary="강아지가 소파에 올라감")
    cat = _ev(2, subject="고양이", action="소파에 올라감", summary="고양이가 소파에 올라감")
    generic = _ev(3, action="소파에 올라감", summary="반려동물이 소파에 올라감")
    assert qs._best_event_for_question("고양이가 소파에 올라간 장면이 있어?", [dog, generic, cat])["id"] == 2
    assert qs._best_event_for_question("고양이가 소파에 올라간 장면이 있어?", [dog, generic]) is None
    assert qs._best_event_for_question("소파에 올라간 장면이 있어?", [generic])["id"] == 3


def test_species_presence_label_is_not_pinned_to_one_event(monkeypatch):
    events = [_ev(1, subject="고양이", action="움직임", summary="고양이가 움직임")]
    monkeypatch.setattr(qs, "get_top_behavior_events", lambda **kw: events)
    monkeypatch.setattr(qs, "_generate_video_specific_questions", lambda *a, **k: ["고양이가 보이는 장면 보여줘"])
    monkeypatch.setenv("OPENAI_API_KEY", "")
    items = qs.suggest_query_items(video_id="v", limit=3)
    chip = next(i for i in items if i["question"] == "고양이가 보이는 장면 보여줘")
    assert chip["source_event_id"] is None and chip["event_start"] is None
