from pipeline.search import rag_chain as rag


def event(i, action, labels, video="a"):
    return {"id": i, "video_id": video, "action": action, "interestingness": 1 / i,
            "start_time": i, "end_time": i + 1,
            "source_frames": [{"timestamp": i, "s3_key": str(i), "object_labels": labels}]}


def test_recommendations_use_visible_pets_and_distinct_actions(monkeypatch):
    rows = [event(1, "고양이가 장난감을 건드림", ["chair"]),
            event(2, "고양이가 장난감을 물고 있음", ["cat"]),
            event(3, "고양이가 장난감을 건드림", ["cat"]),
            event(4, "강아지가 잠을 자고 있음", ["dog"], "b"),
            event(5, "고양이가 놀고 있지 않음", ["cat"])]
    monkeypatch.setattr(rag, "get_behavior_events_for_aggregation", lambda **kw: rows)
    result = rag.run_rag_query("귀여운 장면들 보여줘", top_k=3)
    assert result["query_type"] == "recommendation"
    assert result["behavior_events"] == [rows[1], rows[3]]
    assert all(r["match_level"] == "recommended_scene" for r in result["results"])
    assert "장난감 놀이" in result["results"][0]["summary"]
    assert not rag.run_rag_query("강아지 귀여운 장면 보여줘", video_id="a")["results"]
    assert not rag.run_rag_query("웃긴 장면 보여줘")["results"]


def test_theme_routing():
    for word in ("귀여운", "웃긴", "활발한", "편안한"):
        assert rag._recommendation_theme(word + " 장면 보여줘") == word
    for q in ("밥 먹는 장면 보여줘", "편안해 보여?", "귀여운 강아지가 물 마신 횟수"):
        assert not rag._recommendation_theme(q)
