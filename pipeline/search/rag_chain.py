import math
import os
import re
import time
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from typing import Any

from pipeline.search.query_analyzer import build_prompt_hint
from db.behavior_events import (
    get_behavior_events,
    get_behavior_event_by_id,
    get_behavior_events_for_aggregation,
    get_top_behavior_events,
    get_behavior_events_overlapping,
)
from pipeline.search.aggregate_query import ACTION_PATTERNS, count_episodes, event_matches_action, is_scene_event, parse_count_action
from pipeline.search.event_text_search import best_specific_event, event_as_search_result
from pipeline.search.question_router import QuestionType, classify_with_rules
from pipeline.search.sequence_query import NEIGHBOR_QUESTIONS, has_explicit_sequence_intent, is_sequence_query, run_sequence_query
from pipeline.search.object_presence import find_presence_scenes, find_qualified_presence_candidates
from pipeline.search.grounded_action_search import find_grounded_action_scenes, find_action_event_scenes
from pipeline.search.video_time import format_event_time, format_frame_time
from pipeline.search.species_verification import confirmed_cat_frame_ids
from pipeline.search.color_grounding import asks_about_color, include_explicit_color_events, verify_color_results
from pipeline.search.scene_verification import verify_uncertain_scene
from pipeline.search.query_normalization import normalize_search_query
from pipeline.search.interpretive_query import (
    build_interpretive_answer,
    interpretive_question_kind,
    select_context_events,
)
from pipeline.search.ambiguous_fallback import (
    build_contextual_answer,
    choose_context_events,
    is_inferential_question,
)
from pipeline.storage.capture_time import trusted_capture_time

SEQUENCE_MIN_RESULTS = 10


DEFAULT_FALLBACK_MESSAGE = (
    "현재 OPENAI_API_KEY가 설정되어 있지 않아 LLM 답변은 생성하지 못했습니다. "
    "대신 분석된 행동 이벤트와 검색된 프레임 metadata를 기준으로 결과를 확인해주세요."
)

# 스테이징 영상으로 측정한 CLIP(ViT-L/14) 최상위 유사도: 관련 질문 0.249~0.285, 무관한 질문 0.161~0.214.
# 둘 사이의 중간값을 기본 기준으로 쓴다. 영상이나 모델이 바뀌면 SEARCH_MIN_SCORE로 조정한다.
DEFAULT_MIN_SEARCH_SCORE = 0.23

# 기준 점수에는 못 미치지만 가장 가까운 장면을 "비슷한 장면"으로 보여 줄 하한. 무관한 질문의 최고 점수가
# 0.161~0.214까지 나왔으므로 정확히 맞는 장면으로 말하지 않고, 결과와 답변에 정확하지 않다고 밝힌다. 0이면 끈다.
DEFAULT_RELATED_MIN_SCORE = 0.20
MAX_RELATED_FRAMES = 3

# 행동 이벤트가 질문과 맞는다고 보려면 _behavior_query_score의 키워드 그룹이 하나 이상 일치해야 한다.
# 0.3점짜리 단어 일치("장면" 같은 흔한 단어)만으로는 근거로 삼지 않는다.
_MIN_EVENT_KEYWORD_SCORE = 1.0


# 프레임이 많은 영상은 질문과 무관해도 한 프레임쯤 높은 점수가 나오기 쉬워 전역 검색에서 위로 올라온다.
# 점수에서 beta * ln(영상의 색인 프레임 수)를 빼 이 쏠림을 줄인다. 0이면 끈다.
# 스테이징 질문 38개로 측정한 값이다(experiments/ranking-2026-11-19/REPORT.md).
DEFAULT_FRAME_COUNT_PENALTY = 0.01
_FRAME_COUNT_CACHE_SECONDS = 300
_frame_count_cache: dict[str, Any] = {"at": 0.0, "counts": {}}


def _frame_count_penalty() -> float:
    try:
        return max(0.0, float(os.getenv("RANK_FRAME_COUNT_PENALTY", DEFAULT_FRAME_COUNT_PENALTY)))
    except ValueError:
        return DEFAULT_FRAME_COUNT_PENALTY


def _video_frame_counts() -> dict[str, int]:
    now = time.monotonic()
    if _frame_count_cache["counts"] and now - _frame_count_cache["at"] < _FRAME_COUNT_CACHE_SECONDS:
        return _frame_count_cache["counts"]
    from pipeline.storage.vector_store import get_video_frame_counts

    counts = get_video_frame_counts()
    _frame_count_cache.update(at=now, counts=counts)
    return counts


def _apply_frame_count_penalty(frames: list[dict[str, Any]], video_id: str | None) -> list[dict[str, Any]]:
    """전역 검색일 때만 영상 크기에 따른 점수 쏠림을 보정하고 점수 순으로 다시 정렬한다.

    영상을 지정한 검색은 같은 영상 안의 순위라 보정하지 않는다. 원래 CLIP 점수는 clip_score에 남긴다.
    """
    beta = _frame_count_penalty()
    if video_id or beta <= 0 or len(frames) < 2:
        return frames
    try:
        counts = _video_frame_counts()
    except Exception as exc:
        print(f"영상 프레임 수 조회 실패(순위 보정 생략): {exc}", flush=True)
        return frames

    adjusted = []
    for frame in frames:
        size = counts.get(frame.get("video_id"))
        score = float(frame.get("score") or 0.0)
        if size and size > 1:
            frame = {**frame, "clip_score": score, "score": score - beta * math.log(size)}
        adjusted.append(frame)
    return sorted(adjusted, key=lambda item: float(item.get("score") or 0.0), reverse=True)


def _related_min_score() -> float:
    try:
        return float(os.getenv("SEARCH_RELATED_MIN_SCORE", DEFAULT_RELATED_MIN_SCORE))
    except ValueError:
        return DEFAULT_RELATED_MIN_SCORE


def _min_search_score() -> float:
    try:
        return float(os.getenv("SEARCH_MIN_SCORE", DEFAULT_MIN_SEARCH_SCORE))
    except ValueError:
        return DEFAULT_MIN_SEARCH_SCORE


def _clarify_scene_query(
    query: str,
    video_id: str | None,
    recording_date: str | None,
    time_range: dict[str, int] | None,
) -> dict[str, Any]:
    from pipeline.search.query_clarification import build_scene_clarification

    events = []
    if video_id:
        try:
            events = get_behavior_events_for_aggregation(video_id=video_id)
            events = _filter_events_by_datetime(events, recording_date, time_range)
        except Exception as exc:
            print(f"장면 재질의 후보 조회 실패: {exc}", flush=True)
    clarification = build_scene_clarification(query, events)
    result = _empty_aggregate_result(query, video_id, clarification["question"])
    result["clarification"] = clarification
    return result


def _is_mood_comparison(query: str) -> bool:
    early = re.search(r"앞부분|초반|처음|시작", query)
    late = re.search(r"뒷부분|후반|마지막|끝", query)
    mood = re.search(r"기분|감정|분위기|컨디션|상태|달라|변화", query)
    return bool(early and late and mood)


def _run_mood_comparison(
    query: str, video_id: str, recording_date: str | None,
    time_range: dict[str, int] | None,
) -> dict[str, Any]:
    """Compare observations from the start and end of the selected recording."""
    try:
        events = _filter_events_by_datetime(
            get_behavior_events(video_id=video_id, limit=300), recording_date, time_range,
        )
    except Exception as exc:
        print(f"앞뒤 기분 비교 행동 조회 실패: {type(exc).__name__}", flush=True)
        events = []

    def position(event: dict[str, Any]) -> float:
        try:
            label = format_event_time(event, float(event.get("start_time") or 0))
            value = 0.0
            for part in label.split(":"):
                value = value * 60 + float(part)
            return value
        except (TypeError, ValueError):
            return float("inf")

    ordered = sorted((event for event in events if event.get("action") or event.get("summary")), key=position)
    chosen = [ordered[0], ordered[-1]] if len(ordered) > 1 else ordered
    cards = []
    for event in chosen:
        card = event_as_search_result(event, float(event.get("confidence") or 0.5))
        if card and card.get("s3_key"):
            card["match_level"] = "interpretive_context"
            cards.append(card)
    if len(chosen) == 2:
        from pipeline.search.ambiguous_fallback import build_comparison_answer
        answer = build_comparison_answer(query, chosen)
    elif chosen:
        from pipeline.search.ambiguous_fallback import _observed_sentence
        answer = ("앞부분과 뒷부분의 기분 차이는 뚜렷하게 느껴지지 않아요. "
                  + _observed_sentence(chosen[0]))
    else:
        answer = "앞과 뒤의 기분을 비교할 영상 행동이 아직 준비되지 않았어요. 앞부분이나 뒷부분의 장면을 지정해 주시면 그 장면부터 살펴볼게요."
    return {"query": query, "video_id": video_id, "answer": answer,
            "results": cards, "evidence_items": cards, "behavior_events": chosen,
            "used_llm": bool(chosen), "query_type": "comparison"}


def run_rag_query(
    query: str,
    video_id: str | None = None,
    top_k: int = 5,
    user_id: str | None = None,
    recording_date: str | None = None,
    time_range: dict[str, int] | None = None,
    source_event_id: int | None = None,
    event_start: float | None = None,
    event_end: float | None = None,
) -> dict:
    query = normalize_search_query(query)
    if video_id and source_event_id is not None and query in NEIGHBOR_QUESTIONS:
        return run_sequence_query(
            query, video_id, max(top_k, SEQUENCE_MIN_RESULTS), recording_date, time_range,
            anchor_event_id=source_event_id,
        )
    count_query = classify_with_rules(query).question_type == QuestionType.AGGREGATE
    if (video_id and not count_query and source_event_id is None and event_start is None
            and event_end is None and _is_mood_comparison(query)):
        return _run_mood_comparison(query, video_id, recording_date, time_range)
    interpretation = interpretive_question_kind(query)
    # Explicit whole-video interpretation is distinct from a scene preview.
    if interpretation == "mood" and (not video_id or _query_species(query) or not re.search(r"영상\s*(?:속|전체)", query)):
        interpretation = None
    if interpretation and not count_query:
        return _run_interpretive_query(
            query=query,
            kind=interpretation,
            video_id=video_id,
            recording_date=recording_date,
            time_range=time_range,
        )
    # 명시적인 시간 기준이 있는 질문은 일반 장면의 모호성 검사보다 먼저 처리한다.
    # 추천 질문은 원본 이벤트 연결을 유지하고 "그때" 같은 지시어는 재확인한다.
    if (not count_query and source_event_id is None and event_start is None and event_end is None
            and has_explicit_sequence_intent(query) and is_sequence_query(query)):
        return run_sequence_query(
            query=query, video_id=video_id, top_k=max(top_k, SEQUENCE_MIN_RESULTS),
            recording_date=recording_date, time_range=time_range,
        )
    if not count_query and source_event_id is None and event_start is None and event_end is None:
        theme = _recommendation_theme(query)
        if theme:
            return _recommend_scenes(query, theme, video_id, top_k, recording_date, time_range)
    # 기분·상태를 묻는 질문은 장면 이름이 아니라 모습으로 답해야 한다.
    if is_state_question(query) and not count_query:
        state_result = _run_state_query(query, video_id, top_k, recording_date, time_range)
        if state_result is not None:
            if video_id and state_result.get("behavior_events"):
                selected = choose_context_events(query, state_result["behavior_events"])
                state_result["answer"] = build_contextual_answer(query, selected)
            return state_result
    # Question meaning is assessed before retrieval. An unrelated event must
    # never become an answer just because it has the highest similarity score.
    from pipeline.search.query_clarification import needs_scene_clarification
    from pipeline.search.question_understanding import question_clarity

    inferential = is_inferential_question(query)
    if not count_query:
        if needs_scene_clarification(query) and not inferential:
            return _clarify_scene_query(query, video_id, recording_date, time_range)
        clarity = question_clarity(query.strip()) if not inferential else "clear"
        if clarity == "underspecified":
            return _clarify_scene_query(query, video_id, recording_date, time_range)
        if clarity == "unintelligible":
            clarification = {
                "question": "질문을 이해하지 못했어요. 찾고 싶은 행동이나 장면을 다시 적어 주세요.",
                "options": [],
            }
            result = _empty_aggregate_result(query, video_id, clarification["question"])
            result["clarification"] = clarification
            return result
    color_query = asks_about_color(query)
    result = _run_rag_query(
        query=query,
        video_id=video_id,
        top_k=max(top_k, 12) if color_query else top_k,
        user_id=user_id,
        recording_date=recording_date,
        time_range=time_range,
        source_event_id=source_event_id,
        event_start=event_start,
        event_end=event_end,
    )
    if not color_query:
        result = verify_uncertain_scene(query, video_id, result, top_k)
        return _contextualize_ambiguous_result(query, video_id, recording_date, time_range, result) if inferential else result
    result = include_explicit_color_events(query, result, video_id, recording_date, time_range)
    return verify_color_results(query, result, top_k)


def _contextualize_ambiguous_result(
    query: str,
    video_id: str | None,
    recording_date: str | None,
    time_range: dict[str, int] | None,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Offer observed actions when search has only weak evidence or no hit."""
    if result.get("clarification") or result.get("aggregate_result") is not None:
        return result
    scenes = result.get("results") or []
    if scenes and not all(scene.get("match_level") in {"related", "related_event"} for scene in scenes):
        answer = str(result.get("answer") or "")
        # A confident scene match does not answer a question about mood or
        # intent when the response only names the scene and its timestamp.
        if not re.search(r"장면을 찾았어요|근처에서 확인했어요|쯤부터 확인해 보세요", answer):
            return result
    observations = [
        {"action": scene.get("summary"), "summary": scene.get("summary"),
         "start_time": scene.get("timestamp"), "source_frames": [scene]}
        for scene in scenes if scene.get("summary")
    ]
    if not video_id:
        return result
    try:
        events = _filter_events_by_datetime(
            get_behavior_events(video_id=video_id, limit=300), recording_date, time_range,
        )
    except Exception as exc:
        print(f"모호한 질문의 참고 행동 조회 실패: {exc}", flush=True)
        events = []
    selected = choose_context_events(query, events)
    cards, answer_events = [], []
    for event in selected:
        card = event_as_search_result(event, float(event.get("confidence") or 0.5))
        if not card or not card.get("s3_key"):
            continue
        card["match_level"] = "interpretive_context"
        cards.append(card)
        answer_events.append({**event, "answer_time": card.get("timestamp")})
    if not cards:
        if observations:
            context_scenes = [{**scene, "match_level": "interpretive_context"} for scene in scenes]
            return {
                **result,
                "answer": build_contextual_answer(query, observations),
                "results": context_scenes,
                "evidence_items": context_scenes,
                "query_type": "interpretive",
                "match_level": "interpretive_context",
                "used_llm": False,
            }
        if selected:
            return {**result, "answer": build_contextual_answer(query, selected)}
        return {**result, "answer": "영상에서 살펴볼 행동이나 시간대를 골라 주시면 그 구간을 함께 찾아볼게요."}
    return {
        **result,
        "answer": build_contextual_answer(query, answer_events),
        "results": cards,
        "evidence_items": cards,
        "behavior_events": answer_events,
        "query_type": "interpretive",
        "match_level": "interpretive_context",
        "used_llm": False,
    }


def _run_interpretive_query(
    query: str,
    kind: str,
    video_id: str | None,
    recording_date: str | None,
    time_range: dict[str, int] | None,
) -> dict[str, Any]:
    """Use the video's actions as context without treating an inference as a match."""
    base = {
        "query": query,
        "video_id": video_id,
        "results": [],
        "evidence_items": [],
        "behavior_events": [],
        "used_llm": False,
        "query_type": "interpretive",
    }
    if not video_id:
        prompt = "어느 영상을 기준으로 볼까요? 영상을 선택하면 보이는 행동을 바탕으로 설명해드릴게요."
        return {**base, "answer": prompt, "clarification": {"question": prompt, "options": []}}

    try:
        events = _filter_events_by_datetime(
            get_behavior_events(video_id=video_id, limit=300), recording_date, time_range,
        )
    except Exception as exc:
        print(f"해석 질문의 행동 조회 실패: {exc}", flush=True)
        return {**base, "answer": "영상의 행동 정보를 확인하려면 잠시 후 다시 시도해 주세요."}

    selected = select_context_events(kind, events)
    results = []
    answer_events = []
    for rank, event in enumerate(selected):
        result = event_as_search_result(event, float(event.get("confidence") or 0.5))
        if not result or not result.get("s3_key"):
            continue
        # The event interval may cover a long chunk. Link to the actual source
        # frame and a short playable window around it.
        source = next((frame for frame in event.get("source_frames") or []
                       if isinstance(frame, dict) and frame.get("s3_key") == result["s3_key"]), None)
        moment = _safe_float((source or {}).get("timestamp"))
        if moment is not None:
            result.update({
                "timestamp": moment,
                "representative_timestamp": moment,
                "scene_start": max(moment - 2.0, 0.0),
                "scene_end": moment + 3.0,
                "playback_start": max(moment - 2.0, 0.0),
                "playback_end": moment + 3.0,
            })
        result["match_level"] = "interpretive_context"
        result["score"] = 1.0 - rank * 0.01
        results.append(result)
        answer_events.append({**event, "answer_time": result["timestamp"]})

    answer_events = answer_events or selected
    answer = build_contextual_answer(query, answer_events)
    return {
        **base,
        "answer": answer,
        "results": results,
        "evidence_items": results,
        "behavior_events": answer_events,
        "match_level": "interpretive_context",
    }


def _run_rag_query(
    query: str,
    video_id: str | None = None,
    top_k: int = 5,
    user_id: str | None = None,
    recording_date: str | None = None,
    time_range: dict[str, int] | None = None,
    source_event_id: int | None = None,
    event_start: float | None = None,
    event_end: float | None = None,
) -> dict:
    """
    사용자 질문을 받아 ChromaDB에서 관련 프레임을 검색하고,
    behavior_events와 검색 결과 metadata를 함께 사용해 답변한다.

    기존에는 검색된 프레임의 timestamp, object_labels, score만 근거로 답변했다.
    이제는 behavior_events를 우선 근거로 사용한다.

    즉:
    - 추천질문이 behavior_events에서 만들어졌다면
    - 답변도 behavior_events를 보고 할 수 있게 한다.
    """
    retrieved_frames = []

    source_event = _resolve_source_event(
        source_event_id=source_event_id,
        event_start=event_start,
        event_end=event_end,
        video_id=video_id,
    )

    if classify_with_rules(query).question_type == QuestionType.AGGREGATE:
        return _run_aggregate_query(
            query=query,
            video_id=video_id,
            top_k=top_k,
            recording_date=recording_date,
            time_range=time_range,
        )

    from pipeline.search.query_clarification import needs_scene_clarification

    if needs_scene_clarification(query) and not is_inferential_question(query):
        return _clarify_scene_query(query, video_id, recording_date, time_range)

    gate_scene_result = _run_gate_climb_scene_query(
        query=query,
        video_id=video_id or (source_event or {}).get("video_id"),
        top_k=top_k,
        recording_date=recording_date,
        time_range=time_range,
    )
    if gate_scene_result is not None:
        return gate_scene_result

    presence_scenes = find_presence_scenes(
        query=query,
        video_id=video_id,
        top_k=top_k,
        recording_date=recording_date,
        time_range=time_range,
    )
    if presence_scenes is not None:
        return presence_scenes

    action_event_result = find_action_event_scenes(
        query=query,
        video_id=video_id or (source_event or {}).get("video_id"),
        top_k=top_k,
        source_event=source_event,
        recording_date=recording_date,
        time_range=time_range,
    )
    if action_event_result is not None:
        return action_event_result

    action_scene_result = _run_action_scene_query(
        query=query,
        video_id=video_id or (source_event or {}).get("video_id"),
        source_event=source_event,
        recording_date=recording_date,
        time_range=time_range,
    )
    if action_scene_result is not None:
        return action_scene_result

    if source_event:
        return _run_event_grounded_query(
            query=query,
            source_event=source_event,
            top_k=top_k,
            user_id=user_id,
        )

    if is_sequence_query(query):
        # 순서 질문은 흐름이 끊기지 않게 요청한 개수와 상관없이 타임라인을 충분히 보여준다.
        return run_sequence_query(
            query=query,
            video_id=video_id,
            top_k=max(top_k, SEQUENCE_MIN_RESULTS),
            recording_date=recording_date,
            time_range=time_range,
        )

    grounded_scenes = find_grounded_action_scenes(
        query=query,
        video_id=video_id,
        top_k=top_k,
        recording_date=recording_date,
        time_range=time_range,
    )
    if grounded_scenes is not None:
        return grounded_scenes

    presence_candidates = find_qualified_presence_candidates(
        query=query,
        video_id=video_id,
        top_k=top_k,
        recording_date=recording_date,
        time_range=time_range,
    )
    if presence_candidates is not None:
        return presence_candidates

    search_succeeded = True
    candidate_count = 0
    related_candidates: list[dict[str, Any]] = []

    try:
        from pipeline.storage.vector_store import search_with_query_expansion

        candidates = search_with_query_expansion(
            query=query,
            # Retrieve enough scene hits to offer different videos after the
            # API groups all hits from each video into one result card.
            top_k=top_k if video_id else min(30, max(12, top_k * 4)),
            video_id=video_id,
            recording_date=recording_date,
            time_range=time_range,
        )
        candidate_count = len(candidates)
        # CLIP은 무엇을 물어도 가장 가까운 프레임을 돌려준다. 점수가 낮으면 맞는 장면이 없다는 뜻이다.
        retrieved_frames = [
            frame for frame in candidates
            if float(frame.get("score") or 0.0) >= _min_search_score()
        ]
        retrieved_frames = _apply_frame_count_penalty(retrieved_frames, video_id)
        related_floor = _related_min_score()
        if related_floor > 0:
            related_candidates = sorted(
                (
                    {**frame, "match_level": "related"}
                    for frame in candidates
                    if related_floor <= float(frame.get("score") or 0.0) < _min_search_score()
                ),
                key=lambda frame: float(frame.get("score") or 0.0),
                reverse=True,
            )[:MAX_RELATED_FRAMES]
    except Exception as exc:
        # ChromaDB가 깨졌거나 인덱스 파일이 불안정할 때도
        # behavior_events 기반 답변은 가능하도록 앱 전체를 죽이지 않는다.
        print(f"ChromaDB 검색 실패: {exc}", flush=True)
        search_succeeded = False
        retrieved_frames = []

    # Detailed event descriptions carry action and time information that CLIP
    # image similarity cannot distinguish (for example, entering vs leaving a
    # pool). Only a clear text match may move ahead of the visual candidates.
    promoted_event = None
    try:
        all_events = get_behavior_events(video_id=video_id, limit=300)
        all_events = _filter_events_by_datetime(all_events, recording_date, time_range)
        match = best_specific_event(query, all_events)
        if match:
            promoted_event, text_score = match
            event_result = event_as_search_result(
                promoted_event,
                max(text_score, max((float(frame.get("score") or 0) for frame in retrieved_frames), default=0) + 0.01),
            )
            if event_result:
                retrieved_frames = [event_result, *retrieved_frames]
            else:
                promoted_event = None
    except Exception as exc:
        print(f"이벤트 텍스트 검색 실패: {exc}", flush=True)

    # 질문이 고양이/강아지 중 하나만 말하는데 반대 동물만 감지된 장면은 근거로 쓰지 않는다.
    # 시각적으로 비슷한 다른 영상이 그럴듯한 답변의 근거로 올라오는 것을 막는다.
    retrieved_frames = _drop_species_mismatch(query, retrieved_frames)
    if promoted_event and not any(
        frame.get("source_event_id") == promoted_event.get("id") for frame in retrieved_frames
    ):
        promoted_event = None

    behavior_events = _get_relevant_behavior_events(
        query=query,
        video_id=video_id,
        retrieved_frames=retrieved_frames,
        recording_date=recording_date,
        time_range=time_range,
        limit=5,
    )
    if promoted_event:
        behavior_events = _deduplicate_behavior_events([promoted_event, *behavior_events])[:5]

    if not retrieved_frames:
        # 관련 프레임이 없으면 질문과 단어가 맞는 이벤트만 근거로 쓴다. 검색 서버가 실패한 경우도 같다.
        # 그렇지 않으면 "주요 행동 이벤트"가 무관한 질문에도 결과로 채워진다.
        behavior_events = [
            event for event in behavior_events
            if _behavior_query_score(query, event) >= _MIN_EVENT_KEYWORD_SCORE
        ]

    if not retrieved_frames and behavior_events:
        retrieved_frames = _frames_from_behavior_events(
            behavior_events=behavior_events,
            video_id=video_id,
            limit=top_k,
        )

    if not search_succeeded and behavior_events and retrieved_frames:
        # 유사도 검색을 못 했으므로 LLM이 장면을 확정하듯 말하지 않게 하고, 단어가 맞는 분석 결과만 후보로 보여 준다.
        return {
            "query": query,
            "video_id": video_id,
            "answer": (
                "검색 서버에 연결하지 못해 장면을 직접 찾지는 못했어요. "
                "대신 질문과 단어가 맞는 분석 결과를 후보로 보여드려요. "
                + _build_fallback_answer(query=query, retrieved_frames=retrieved_frames, behavior_events=behavior_events)
            ),
            "results": retrieved_frames,
            "evidence_items": retrieved_frames,
            "behavior_events": behavior_events,
            "used_llm": False,
            "match_level": "related_events",
        }

    related_candidates = _drop_species_mismatch(query, related_candidates)
    if not retrieved_frames and not behavior_events and search_succeeded and related_candidates:
        return {
            "query": query,
            "video_id": video_id,
            "answer": (
                f"'{query}'과 정확히 맞는 장면은 찾지 못했어요. "
                f"대신 가장 비슷한 장면 {len(related_candidates)}개를 보여드려요. 정확히 일치하지 않을 수 있어요."
            ),
            "results": related_candidates,
            "evidence_items": related_candidates,
            "behavior_events": [],
            "used_llm": False,
            "match_level": "related",
        }

    if not retrieved_frames and not behavior_events:
        if not search_succeeded:
            answer = "검색 서버에 연결하지 못해 장면을 확인할 수 없어요. 잠시 후 다시 검색해주세요."
        elif _has_datetime_filter(recording_date, time_range):
            answer = (
                f"선택한 날짜와 시간대에서는 '{query}'과 맞는 장면을 찾지 못했어요. "
                "다른 날짜나 시간대를 선택해서 다시 검색해보세요."
            )
        elif candidate_count:
            answer = (
                f"'{query}'과 맞는 장면을 찾지 못했어요. "
                "다른 표현으로 물어보시거나 추천 질문을 눌러 보세요."
            )
        else:
            answer = (
                f"질문 '{query}'과 정확히 맞는 장면은 아직 찾지 못했습니다. "
                "다만 이 영상의 인덱스가 충분하지 않거나 분석 결과가 아직 생성 중일 수 있어요."
            )

        return {
            "query": query,
            "video_id": video_id,
            "answer": answer,
            "results": [],
            "evidence_items": [],
            "behavior_events": [],
            "used_llm": False,
            # A missed detector or event extractor is not proof that the
            # action is absent. Let the short original-video check decide.
            "match_level": (
                "unverified_action" if video_id and search_succeeded and candidate_count
                and not _has_datetime_filter(recording_date, time_range) else None
            ),
        }

    retrieved_context = _build_retrieved_context(retrieved_frames)
    behavior_context = _build_behavior_event_context(behavior_events)
    prompt_hint = build_prompt_hint(user_id=user_id, video_id=video_id)

    answer = _generate_answer_with_langchain(
        query=query,
        retrieved_context=retrieved_context,
        behavior_context=behavior_context,
        prompt_hint=prompt_hint,
    )

    used_llm = answer != DEFAULT_FALLBACK_MESSAGE

    if not used_llm:
        answer = _build_fallback_answer(
            query=query,
            retrieved_frames=retrieved_frames,
            behavior_events=behavior_events,
        )

    return {
        "query": query,
        "video_id": video_id,
        "answer": answer,
        "results": retrieved_frames,
        "evidence_items": retrieved_frames,
        "behavior_events": behavior_events,
        "used_llm": used_llm,
    }


_CAT_WORDS = re.compile(r"고양이|냥이|캣")
_DOG_WORDS = re.compile(r"강아지|멍멍이|(?<![가-힣])개(?:들)?(?:가|는|를|도|의|와|랑|이)?(?![가-힣])")
_COUNT_WORDS = re.compile(r"(?:몇|\d+)\s*개")


def _query_species(query: str) -> str | None:
    """질문이 고양이 또는 강아지 한쪽만 말하면 'cat'/'dog', 아니면 None."""
    text = _COUNT_WORDS.sub(" ", query)
    has_cat = bool(_CAT_WORDS.search(text))
    has_dog = bool(_DOG_WORDS.search(text))
    if has_cat == has_dog:
        return None
    return "cat" if has_cat else "dog"


def _drop_species_mismatch(query: str, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """질문한 동물이 없고 반대 동물만 감지된 프레임을 제외한다. 감지 결과가 없으면 그대로 둔다."""
    if os.getenv("SEARCH_SPECIES_FILTER", "1").strip() == "0":
        return frames
    wanted = _query_species(query)
    if wanted is None:
        return frames
    if wanted == "cat":
        labelled = [
            frame for frame in frames
            if "cat" in {part.strip().lower() for part in _normalize_labels(frame.get("object_labels")).split(",")}
        ]
        confirmed = confirmed_cat_frame_ids(frame.get("frame_id") for frame in labelled)
        return [frame for frame in labelled if frame.get("frame_id") in confirmed] if confirmed is not None else []
    other = "dog" if wanted == "cat" else "cat"

    kept = []
    for frame in frames:
        labels = {part.strip().lower() for part in _normalize_labels(frame.get("object_labels")).split(",")}
        if other in labels and wanted not in labels:
            continue
        kept.append(frame)
    return kept


def _run_gate_climb_scene_query(
    query: str,
    video_id: str | None,
    top_k: int,
    recording_date: str | None,
    time_range: dict[str, int] | None,
) -> dict[str, Any] | None:
    """Use extracted behavior records for a gate-climbing scene question.

    CLIP object labels can call a small dog a cat. They must not override a
    matching behavior record or support a claim that the scene is absent.
    """
    if (
        not video_id
        or _has_datetime_filter(recording_date, time_range)
        or not re.search(ACTION_PATTERNS["gate_climb"][0], query, re.I)
    ):
        return None

    try:
        timeline = get_behavior_events_for_aggregation(video_id=video_id)
    except Exception as exc:
        print(f"울타리 행동 이벤트 조회 실패: {exc}", flush=True)
        return {
            "query": query,
            "video_id": video_id,
            "answer": "행동 기록을 조회하지 못해 울타리 장면을 확인할 수 없어요. 잠시 후 다시 시도해 주세요.",
            "results": [],
            "evidence_items": [],
            "behavior_events": [],
            "used_llm": False,
        }

    matched = [event for event in timeline if event_matches_action(event, "gate_climb")]
    episodes = count_episodes(matched)
    if not episodes:
        return {
            "query": query,
            "video_id": video_id,
            "answer": "울타리 올라타기를 확인할 행동 기록이 아직 없어요. 원본 영상을 확인해 주세요.",
            "results": [],
            "evidence_items": [],
            "behavior_events": [],
            "used_llm": False,
        }

    evidence = []
    for episode in episodes[:max(1, top_k)]:
        event = episode["events"][0]
        frames = _frames_from_behavior_events([event], video_id=video_id, limit=1)
        if frames:
            frame = _attach_event_window_to_frames(frames, event)[0]
            # YOLO labels are independent frame guesses, not proof of the action.
            frame["object_labels"] = ""
            evidence.append(frame)

    times = ", ".join(
        f"{episode['start_time']:.1f}~{episode['end_time']:.1f}초"
        for episode in episodes[:max(1, top_k)]
    )
    answer = (
        f"울타리를 올라가거나 넘는 것으로 분석된 장면이 {times}에 있어요. "
        "실제 동작은 영상을 재생해 확인해 주세요."
    )
    return {
        "query": query,
        "video_id": video_id,
        "answer": answer,
        "results": evidence,
        "evidence_items": evidence,
        "behavior_events": matched,
        "used_llm": False,
    }


def _run_action_scene_query(
    query: str,
    video_id: str | None,
    source_event: dict[str, Any] | None,
    recording_date: str | None,
    time_range: dict[str, int] | None,
) -> dict[str, Any] | None:
    """Show every stored episode of the requested action, not only the
    recommendation's first source event.
    """
    if (not video_id or _has_datetime_filter(recording_date, time_range)
            or not re.search(r"장면|구간|보여|찾아|있어", query)):
        return None
    actions = [action for action, (pattern, _) in ACTION_PATTERNS.items()
               if re.search(pattern, query, re.I)]
    if len(actions) != 1:
        return None
    action = actions[0]
    if source_event and not event_matches_action(source_event, action):
        return None

    try:
        timeline = get_behavior_events_for_aggregation(video_id=video_id)
    except Exception as exc:
        print(f"행동 장면 조회 실패: {exc}", flush=True)
        return None

    episodes = count_episodes([event for event in timeline if event_matches_action(event, action)])
    evidence = []
    matched_events = []
    for episode in episodes[:10]:
        event = episode["events"][0]
        frames = _frames_from_behavior_events([event], video_id=video_id, limit=1)
        if not frames or not frames[0].get("s3_key"):
            continue
        frame = _attach_event_window_to_frames(frames, event)[0]
        frame["summary"] = event.get("summary")
        evidence.append(frame)
        matched_events.append(event)

    if not evidence:
        return None
    moments = ", ".join(format_frame_time(item, float(item["timestamp"]))
                        for item in evidence[:3])
    if len(evidence) > 3:
        moments += " 등"
    label = ACTION_PATTERNS[action][1]
    answer = f"{label} 장면은 {moments} 근처에서 확인할 수 있어요."
    return {
        "query": query,
        "video_id": video_id,
        "answer": answer,
        "results": evidence,
        "evidence_items": evidence,
        "behavior_events": matched_events,
        "used_llm": False,
    }


STATE_QUESTION_PATTERN = re.compile(
    r"기분|감정|컨디션|상태가|어때\s*보|어떤\s*것\s*같|행복|슬퍼|슬프|우울|화났|화나|신났|신나|"
    r"외로|심심|스트레스|불안|편안|무서워|겁먹|졸려|피곤"
)

# (이름, 장면 패턴, 답변에 쓸 문장) — 영상에 보이는 모습으로만 말한다.
_STATE_BUCKETS = (
    ("calm", re.compile(r"잠|자고|자는|누워|누운|엎드|쉬고|쉬는|웅크|낮잠|그루밍|핥|졸"),
     "편안하게 쉬는 모습", "편안해 보여요"),
    ("lively", re.compile(r"뛰|달리|놀|장난|점프|꼬리.{0,4}흔|신나|활발|활동적|활기|돌아다"),
     "활발하게 움직이는 모습", "활기차 보여요"),
    ("alert", re.compile(r"짖|경계|두리번|서성|떨|도망|숨"),
     "주변을 살피거나 서성이는 모습", "조금 긴장한 것처럼 보여요"),
    ("eating", re.compile(r"먹|마시|마셔|식사|사료|(?<![가-힣])물을"),
     "먹거나 마시는 모습", None),
)


def is_state_question(query: str) -> bool:
    return bool(STATE_QUESTION_PATTERN.search(query or ""))


def _event_state_bucket(event: dict[str, Any]) -> str | None:
    text = f"{event.get('summary') or ''} {event.get('action') or ''}"
    return next((name for name, pattern, _, _ in _STATE_BUCKETS if pattern.search(text)), None)


def _state_species_matches(event: dict[str, Any], wanted: str) -> bool:
    """A detector tag alone can misidentify the animal in a mixed video."""
    subject = str(event.get("subject") or "")
    if re.search(r"인형|장난감|toy", subject, re.I):
        return False
    text = subject if subject not in ("", "반려동물", "pet") else str(event.get("action") or event.get("summary") or "")
    text = re.sub(r"\b(dogs?|puppy|puppies)\b", "강아지", text, flags=re.I)
    text = re.sub(r"\b(cats?|kittens?)\b", "고양이", text, flags=re.I)
    other = _CAT_WORDS if wanted == "dog" else _DOG_WORDS
    return _query_species(text) == wanted and not other.search(
        f"{event.get('action') or ''} {event.get('summary') or ''}"
    )


# Match broad highlight requests only. Keep concrete actions, counts and
# questions like "편안해 보여?" on their respective search paths.
_THEMES = {
    "귀여운": (r"귀여운|귀여웠던|귀엽게", ("애교", "뒹굴기", "장난감 놀이", "놀이", "낮잠")),
    "웃긴": (r"웃긴|웃기는|재밌는|재미있는", ("특이한 몸짓", "뒹굴기", "장난")),
    "활발한": (r"활발한|활기찬|신나는", ("점프", "달리기", "놀이")),
    "편안한": (r"편안한|평온한|느긋한", ("낮잠", "휴식", "기지개")),
}
_HIGHLIGHT_ACTIONS = {
    "애교": r"애교|부비|비비|꾹꾹",
    "뒹굴기": r"뒹굴|몸을 (?:굴리|비틀)",
    "장난감 놀이": r"장난감.{0,20}(?:물고|밀어|건드|치고|쳐서|놀|당겨)",
    "놀이": r"놀고|노는|놀아|장난을 치",
    "낮잠": r"잠을 자|잠들|낮잠|자고 있",
    "특이한 몸짓": r"갸웃|두 앞발을 들어|빙글|폴짝",
    "장난": r"장난을 치|장난감.{0,20}(?:떨어뜨|잡아당)",
    "점프": r"점프|뛰어(?:오|내|들)",
    "달리기": r"달리|달려|뛰어(?:다|가|감)|질주",
    "휴식": r"쉬고|쉬는|휴식|누워 있|엎드려 있",
    "기지개": r"기지개",
}


def _recommendation_theme(query):
    text = re.sub(r"\s+", "", query)
    for theme, (words, _) in _THEMES.items():
        if re.fullmatch(
            rf"(?:오늘|어제)?(?:우리|가장|제일|좀|강아지|고양이|반려동물|멍멍이|냥이|의|가|이)*"
            rf"(?:{words})(?:강아지|고양이|반려동물)?(?:장면|모습|순간|영상|클립|하이라이트)"
            r"(?:들)?(?:을|를)?(?:좀)?(?:보여|찾아|골라|추천해?|모아)?(?:줘|주세요|줄래|줄래요)?[.!?]*",
            text,
        ):
            return theme
    return None


def _recommend_scenes(query, theme, video_id, top_k, recording_date, time_range):
    def response(answer, frames=None, events=None):
        return {"query": query, "video_id": video_id, "query_type": "recommendation",
                "answer": answer, "results": frames or [], "evidence_items": frames or [],
                "behavior_events": events or [], "used_llm": False}

    if "오늘" in query or "어제" in query:
        day = datetime.now(ZoneInfo("Asia/Seoul")).date() - timedelta(days=int("어제" in query))
        if recording_date and recording_date != day.isoformat():
            return response("질문과 선택한 날짜가 달라요. 날짜 필터를 확인해 주세요.")
        recording_date = day.isoformat()
    try:
        rows = get_behavior_events_for_aggregation(video_id=video_id)
    except Exception as exc:
        print(f"추천 장면 조회 실패: {exc}", flush=True)
        return response("행동 기록을 불러오지 못했어요. 잠시 후 다시 시도해 주세요.")

    wanted = _query_species(query)
    candidates = []
    for event in _deduplicate_behavior_events(_filter_events_by_datetime(rows, recording_date, time_range)):
        vid = event.get("video_id")
        if not vid or (video_id and vid != video_id):
            continue
        if wanted and not _state_species_matches(event, wanted):
            continue
        action = event.get("action") or event.get("summary") or ""
        if re.search(r"않|아님|못했|불분명|다치|위험|공격|두려|불안", action):
            continue
        reason = next((key for key in _THEMES[theme][1] if re.search(_HIGHLIGHT_ACTIONS[key], action)), None)
        if not reason:
            continue
        for source in event.get("source_frames") or []:
            if not isinstance(source, dict) or not source.get("s3_key"):
                continue
            if not _matches_datetime_filter(trusted_capture_time(source), recording_date, time_range):
                continue
            pets = {"dog", "cat"}.intersection(_normalize_labels(source.get("object_labels")).lower().replace(" ", "").split(","))
            if wanted and pets - {wanted}:
                continue
            if not pets and not re.search(r"반려동물|강아지|고양이|dog|cat|puppy|kitten", str(event.get("subject") or "") + action):
                continue
            candidates.append((bool(pets), float(event.get("interestingness") or 0), reason, event, source, action))

    # Prefer detected pets, then vary the action and recording. Do not fill
    # the quota with other frames of the same action in the same video.
    frames, events, reasons, videos, keys = [], [], set(), set(), set()
    while candidates and len(frames) < top_k:
        _, _, reason, event, source, action = max(candidates, key=lambda c: (
            c[0], c[2] not in reasons, c[3]["video_id"] not in videos, c[1]))
        vid = event["video_id"]
        reasons.add(reason)
        videos.add(vid)
        keys.add(source["s3_key"])
        candidates = [c for c in candidates if c[4]["s3_key"] not in keys
                      and (c[2], c[3]["video_id"]) != (reason, vid)]
        selected = {**event, "source_frames": [source]}
        raw = _frames_from_behavior_events([selected], video_id, limit=1)
        frame = _attach_event_window_to_frames(raw, event)[0]
        frame.update(match_level="recommended_scene", summary=f"{reason} · {_soften_summary(action)}")
        frames.append(frame)
        events.append(event)
    if not frames:
        return response(f"이 범위에서는 {theme} 장면으로 추천할 만한 행동을 찾지 못했어요.")
    return response(f"{theme} 모습으로 느껴질 만한 장면 {len(frames)}개를 골라봤어요.", frames, events)


def _scene_mood(text: str) -> tuple[str, str] | None:
    """Use the same visible behavior for the preview and selected answer."""
    if re.search(r"않|못했|아님|불분명", text):
        return None
    for pattern, impression, reason in (
        (r"도망|경계|몸을 떨|무서워", "조금 긴장한 듯해요", "경계하는 듯한 몸짓이 보여요"),
        (r"뒤척.{0,12}놀|뒹굴.{0,12}놀|장난|놀고|꼬리.{0,4}흔", "신나 보여요", "몸을 움직이며 노는 모습이 보여요"),
        (r"잠을 자|낮잠|잠들|누워.{0,8}쉬|쉬고|쉬는", "편안해 보여요", "가만히 쉬는 모습이 보여요"),
        (r"탐색|둘러보|주변을 바라|살펴보", "호기심이 있어 보여요", "주변을 살펴보고 있어요"),
        (r"뛰어다|달리|달려|활발|점프|뛰어(?:오|내|들)|올라(?:타|갔|감)|넘어", "활기차 보여요", "활발하게 움직이고 있어요"),
        (r"걸|지나|이동|다가|돌아다|앉|서 있|바라", "차분해 보여요", "평소처럼 움직이는 모습이 보여요"),
    ):
        if re.search(pattern, text):
            return impression, reason
    # 위 단서에 없어도 장면 설명이 분명하면 아예 물러서지 않는다.
    # 감정을 단정하지 않고, 불안하거나 들뜬 모습은 없다는 정도만 말한다.
    if text.strip():
        return "특별히 불안해 보이지는 않아요", "눈에 띄는 긴장이나 흥분 없이 평소처럼 지내는 모습이에요"
    return None


def _run_state_query(
    query: str,
    video_id: str | None,
    top_k: int,
    recording_date: str | None,
    time_range: dict[str, int] | None,
) -> dict[str, Any] | None:
    """기분·상태 질문. 감정을 단정하지 않고, 영상에서 많이 보이는 모습을 근거로 답한다."""
    relative_day = "오늘" if "오늘" in query else "어제" if "어제" in query else None
    if relative_day:
        day = datetime.now(ZoneInfo("Asia/Seoul")).date() - timedelta(days=int(relative_day == "어제"))
        if recording_date and recording_date != day.isoformat():
            return {"query": query, "video_id": video_id, "query_type": "state",
                    "answer": f"선택한 날짜와 {relative_day} 날짜가 달라요. 날짜 필터를 확인해 주세요.",
                    "results": [], "evidence_items": [], "behavior_events": [], "used_llm": False}
        recording_date = day.isoformat()
    wanted = _query_species(query)
    try:
        events = get_behavior_events_for_aggregation(video_id=video_id)
        events = _filter_events_by_datetime(events, recording_date, time_range)
        if wanted:
            events = [e for e in events if _state_species_matches(e, wanted)]
        events = _deduplicate_behavior_events(events)
    except Exception as exc:
        print(f"상태 질문 이벤트 조회 실패: {exc}", flush=True)
        return {"query": query, "video_id": video_id, "query_type": "state",
                "answer": "행동 기록을 불러오지 못했어요. 잠시 후 다시 시도해 주세요.",
                "results": [], "evidence_items": [], "behavior_events": [], "used_llm": False}

    if not events and not wanted:
        if video_id and not relative_day:
            from pipeline.search.state_frame_answer import answer_state_from_frames
            visual = answer_state_from_frames(query, video_id, top_k, recording_date, time_range)
            if visual:
                return visual
        return {
            "query": query, "video_id": video_id, "query_type": "state",
            "answer": (f"{relative_day} 촬영된 것으로 확인되는 장면이 없어 기분을 가늠하기 어려워요."
                       if relative_day else "이 범위에는 분석된 행동 기록이 아직 없어서 기분을 말씀드리기 어려워요."),
            "results": [], "evidence_items": [], "behavior_events": [], "used_llm": False,
        }

    # Sample different videos in a global search and different behaviors in
    # a selected video. Rank only playable records, before choosing any mood.
    ranked = sorted(events, key=lambda e: float(e.get("interestingness") or 0), reverse=True)
    primary, extra, seen = [], [], set()
    for event in ranked:
        if video_id and event.get("video_id") != video_id:
            continue
        description = event.get("action") or event.get("summary")
        if not description or not event.get("video_id"):
            continue
        source = next((f for f in event.get("source_frames") or []
                       if isinstance(f, dict) and f.get("s3_key")
                       and (not wanted or ({"dog", "cat"} - {wanted}).isdisjoint(
                           _normalize_labels(f.get("object_labels")).lower().replace(" ", "").split(",")))
                       and _matches_datetime_filter(trusted_capture_time(f), recording_date, time_range)), None)
        if not source:
            continue
        key = _event_state_bucket(event) if video_id else event["video_id"]
        (extra if key in seen else primary).append((event, source, description))
        seen.add(key)

    evidence, matched = [], []
    choices = primary + extra if video_id else primary
    for event, source, description in choices[:max(1, top_k)]:
        frames = _frames_from_behavior_events([{**event, "source_frames": [source]}], video_id, limit=1)
        frame = _attach_event_window_to_frames(frames, event)[0]
        frame["summary"] = _soften_summary(str(description))
        frame["match_level"] = "state_scene"
        evidence.append(frame)
        matched.append(event)

    if not evidence:
        animal = "강아지" if wanted == "dog" else "고양이"
        answer = (f"이 범위에서 {animal}로 확인되는 장면이 없어 기분을 가늠하기 어려워요."
                  if wanted else "상태를 살펴볼 수 있는 영상이 아직 없어요.")
    else:
        # Each video button opens the first ranked scene of that video.
        # Never borrow a mood from another moment in the same recording.
        cues = [_scene_mood(frame["summary"]) for frame in evidence]
        for frame, cue in zip(evidence, cues):
            frame["summary"] = (cue[0] if cue else "기분을 가늠하기 어려워요") + " · " + frame["summary"]
        if not video_id:
            answer = "영상 이름을 누르면 해당 장면의 기분과 행동을 볼 수 있어요."
        elif cues[0]:
            impression, reason = cues[0]
            answer = f"이 장면에서는 {impression}. {reason}."
        else:
            answer = "이 장면만으로는 기분을 가늠하기 어려워요. 표정이나 몸짓이 더 잘 보이는 장면이 필요해요."

    return {
        "query": query, "video_id": video_id, "answer": answer,
        "results": evidence, "evidence_items": evidence,
        "behavior_events": matched, "used_llm": False, "query_type": "state",
    }


def _run_aggregate_query(
    query: str,
    video_id: str | None,
    top_k: int,
    recording_date: str | None,
    time_range: dict[str, int] | None,
    timeline: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    parsed = parse_count_action(query)
    if parsed is None:
        from pipeline.search.query_clarification import build_count_clarification

        events = []
        if video_id:
            try:
                events = get_behavior_events_for_aggregation(video_id=video_id)
                events = _filter_events_by_datetime(events, recording_date, time_range)
            except Exception as exc:
                print(f"재질의 행동 후보 조회 실패: {exc}", flush=True)
        clarification = build_count_clarification(query, events)
        result = _empty_aggregate_result(query, video_id, clarification["question"])
        result["clarification"] = clarification
        return result

    action, action_label = parsed
    if not recording_date:
        today = datetime.now(ZoneInfo("Asia/Seoul")).date()
        if "어제" in query:
            recording_date = (today - timedelta(days=1)).isoformat()
        elif "오늘" in query:
            recording_date = today.isoformat()

    try:
        if timeline is None:
            timeline = get_behavior_events_for_aggregation(video_id=video_id)
    except Exception as exc:
        print(f"aggregate 행동 이벤트 조회 실패: {exc}", flush=True)
        return _empty_aggregate_result(query, video_id, "행동 기록을 조회하지 못해 횟수를 계산할 수 없어요.")

    if (video_id and action in _reviewed_qualitative_ranges().get(video_id, {})):
        return _run_reviewed_qualitative_count(query, video_id, action, timeline, top_k,
                                               recording_date, time_range)

    matched = [event for event in timeline if event_matches_action(event, action)]
    if _has_datetime_filter(recording_date, time_range):
        # A missing capture time means the event may belong inside the requested period.
        # An incomplete timeline must not produce an exact count.
        if any(not any(
            trusted_capture_time(frame)
            for frame in (event.get("source_frames") or [])
            if isinstance(frame, dict)
        ) for event in matched):
            return _empty_aggregate_result(
                query, video_id,
                "일부 행동의 촬영 시각을 확인할 수 없어 해당 기간의 횟수를 정확히 계산할 수 없어요.",
            )
        matched = _filter_events_by_datetime(matched, recording_date, time_range)

    episodes = count_episodes(matched)
    if not episodes:
        return _empty_aggregate_result(
            query, video_id,
            f"{action_label} 행동 구간이 기록에서 분리되지 않아 횟수를 계산할 수 없어요. 원본 영상을 확인해 주세요.",
        )

    evidence = []
    result_frames = []
    for episode in episodes:
        evidence.append({
            "video_id": episode["video_id"],
            "start_time": episode["start_time"],
            "end_time": episode["end_time"],
            "event_ids": episode["event_ids"],
        })
        if len(result_frames) < top_k:
            frames = _frames_from_behavior_events(episode["events"], episode["video_id"], limit=1)
            if frames:
                frame = frames[0]
                start, end = episode["start_time"], episode["end_time"]
                frame["playback_start"] = max(0.0, start - 0.5)
                frame["playback_end"] = max(start + 1.0, end + 0.5)
                frame["event_start"] = episode["start_time"]
                frame["event_end"] = episode["end_time"]
                frame["source_event_id"] = episode["event_ids"][0]
                result_frames.append(frame)

    if action == "camera_approach" and any(
        0 <= following["start_time"] - previous["end_time"] < 10
        for previous, following in zip(episodes, episodes[1:])
    ):
        first, last = episodes[0]["start_time"], episodes[-1]["end_time"]
        return {
            "query": query,
            "video_id": video_id,
            "answer": (
                f"카메라에 가까이 나타난 장면이 약 {first:.0f}~{last:.0f}초 사이에 기록됐어요. "
                f"분석 기록은 {len(episodes)}개 구간으로 나뉘지만 이어진 움직임일 수 있어 "
                "정확한 접근 횟수는 단정하기 어려워요. 아래 영상을 확인해 주세요."
            ),
            "results": result_frames,
            "evidence_items": result_frames,
            "behavior_events": matched,
            "used_llm": False,
            "aggregate_result": None,
        }

    action_phrase = {
        "drink": "물을 마시는",
        "eat": "음식을 먹는",
        "gate_climb": "울타리에 올라타는",
        "water_enter": "물속에 들어가는",
        "front_paw_raise": "앞발을 들어 올리는",
        "camera_approach": "카메라 쪽으로 다가오는",
    }.get(action, f"{action_label} 관련")
    answer = (
        f"{action_phrase} 장면이 {len(evidence)}개 구간에서 확인됐어요. "
        "실제 행동 횟수는 아래 영상을 보고 확인해 주세요."
    )
    return {
        "query": query,
        "video_id": video_id,
        "answer": answer,
        "results": result_frames,
        "evidence_items": result_frames,
        "behavior_events": matched,
        "used_llm": False,
        "aggregate_result": {
            "action": action,
            "metric": "episode_count",
            "count": len(evidence),
            "count_basis": "detected_behavior_intervals",
            "recording_date": recording_date,
            "time_range": time_range,
            "intervals": evidence,
        },
    }


def _empty_aggregate_result(query: str, video_id: str | None, answer: str) -> dict[str, Any]:
    return {
        "query": query,
        "video_id": video_id,
        "answer": answer,
        "results": [],
        "evidence_items": [],
        "behavior_events": [],
        "used_llm": False,
        "aggregate_result": None,
    }


def _reviewed_qualitative_ranges() -> dict[str, Any]:
    path = Path(__file__).with_name("qualitative_count_ranges.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _run_reviewed_qualitative_count(
    query: str, video_id: str | None, action: str,
    timeline: list[dict[str, Any]], top_k: int,
    recording_date: str | None, time_range: dict[str, int] | None,
) -> dict[str, Any]:
    """Describe a reviewed ambiguous span without presenting an unverified total."""
    if not video_id or _has_datetime_filter(recording_date, time_range):
        return _empty_aggregate_result(
            query, video_id, "이 기간의 행동 횟수는 확인할 근거가 부족해요.")
    span = _reviewed_qualitative_ranges().get(video_id, {}).get(action)
    if not span:
        return _empty_aggregate_result(
            query, video_id, "이 행동의 정확한 횟수는 확인할 근거가 부족해요.")
    related = sorted((event for event in timeline
                      if not is_scene_event(event)
                      and (bool(re.search(r"소파|쇼파|sofa", " ".join(str(event.get(key) or "")
                                                                 for key in ("action", "summary", "target_object")), re.I))
                           if action == "sofa_up" else event_matches_action(event, action))
                      and float(event.get("start_time") or 0) <= float(span["end_time"])
                      and float(event.get("end_time") or 0) >= float(span["start_time"])),
                     key=lambda event: float(event.get("start_time") or 0))
    if not related:
        return _empty_aggregate_result(
            query, video_id, "이 행동의 저장된 근거가 없어 시간대를 확인할 수 없어요.")
    start, end = float(span["start_time"]), float(span["end_time"])
    # Separate observable intervals without turning incomplete transitions
    # into an exact count. Leave the reviewed span intact for ambiguous clips.
    if action in {"head_lift", "water_enter"}:
        episodes = count_episodes(related)
        cards = []
        for episode in episodes:
            frame = _frames_from_behavior_events(episode["events"], video_id, limit=1)
            if not frame or not frame[0].get("s3_key"):
                continue
            left = max(start, episode["start_time"])
            right = min(end, episode["end_time"])
            cards.append({**frame[0], "event_start": left, "event_end": right,
                          "source_event_id": episode["event_ids"][0],
                          "playback_start": max(0, left - 0.5), "playback_end": max(left + 1, right + 0.5)})
        if len(cards) > 1:
            shown = cards[:max(1, top_k)]
            return {
                "query": query, "video_id": video_id, "query_type": "intervals",
                "answer": f"기록에서 {len(cards)}개 후보 구간을 찾았어요. " + span["uncertainty"],
                "results": shown, "evidence_items": shown,
                "behavior_events": related, "used_llm": False, "aggregate_result": None,
            }
    results = _frames_from_behavior_events(related, video_id=video_id, limit=max(1, top_k))
    results = results[:1]
    if results:
        results[0]["event_start"] = start
        results[0]["event_end"] = end
        results[0]["playback_start"] = start
        results[0]["playback_end"] = end
        results[0]["source_event_id"] = related[0].get("id")
    return {
        "query": query, "video_id": video_id,
        "answer": span["summary"] + " " + span["uncertainty"],
        "results": results, "evidence_items": results,
        "behavior_events": related, "used_llm": False, "aggregate_result": None,
    }


def _resolve_source_event(
    source_event_id: int | None,
    event_start: float | None,
    event_end: float | None,
    video_id: str | None,
) -> dict[str, Any] | None:
    if source_event_id is not None:
        try:
            event = get_behavior_event_by_id(source_event_id)
            if event and (not video_id or event.get("video_id") == video_id):
                return event
        except Exception as exc:
            print(f"source_event_id 조회 실패: {exc}", flush=True)
        return None

    if event_start is None or event_end is None:
        return None

    return {
        "id": source_event_id,
        "video_id": video_id,
        "start_time": event_start,
        "end_time": event_end,
        "summary": "추천 질문과 연결된 행동 구간",
        "source_frames": [],
    }


def _run_event_grounded_query(
    query: str,
    source_event: dict[str, Any],
    top_k: int,
    user_id: str | None,
) -> dict:
    event_video_id = source_event.get("video_id")
    behavior_events = [source_event]
    # The recommendation was generated from this event. Its stored evidence
    # must take precedence over nearby CLIP hits from a different action.
    retrieved_frames = _frames_from_behavior_events(
        behavior_events=behavior_events,
        video_id=event_video_id,
        limit=top_k,
    )

    if not retrieved_frames:
        try:
            from pipeline.storage.vector_store import search_with_query_expansion
            candidate_frames = search_with_query_expansion(
                query=query,
                top_k=max(top_k * 5, 20),
                video_id=event_video_id,
            )
            retrieved_frames = _filter_frames_to_event_window(
                frames=candidate_frames,
                event=source_event,
                margin_seconds=3.0,
            )[:top_k]
        except Exception as exc:
            print(f"event 기반 CLIP 검색 실패: {exc}", flush=True)
            retrieved_frames = []

    retrieved_frames = _attach_event_window_to_frames(retrieved_frames, source_event)

    if retrieved_frames and source_event.get("source_frames") and source_event.get("summary"):
        answer = str(source_event["summary"]).strip()
        used_llm = False
    else:
        retrieved_context = _build_retrieved_context(retrieved_frames)
        behavior_context = _build_behavior_event_context(behavior_events)
        prompt_hint = build_prompt_hint(user_id=user_id, video_id=event_video_id)
        answer = _generate_answer_with_langchain(
            query=query,
            retrieved_context=retrieved_context,
            behavior_context=behavior_context,
            prompt_hint=prompt_hint,
        )
        used_llm = answer != DEFAULT_FALLBACK_MESSAGE

    if answer == DEFAULT_FALLBACK_MESSAGE:
        answer = _build_fallback_answer(
            query=query,
            retrieved_frames=retrieved_frames,
            behavior_events=behavior_events,
        )

    return {
        "query": query,
        "video_id": event_video_id,
        "answer": answer,
        "results": retrieved_frames,
        "evidence_items": retrieved_frames,
        "behavior_events": behavior_events,
        "used_llm": used_llm,
    }


def _get_relevant_behavior_events(
    query: str,
    video_id: str | None,
    retrieved_frames: list[dict[str, Any]],
    recording_date: str | None = None,
    time_range: dict[str, int] | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """
    사용자 질문과 관련된 behavior_events를 가져온다.

    우선순위:
    1. 검색된 프레임 timestamp와 겹치는 행동 이벤트
    2. 영상 전체에서 중요한 행동 이벤트
    3. 질문 텍스트와 action/summary/evidence가 비슷한 행동 이벤트
    """
    candidates = []

    # 1. 검색된 프레임 주변의 behavior_events 조회
    for frame in retrieved_frames:
        frame_video_id = frame.get("video_id") or video_id
        timestamp = frame.get("timestamp")

        if frame_video_id is None or timestamp is None:
            continue

        try:
            timestamp = float(timestamp)

            scene_start = _safe_float(frame.get("scene_start"))
            scene_end = _safe_float(frame.get("scene_end"))
            overlapping_events = get_behavior_events_overlapping(
                video_id=frame_video_id,
                start_time=max((scene_start if scene_start is not None else timestamp) - 3.0, 0.0),
                end_time=(scene_end if scene_end is not None else timestamp) + 3.0,
                limit=5,
            )

            candidates.extend(_filter_events_by_datetime(overlapping_events, recording_date, time_range))

        except Exception as exc:
            print(f"겹치는 행동 이벤트 조회 실패: {exc}", flush=True)

    # 2. 영상 전체 주요 behavior_events 조회
    # 검색된 프레임과 겹치는 이벤트가 이미 있으면 그것만 근거로 쓴다.
    # 화면에 보이는 장면과 무관한 영상 전체 이벤트를 섞으면 답변의 시간대가 카드와 어긋난다.
    # 날짜/시간대 필터는 조회 후에 적용되므로, 필터가 있으면 후보를 넉넉히 가져온 뒤 거른다.
    if not candidates:
        try:
            has_filter = _has_datetime_filter(recording_date, time_range)
            top_events = get_top_behavior_events(
                video_id=video_id,
                limit=200 if has_filter else 10,
            )
            candidates.extend(_filter_events_by_datetime(top_events, recording_date, time_range)[:10])

        except Exception as exc:
            print(f"주요 행동 이벤트 조회 실패: {exc}", flush=True)

    candidates = _deduplicate_behavior_events(candidates)

    if not candidates:
        return []

    # 3. 질문과 관련성이 높은 순서로 정렬
    candidates = sorted(
        candidates,
        key=lambda event: (
            _behavior_query_score(query, event),
            float(event.get("interestingness") or 0.0),
            float(event.get("confidence") or 0.0),
            float(event.get("duration") or 0.0),
        ),
        reverse=True,
    )

    return candidates[:limit]


def _has_datetime_filter(recording_date: str | None, time_range: dict[str, int] | None) -> bool:
    if recording_date:
        return True

    if not time_range:
        return False

    try:
        start_hour = int(time_range.get("start_hour"))
        end_hour = int(time_range.get("end_hour"))
    except (TypeError, ValueError):
        return False

    return not (start_hour <= 0 and end_hour >= 24)


def _matches_datetime_filter(recorded_at, recording_date: str | None, time_range: dict[str, int] | None):
    if recording_date:
        if not recorded_at or recorded_at.date().isoformat() != recording_date:
            return False

    if not time_range:
        return True

    start_hour = time_range.get("start_hour")
    end_hour = time_range.get("end_hour")

    if start_hour is None or end_hour is None:
        return True

    try:
        start_hour = int(start_hour)
        end_hour = int(end_hour)
    except (TypeError, ValueError):
        return True

    if start_hour <= 0 and end_hour >= 24:
        return True

    if not recorded_at:
        return False

    event_hour = recorded_at.hour + recorded_at.minute / 60 + recorded_at.second / 3600

    if start_hour <= end_hour:
        return start_hour <= event_hour < end_hour

    return event_hour >= start_hour or event_hour < end_hour


def _filter_events_by_datetime(
    events: list[dict[str, Any]],
    recording_date: str | None,
    time_range: dict[str, int] | None,
):
    if not recording_date and not time_range:
        return events

    filtered_events = []

    for event in events:
        source_frames = event.get("source_frames") or []
        recorded_times = [
            trusted_capture_time(frame)
            for frame in source_frames
            if isinstance(frame, dict)
        ]

        if any(_matches_datetime_filter(recorded_at, recording_date, time_range) for recorded_at in recorded_times):
            filtered_events.append(event)

    return filtered_events


def _frames_from_behavior_events(
    behavior_events: list[dict[str, Any]],
    video_id: str | None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    frames = []

    for event in behavior_events:
        event_video_id = event.get("video_id") or video_id or "default"
        source_frames = event.get("source_frames") or []

        if not isinstance(source_frames, list):
            continue

        for frame in source_frames:
            if not isinstance(frame, dict):
                continue

            timestamp = frame.get("timestamp")
            if timestamp is None:
                timestamp = event.get("start_time")

            frames.append({
                "frame_id": frame.get("frame_id") or f"event-{event.get('id')}-{timestamp}",
                "frame_path": frame.get("frame_path"),
                "s3_key": frame.get("s3_key"),
                "timestamp": timestamp,
                "video_id": event_video_id,
                "object_labels": _normalize_labels(frame.get("object_labels")),
                "score": float(event.get("confidence") or event.get("interestingness") or 0.5),
            })

            if len(frames) >= limit:
                return frames

    return frames[:limit]


def _filter_frames_to_event_window(
    frames: list[dict[str, Any]],
    event: dict[str, Any],
    margin_seconds: float = 3.0,
) -> list[dict[str, Any]]:
    start_time = _safe_float(event.get("start_time"))
    end_time = _safe_float(event.get("end_time"))

    if start_time is None or end_time is None:
        return frames

    lower_bound = max(start_time - margin_seconds, 0.0)
    upper_bound = end_time + margin_seconds

    return [
        frame
        for frame in frames
        if (timestamp := _safe_float(frame.get("timestamp"))) is not None
        and lower_bound <= timestamp <= upper_bound
    ]


def _attach_event_window_to_frames(
    frames: list[dict[str, Any]],
    event: dict[str, Any],
) -> list[dict[str, Any]]:
    start_time = _safe_float(event.get("start_time"))
    end_time = _safe_float(event.get("end_time"))
    output = []

    for frame in frames:
        timestamp = _safe_float(frame.get("timestamp"))
        item = dict(frame)
        item["source_event_id"] = event.get("id")
        item["event_start"] = start_time
        item["event_end"] = end_time

        representative_timestamp = timestamp if timestamp is not None else start_time
        item["representative_timestamp"] = representative_timestamp

        if representative_timestamp is not None:
            item["playback_start"] = max(representative_timestamp - 3.0, 0.0)
            item["playback_end"] = representative_timestamp + 5.0
        else:
            item["playback_start"] = start_time
            item["playback_end"] = end_time

        output.append(item)

    return output


def _fallback_indexed_frames(
    video_id: str | None,
    limit: int = 5,
    recording_date: str | None = None,
    time_range: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    try:
        from pipeline.storage.vector_store import get_indexed_frames

        frames = get_indexed_frames(
            video_id=video_id,
            recording_date=recording_date,
            time_range=time_range,
        )
    except Exception as exc:
        print(f"대체 프레임 조회 실패: {exc}", flush=True)
        return []

    fallback_frames = []

    for index, frame in enumerate(frames[:limit]):
        fallback_frames.append({
            "frame_id": frame.get("frame_id") or f"fallback-{index}",
            "frame_path": frame.get("frame_path"),
            "s3_key": frame.get("s3_key"),
            "timestamp": frame.get("timestamp"),
            "video_id": frame.get("video_id") or video_id or "default",
            "object_labels": frame.get("object_labels", ""),
            "score": 0.0,
        })

    # 날짜/시간대를 골랐는데 맞는 프레임이 없으면 다른 날짜의 0초 프레임을 보여주지 않는다.
    if not fallback_frames and video_id and not _has_datetime_filter(recording_date, time_range):
        fallback_frames.append({
            "frame_id": f"fallback-{video_id}-0",
            "frame_path": None,
            "s3_key": None,
            "timestamp": 0.0,
            "video_id": video_id,
            "object_labels": "",
            "score": 0.0,
        })

    return fallback_frames


def _normalize_labels(value) -> str:
    if not value:
        return ""
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    return str(value)


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# 한 글자 키워드("물", "공")가 다른 단어 안에서 우연히 일치하지 않도록 먼저 지운다.
# 예: "반려동물"의 "물"이 모든 이벤트를 물 마시기 질문과 일치시켰다.
_SUBSTRING_TRAPS = ("동물", "공간", "공원", "공격")


def _strip_substring_traps(text: str) -> str:
    for trap in _SUBSTRING_TRAPS:
        text = text.replace(trap, "")
    return text


def _behavior_query_score(query: str, event: dict[str, Any]) -> float:
    """
    질문 텍스트와 행동 이벤트가 얼마나 관련 있는지 간단히 점수화한다.

    복잡한 임베딩 검색이 아니라, 현재는 action/summary/evidence의 키워드 포함 여부로 판단한다.
    """
    if not query:
        return 0.0

    query_text = _strip_substring_traps(query.lower().replace(" ", ""))

    event_text_parts = [
        event.get("subject"),
        event.get("action"),
        event.get("target_object"),
        event.get("summary"),
    ]

    evidence = event.get("evidence") or []

    if isinstance(evidence, list):
        event_text_parts.extend(str(item) for item in evidence)
    else:
        event_text_parts.append(str(evidence))

    event_text = " ".join(str(item or "") for item in event_text_parts)
    event_text = _strip_substring_traps(event_text.lower().replace(" ", ""))

    score = 0.0

    keyword_groups = [
        ["횟수", "몇번", "몇회", "반복"],
        ["그릇", "사료", "밥", "먹", "물", "마시", "bowl", "cup", "bottle"],
        ["울타리", "펜스", "gate", "fence"],
        ["올라", "올랐", "타고", "넘", "기어", "climb"],
        ["공", "스포츠공", "sportsball", "ball"],
        ["불안", "서성", "돌아다니", "배회"],
        ["사람", "person"],
        ["강아지", "dog"],
        ["고양이", "cat"],
    ]

    for group in keyword_groups:
        query_has_keyword = any(keyword in query_text for keyword in group)
        event_has_keyword = any(keyword in event_text for keyword in group)

        if query_has_keyword and event_has_keyword:
            score += 1.0

    # 질문에 들어간 긴 단어가 이벤트 텍스트에 포함되면 가산점
    rough_tokens = [
        token.strip()
        for token in query.replace("?", " ").replace(",", " ").split()
        if len(token.strip()) >= 2
    ]

    for token in rough_tokens:
        normalized_token = token.lower().replace(" ", "")
        if normalized_token and normalized_token in event_text:
            score += 0.3

    return score


def _build_behavior_event_context(behavior_events: list[dict[str, Any]]) -> str:
    """
    behavior_events를 LLM에게 전달하기 좋은 텍스트로 변환한다.
    """
    if not behavior_events:
        return "분석된 행동 이벤트 없음"

    lines = []

    for idx, event in enumerate(behavior_events, start=1):
        start_time = event.get("start_time")
        end_time = event.get("end_time")

        if start_time is not None and end_time is not None:
            time_text = f"{format_event_time(event, start_time)}~{format_event_time(event, end_time)}"
        else:
            time_text = "시간 정보 없음"

        evidence = event.get("evidence") or []
        if isinstance(evidence, list):
            evidence_text = " / ".join(str(item) for item in evidence[:5]) or "근거 없음"
        else:
            evidence_text = str(evidence)

        source_frames = event.get("source_frames") or []

        frame_text_items = []
        for frame in source_frames[:5]:
            timestamp = frame.get("timestamp")
            timestamp_text = format_frame_time(frame, timestamp) if timestamp is not None else "시간 없음"
            labels = frame.get("object_labels") or []
            frame_text_items.append(f"{timestamp_text}: {labels}")

        source_frame_text = " / ".join(frame_text_items) or "대표 프레임 정보 없음"

        lines.append(
            f"{idx}. behavior_event_id: {event.get('id')}\n"
            f"   time_range: {time_text}\n"
            f"   subject: {event.get('subject') or 'unknown'}\n"
            f"   action: {event.get('action') or 'unknown'}\n"
            f"   target_object: {event.get('target_object') or '없음'}\n"
            f"   summary: {event.get('summary') or '없음'}\n"
            f"   duration: {event.get('duration') or 0}초\n"
            f"   repeat_count: {event.get('repeat_count') or 0}\n"
            f"   confidence: {event.get('confidence') or 0}\n"
            f"   interestingness: {event.get('interestingness') or 0}\n"
            f"   evidence: {evidence_text}\n"
            f"   source_frames: {source_frame_text}"
        )

    return "\n".join(lines)


def _format_scene_range(frame: dict[str, Any]) -> str:
    """결과 카드에 표시되는 '재생 구간'과 같은 MM:SS 형식으로 장면 구간을 만든다."""
    start = _safe_float(frame.get("playback_start"))
    end = _safe_float(frame.get("playback_end"))
    representative = _safe_float(frame.get("representative_timestamp"))
    if representative is None:
        representative = _safe_float(frame.get("timestamp"))

    if start is None and representative is not None:
        start = max(representative - 3.0, 0.0)
    if end is None and representative is not None:
        end = representative + 5.0
    if start is None or end is None:
        return "알 수 없음"

    text = f"{format_frame_time(frame, start)}~{format_frame_time(frame, end)}"
    if representative is not None:
        text += f" (가장 비슷한 순간 {format_frame_time(frame, representative)})"
    return text


def _build_retrieved_context(retrieved_frames: list[dict[str, Any]]) -> str:
    """
    검색된 프레임 metadata를 LLM에게 전달하기 좋은 텍스트로 변환한다.
    """
    if not retrieved_frames:
        return "검색된 프레임 없음"

    lines = []

    for idx, frame in enumerate(retrieved_frames, start=1):
        timestamp = frame.get("timestamp")
        timestamp_text = format_frame_time(frame, timestamp) if timestamp is not None else "알 수 없음"

        object_labels = frame.get("object_labels") or "감지 객체 없음"
        score = frame.get("score")
        score_text = f"{float(score):.4f}" if score is not None else "알 수 없음"

        scene_text = _format_scene_range(frame)

        lines.append(
            f"{idx}. video_id: {frame.get('video_id', 'unknown')}\n"
            f"   frame_id: {frame.get('frame_id', 'unknown')}\n"
            f"   화면에 표시되는 재생 구간: {scene_text}\n"
            f"   timestamp: {timestamp_text}\n"
            f"   object_labels: {object_labels}\n"
            f"   similarity_score: {score_text}\n"
            f"   s3_key: {frame.get('s3_key') or '없음'}"
        )

    return "\n".join(lines)


def _generate_answer_with_langchain(
    query: str,
    retrieved_context: str,
    behavior_context: str,
    prompt_hint: str,
    model: str = "gpt-4o-mini",
) -> str:
    """
    LangChain을 사용해서 behavior_events + 검색 결과 기반 답변을 생성한다.
    OPENAI_API_KEY가 없거나 호출 실패 시 fallback 메시지를 반환한다.
    """
    if not os.getenv("OPENAI_API_KEY"):
        return DEFAULT_FALLBACK_MESSAGE

    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
너는 반려동물 영상 검색 서비스의 답변 도우미다.

너에게는 두 종류의 근거가 주어진다.

1. 분석된 행동 이벤트 behavior_events
- 영상에서 미리 분석된 반려동물 행동 후보이다.
- action, summary, repeat_count, duration, evidence를 포함한다.
- 추천질문은 이 behavior_events를 바탕으로 생성되었을 수 있다.
- 따라서 답변할 때 behavior_events를 우선 근거로 사용한다.

2. 검색된 프레임 metadata
- ChromaDB 검색으로 찾은 관련 프레임이다.
- timestamp, object_labels, similarity_score를 포함한다.
- 행동 이벤트를 보조하는 근거로 사용한다.

답변 규칙:
- 사용자는 내부 분석 로그가 아니라 "어느 장면을 보면 되는지"를 알고 싶어 한다.
- 첫 문장은 질문에 직접 답한다. 예: "고양이가 보이는 장면은 00:02 근처에서 확인할 수 있어요."
- 시간은 반드시 "검색된 프레임 근거"의 재생 구간을 사용한다. 가져온 영상은 전체 영상 시작 기준 MM:SS, 검증된 펫캠 촬영 시각은 HH:MM:SS로 표현한다. 청크 안의 상대 시각을 전체 영상 시각처럼 말하지 않는다.
- 행동 이벤트의 time_range(영상 전체 길이에 걸친 넓은 구간)를 그대로 말하지 않는다. 2초~58초처럼 넓은 구간을 안내하지 않는다.
- 질문에 나온 대상이나 행동(예: 쓰레기통, 뒤지기)이 summary, evidence, target_object, object_labels 어디에도 직접 나오지 않으면, 있다고 말하지 않는다. 이때는 "정확히 그 장면이라고 확신하긴 어렵지만 가장 비슷한 후보는 ~예요"처럼 후보라고 말한다.
- 근거에 없는 해석(호기심, 감정, 의도 등)을 덧붙이지 않는다. 화면에 보이는 것만 말한다.
- 가장 적합한 구간을 먼저 말한다. 다른 구간이 꼭 필요할 때만 한 곳을 덧붙인다. 화면의 관련 영상 목록에 이미 있는 후보를 모두 나열하지 않는다.
- 중복된 구간은 반복해서 나열하지 말고 하나로 묶는다.
- confidence, similarity_score, repeat_count, frame count, object_labels 원문, evidence 원문 같은 내부 수치는 노출하지 않는다.
- "분석된 행동 이벤트", "프레임 기반", "metadata", "ChromaDB" 같은 기술 용어를 사용자 답변에 쓰지 않는다.
- 행동을 과하게 단정하지 않는다. "~로 보여요", "~장면으로 확인해보면 좋아요"처럼 자연스럽게 말한다.
- 답변은 한두 문장으로 작성한다. 같은 구간이나 행동 설명을 반복하지 않는다.
- 행동이 불확실할 때만 확인이 필요하다고 짧게 덧붙인다.
- 한국어로 답변한다.
""".strip(),
            ),
            (
                "human",
                """
사용자 질문:
{query}

사용자/영상 맥락:
{prompt_hint}

분석된 행동 이벤트:
{behavior_context}

검색된 프레임 근거:
{retrieved_context}

위 근거를 사용해서 답변해줘.
""".strip(),
            ),
        ])

        llm = ChatOpenAI(
            model=model,
            temperature=0,
        )

        chain = prompt | llm | StrOutputParser()

        return chain.invoke({
            "query": query,
            "prompt_hint": prompt_hint,
            "behavior_context": behavior_context,
            "retrieved_context": retrieved_context,
        }).strip()

    except Exception as exc:
        print(f"LangChain RAG 답변 생성 실패: {exc}", flush=True)
        return DEFAULT_FALLBACK_MESSAGE


def _build_fallback_answer(
    query: str,
    retrieved_frames: list[dict[str, Any]],
    behavior_events: list[dict[str, Any]],
) -> str:
    """
    LLM을 못 쓸 때도 behavior_events와 검색 결과 기반으로 간단한 답변을 생성한다.
    """
    if retrieved_frames:
        # 대표 구간 하나를 문장으로 안내한다. 나머지 후보는 결과 카드에서 확인할 수 있다.
        frame = retrieved_frames[0]
        timestamp = _safe_float(frame.get("timestamp"))
        matching_event = next(
            (
                candidate for candidate in behavior_events
                if timestamp is not None
                and _safe_float(candidate.get("start_time")) is not None
                and _safe_float(candidate.get("end_time")) is not None
                and _safe_float(candidate["start_time"]) - 3.0 <= timestamp <= _safe_float(candidate["end_time"]) + 3.0
            ),
            None,
        )
        description = (
            _friendly_event_summary(matching_event) if matching_event
            else _friendly_labels(frame.get("object_labels"))
        )
        scene_range = _format_scene_range(frame).split(" (", 1)[0]
        return f"가장 가까운 후보는 {scene_range} 구간이에요. {description.rstrip('.')}."

    if behavior_events:
        event = _deduplicate_answer_events(behavior_events)[0]
        start = event.get("start_time")
        end = event.get("end_time")
        time_text = (
            f"{format_event_time(event, start)}~{format_event_time(event, end)}"
            if start is not None and end is not None
            else "확인 가능한 구간"
        )
        return f"{time_text}에 {_friendly_event_summary(event).rstrip('.')}."

    if retrieved_frames:
        top_items = []
        has_strong_match = any(float(frame.get("score") or 0.0) > 0 for frame in retrieved_frames)

        for frame in retrieved_frames[:3]:
            timestamp = frame.get("timestamp")
            timestamp_text = f"{float(timestamp):.2f}초" if timestamp is not None else "알 수 없는 시간"
            labels = _friendly_labels(frame.get("object_labels"))

            top_items.append(
                f"- {timestamp_text}: {labels}"
            )

        joined = "\n".join(top_items)

        if not has_strong_match:
            return (
                f"'{query}'와 완전히 딱 맞는 장면은 아직 뚜렷하지 않지만, 가까운 후보는 있어요.\n\n"
                f"{joined}\n\n"
                "검색 결과 화면에서 해당 구간을 확인해보세요."
            )

        return (
            f"'{query}'와 관련 있어 보이는 장면을 찾았어요.\n\n"
            f"{joined}\n\n"
            "필요하면 결과 영상을 눌러 바로 확인할 수 있어요."
        )

    return (
        f"'{query}'와 잘 맞는 장면을 아직 찾지 못했어요. "
        "다른 표현으로 검색하거나, 영상 분석이 끝난 뒤 다시 시도해보세요."
    )


def _deduplicate_answer_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    output = []

    for event in events:
        key = (
            event.get("video_id"),
            round(float(event.get("start_time") or 0.0), 1),
            round(float(event.get("end_time") or 0.0), 1),
            _friendly_event_summary(event),
        )

        if key in seen:
            continue

        seen.add(key)
        output.append(event)

    return output


def _format_user_time_range(start_time, end_time) -> str:
    if start_time is None:
        return "확인 가능한 구간"

    start_text = _format_user_seconds(start_time)

    if end_time is None:
        return f"{start_text} 근처"

    duration = max(0.0, float(end_time) - float(start_time))

    if duration < 8:
        return f"{start_text} 근처"

    return f"{start_text}부터 약 {_format_duration(duration)}"


def _format_user_seconds(value) -> str:
    seconds = max(0, int(round(float(value))))
    minutes, remaining_seconds = divmod(seconds, 60)

    if minutes <= 0:
        return f"{remaining_seconds}초"

    return f"{minutes}분 {remaining_seconds:02d}초"


def _format_duration(seconds: float) -> str:
    rounded = max(1, int(round(seconds)))
    minutes, remaining_seconds = divmod(rounded, 60)

    if minutes <= 0:
        return f"{remaining_seconds}초"

    if remaining_seconds == 0:
        return f"{minutes}분"

    return f"{minutes}분 {remaining_seconds}초"


def _friendly_intro(query: str, count: int) -> str:
    if count <= 1:
        return f"'{query}'와 관련 있어 보이는 장면을 찾았어요."

    return f"'{query}'와 관련 있어 보이는 장면 {count}개를 찾았어요."


def _friendly_event_summary(event: dict[str, Any]) -> str:
    summary = str(event.get("summary") or "").strip()
    action = str(event.get("action") or "").strip().lower()
    target = str(event.get("target_object") or "").strip()
    labels = _labels_from_event(event)

    if summary:
        return _soften_summary(summary)

    if target:
        return f"{target} 근처에서 움직임이 보여요."

    if "cat" in labels or "고양이" in summary:
        return "고양이가 화면에 보이는 구간이에요."

    if "dog" in labels or "강아지" in summary or "반려동물" in summary:
        return "반려동물이 움직이는 모습이 보여요."

    if action and action not in {"motion", "unknown"}:
        return f"{action} 행동으로 보이는 장면이에요."

    return "움직임이 확인된 장면이에요."


def _labels_from_event(event: dict[str, Any]) -> set[str]:
    labels = set()

    for frame in event.get("source_frames") or []:
        if not isinstance(frame, dict):
            continue
        raw_labels = frame.get("object_labels") or []
        if isinstance(raw_labels, str):
            candidates = raw_labels.split(",")
        else:
            candidates = raw_labels

        for label in candidates:
            normalized = str(label).strip().lower()
            if normalized:
                labels.add(normalized)

    return labels


def _soften_summary(summary: str) -> str:
    cleaned = re.sub(r"\s+", " ", summary).strip()
    cleaned = re.sub(r"\([^)]*(반복|신뢰도|confidence|frame|프레임)[^)]*\)", "", cleaned).strip()
    cleaned = cleaned.replace("것으로 추정되는 구간입니다", "것으로 보여요")
    cleaned = cleaned.replace("구간입니다", "장면이에요")
    if cleaned.endswith("움직임"):
        cleaned = cleaned[:-3] + "움직이는 모습이 보여요"

    if len(cleaned) > 70:
        cleaned = cleaned[:67].rstrip() + "..."

    return cleaned or "확인해볼 만한 장면이에요."


def _friendly_labels(value) -> str:
    labels = _normalize_labels(value)
    normalized = labels.lower()

    if "cat" in normalized:
        return "고양이가 보이는 장면이에요."
    if "dog" in normalized:
        return "강아지가 보이는 장면이에요."
    if "person" in normalized:
        return "사람이 함께 보이는 장면이에요."

    return "검색어와 비슷한 장면이에요."


def _deduplicate_behavior_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    behavior_events 중복 제거
    """
    seen = set()
    result = []

    for event in events:
        event_id = event.get("id")

        if event_id is not None:
            key = ("id", event_id)
        else:
            key = (
                event.get("video_id"),
                round(float(event.get("start_time") or 0.0), 2),
                round(float(event.get("end_time") or 0.0), 2),
                event.get("action"),
                event.get("target_object"),
            )

        if key in seen:
            continue

        seen.add(key)
        result.append(event)

    return result
