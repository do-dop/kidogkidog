import os
import re
import time

from fastapi import APIRouter, BackgroundTasks, HTTPException

from api.schemas import QueryRequest
from db.search_history import insert_search_log, upsert_user_frequent_query
from pipeline.search.result_grouping import group_results_by_video
from pipeline.search.scene_answer import build_scene_answer
from pipeline.search.ambiguous_fallback import (
    build_contextual_answer, choose_context_events, is_inferential_question,
)

# 처음 검색은 화면이 10개를 요청하고, '장면 더 보기'에서만 더 큰 값을 보낸다.
MAX_TOP_K = 50


router = APIRouter(tags=["search"])


@router.post("/query")
def query(request: QueryRequest, background_tasks: BackgroundTasks):
    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="query가 필요합니다."
        )

    top_k = max(1, min(request.top_k, MAX_TOP_K))
    started_at = time.perf_counter()
    route_decision = None
    expose_route = os.getenv("QUESTION_ROUTER_EXPOSE_RESULT", "").lower()

    try:
        from pipeline.search.question_router import get_router_mode, run_shadow_classification

        if get_router_mode() == "shadow":
            if expose_route in {"1", "true", "yes"}:
                route_decision = run_shadow_classification(request.query)
            else:
                background_tasks.add_task(run_shadow_classification, request.query)
    except Exception as exc:
        # 질문 라우터는 shadow 기능이므로 어떤 실패도 기존 검색을 막지 않는다.
        print(f"질문 라우터 shadow 실행 실패: {exc}", flush=True)

    try:
        from pipeline.search.rag_chain import run_rag_query

        rag_result = run_rag_query(
            query=request.query,
            video_id=request.video_id,
            top_k=top_k,
            user_id=request.user_id,
            recording_date=request.recording_date,
            time_range=request.time_range.dict() if request.time_range else None,
            source_event_id=request.source_event_id,
            event_start=request.event_start,
            event_end=request.event_end,
        )
    finally:
        latency_ms = int((time.perf_counter() - started_at) * 1000)

    # 순서 질문의 결과는 같은 영상 안의 단계 목록이다. 영상별 한 장으로 묶으면 단계가 사라진다.
    is_sequence = rag_result.get("query_type") == "sequence"
    # 집계 구간과 상태 설명의 근거도 같은 영상 안에 여러 개가 있을 수 있다.
    separate = is_sequence or bool(rag_result.get("aggregate_result")) or rag_result.get("query_type") in {"state", "comparison", "intervals", "recommendation", "incident"}
    raw_results = rag_result.get("results", [])
    grouped_results = raw_results if separate else group_results_by_video(raw_results, top_k)
    raw_evidence = rag_result.get("evidence_items", raw_results)
    grouped_evidence = (
        grouped_results if raw_evidence is raw_results
        else raw_evidence if separate
        else group_results_by_video(raw_evidence, top_k)
    )

    if request.user_id and "video_candidates" not in rag_result:
        result_count = len(grouped_results)
        try:
            insert_search_log(
                user_id=request.user_id,
                query_raw=request.query,
                video_id=request.video_id,
                top_k=top_k,
                result_count=result_count,
                latency_ms=latency_ms,
            )
            upsert_user_frequent_query(
                user_id=request.user_id,
                query_raw=request.query,
            )
        except Exception as exc:
            print(f"검색 로그 저장 실패: {exc}", flush=True)

    answer = rag_result["answer"]
    if (not separate and not is_inferential_question(request.query) and grouped_results
            and not rag_result.get("clarification")
            and all(row.get("match_level") in {"behavior_event", "related_event"} for row in grouped_results)):
        answer = build_scene_answer(grouped_results)

    # A weak search or clarification still has useful observations in the
    # selected video. Explain those before asking the user to narrow the query.
    if re.search(r"찾지 못|확인하지 못|질문을 이해하지 못", answer):
        events = rag_result.get("behavior_events") or []
        if request.video_id and not events:
            try:
                from db.behavior_events import get_behavior_events
                events = get_behavior_events(video_id=request.video_id, limit=300)
            except Exception as exc:
                print(f"검색 실패 답변의 행동 조회 실패: {type(exc).__name__}", flush=True)
        if not events:
            events = [{"action": row.get("summary"), "summary": row.get("summary"),
                       "start_time": row.get("timestamp")}
                      for row in grouped_results if row.get("summary")]
        if events:
            answer = build_contextual_answer(request.query, choose_context_events(request.query, events))
        elif request.video_id:
            answer = "선택한 영상의 행동을 바탕으로 살펴볼게요. 궁금한 시간대나 행동을 알려 주시면 더 자세히 설명해드릴게요."
        else:
            answer = "살펴볼 영상을 선택해 주세요. 영상 속 행동을 바탕으로 질문에 답해드릴게요."

    response = {
        "status": "ok",
        "query": request.query,
        "video_id": request.video_id,
        "recording_date": request.recording_date,
        "top_k": top_k,
        "answer": answer,
        "results": grouped_results,
        "evidence_items": grouped_evidence,
        "behavior_events": rag_result.get("behavior_events", []),
        "used_llm": rag_result["used_llm"],
        "query_type": rag_result.get("query_type", "search"),
        "total_event_count": rag_result.get("total_event_count"),
        "excluded_event_count": rag_result.get("excluded_event_count", 0),
        "sequence_intent": rag_result.get("sequence_intent"),
        "truncated": rag_result.get("truncated", False),
    }

    if "video_candidates" in rag_result:
        response["video_candidates"] = rag_result["video_candidates"]
    if route_decision and expose_route in {"1", "true", "yes"}:
        response["question_route"] = route_decision.to_dict()

    if rag_result.get("aggregate_result") is not None:
        response["aggregate_result"] = rag_result["aggregate_result"]
    if rag_result.get("clarification") is not None:
        response["clarification"] = dict(rag_result["clarification"])
        if re.search(r"찾지 못|확인하지 못|질문을 이해하지 못", str(response["clarification"].get("question") or "")):
            response["clarification"]["question"] = answer

    response["followups"] = []
    if grouped_results and not response.get("clarification") and "video_candidates" not in response:
        try:
            from pipeline.search.followups import build_followups

            response["followups"] = build_followups(response, request.time_range.dict() if request.time_range else None)
        except Exception as exc:
            print(f"후속 질문 생성 실패: {exc}", flush=True)

    return response
