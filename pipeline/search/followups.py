"""Check candidate questions against one recording before offering them."""

from db.behavior_events import get_behavior_events_for_aggregation
from pipeline.search.aggregate_query import event_matches_action, parse_count_action
from pipeline.search.query_clarification import COUNT_QUESTIONS
from pipeline.search.sequence_query import NEIGHBOR_QUESTIONS, run_sequence_query


def _anchor_event(first: dict, timeline: list[dict]) -> dict | None:
    anchor_id = first.get("source_event_id")
    if anchor_id is not None:
        return next((e for e in timeline if str(e["id"]) == str(anchor_id)), None)

    # Frame-only searches may pick a different thumbnail in the same episode.
    # Offsets restart at zero for each chunk, so never match by seconds alone.
    key = first.get("s3_key")
    if not key:
        return None
    chunk, marker, _ = key.partition("_frame_")
    moment = first.get("timestamp")
    overlaps = []
    for event in timeline:
        keys = [f.get("s3_key") for f in event.get("source_frames") or [] if isinstance(f, dict)]
        if key in keys:
            return event
        if (marker and moment is not None and event.get("start_time") is not None
                and event.get("end_time") is not None
                and float(event["start_time"]) <= float(moment) <= float(event["end_time"])
                and any(k and k.startswith(chunk + marker) for k in keys)):
            overlaps.append(event)
    return overlaps[0] if len(overlaps) == 1 else None


def build_followups(response: dict, time_range: dict | None) -> list[dict]:
    from pipeline.search.rag_chain import SEQUENCE_MIN_RESULTS, _run_aggregate_query

    first = response["results"][0]
    video = first.get("video_id") or response.get("video_id")
    if not video or (response.get("video_id") and response["video_id"] != video):
        return []
    date = response.get("recording_date")
    timeline = get_behavior_events_for_aggregation(video_id=video)
    anchor = _anchor_event(first, timeline)
    questions = []
    asked = response["query"].strip()
    previous_count = parse_count_action(asked)

    def offer(query, preview, source=None):
        if query == asked or len(questions) >= 3:
            return
        if not any(row.get("s3_key") and row.get("video_id") == video for row in preview["results"]):
            return
        questions.append({"query": query, "video_id": video, "source_event_id": source,
                          "recording_date": date, "time_range": time_range})

    if anchor:
        for action, query in COUNT_QUESTIONS.items():
            if previous_count and action == previous_count[0]:
                continue
            if event_matches_action(anchor, action):
                preview = _run_aggregate_query(query, video, 3, date, time_range, timeline=timeline)
                if preview.get("aggregate_result"):
                    offer(query, preview)
                    break
        for query in NEIGHBOR_QUESTIONS:
            preview = run_sequence_query(query, video, SEQUENCE_MIN_RESULTS, date, time_range,
                                         events=timeline, anchor_event_id=anchor["id"])
            offer(query, preview, anchor["id"])

    for intent, query in (("timeline", "행동을 시간순으로 보여줘"),
                          ("first", "처음에는 뭐 했어?"),
                          ("last", "마지막에는 뭐 했어?"),
                          ("summary", "주요 행동을 순서대로 요약해줘")):
        if len(questions) == 3:
            break
        current_intent = response.get("sequence_intent")
        if current_intent == "timeline" and "요약" in asked:
            current_intent = "summary"
        if intent == current_intent or query == asked:
            continue
        preview = run_sequence_query(query, video, SEQUENCE_MIN_RESULTS, date, time_range, events=timeline)
        offer(query, preview)
    return questions
