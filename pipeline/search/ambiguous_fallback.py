"""Ground uncertain pet questions in visible actions and offer a useful scene."""

from __future__ import annotations

import re
from typing import Any

from pipeline.search.interpretive_query import _description
from pipeline.search.video_time import format_event_time


_INFERENCE = re.compile(
    r"보이|같아|듯|느껴|기분|감정|마음|원하|싶어|하려고|가려고|기다리|"
    r"이유|왜|때문|의도|목적|행복|슬퍼|불안|차분|편안|피곤|목이\s*(?:마르|마른|말라)|"
    r"호기심|경계|반가워|관심|가장|앞부분.*뒷부분"
)
_ACTIVE = re.compile(r"움직|이동|달리|뛰|넘|올라|내려|탐색|돌아다니|활동|놀")
_QUIET = re.compile(r"쉬|휴식|누워|잠|앉|가만|기다")
_DRINK = re.compile(r"물.{0,8}마시|마시.{0,8}물|음수")
_FOOD = re.compile(r"사료|먹이|음식|밥|간식|급식|먹")


def is_inferential_question(query: str) -> bool:
    """Detect an inference request, not a particular saved question sentence."""
    return bool(_INFERENCE.search(query))


def choose_context_events(query: str, events: list[dict[str, Any]], limit: int = 2) -> list[dict[str, Any]]:
    """Prefer an action related to the question, then a salient observed action."""
    wants_drink = bool(re.search(r"목이\s*(?:마르|마른|말라)|갈증|물\s*마시", query))
    wants_food = bool(re.search(r"배\s*고프|먹고\s*싶|음식|사료", query))
    wants_wait = "기다" in query
    wants_calm = bool(re.search(r"차분|편안|쉬고\s*싶|피곤", query))

    def rank(event: dict[str, Any]) -> tuple[float, float, float]:
        description = " ".join(str(event.get(key) or "") for key in ("action", "summary", "target_object"))
        semantic = (
            (4 if wants_drink and _DRINK.search(description) else 0)
            + (4 if wants_food and _FOOD.search(description) else 0)
            + (4 if wants_wait and "기다" in description else 0)
            + (4 if wants_calm and _QUIET.search(description) else 0)
        )
        return semantic, float(event.get("interestingness") or 0), float(event.get("confidence") or 0)

    selected, seen = [], set()
    for event in sorted(events, key=rank, reverse=True):
        description = _description(event)
        if not description or description in seen:
            continue
        selected.append(event)
        seen.add(description)
        if len(selected) >= limit:
            break
    return selected


def build_contextual_answer(query: str, events: list[dict[str, Any]]) -> str:
    """Describe evidence first; keep uncertain motives and feelings as interpretations."""
    if not events:
        return "어떤 행동을 살펴볼까요? 영상이나 행동을 지정해 주시면 그 장면을 함께 찾아볼게요."

    observations: list[str] = []
    descriptions: list[str] = []
    first_time = ""
    for event in events[:2]:
        description = _description(event)
        if not description:
            continue
        description = re.sub(r"모습을$", "모습", description)
        description = re.sub(r"행동을 하고$", "행동을 하는 모습", description)
        description = re.sub(r"행동을 보이$", "행동을 보이는 모습", description)
        moment = event.get("answer_time", event.get("start_time"))
        try:
            time = format_event_time(event, float(moment)) if moment is not None else ""
        except (TypeError, ValueError):
            time = ""
        if not first_time:
            first_time = time
        observations.append(f"{time} 무렵 {description}" if time else description)
        descriptions.append(description)
    if not observations:
        return "영상의 행동을 함께 살펴볼까요? 보고 싶은 장면을 골라 주세요."
    observed = ", ".join(observations) + ("이 보여요." if descriptions[-1].endswith("모습") else " 모습이 보여요.")
    evidence = " ".join(str(event.get(key) or "") for event in events for key in ("action", "summary", "target_object"))
    first = observations[0] + ("이 보여요." if descriptions[0].endswith("모습") else " 모습이 보여요.")

    if re.search(r"차분|편안|쉬고\s*싶|피곤", query) and _ACTIVE.search(evidence) and not _QUIET.search(evidence):
        return f"차분한 순간을 묻는다면 활동적인 쪽에 가까워 보여요. {first}"
    if re.search(r"목이\s*(?:마르|마른|말라)|갈증", query) and _DRINK.search(evidence):
        return f"{first} 갈증을 해소하려는 움직임으로 예상돼요."
    if "기다" in query and "기다" in evidence:
        if len(observations) > 1 and _FOOD.search(evidence):
            return f"{observed} 먹이를 기다리던 흐름으로 예상돼요."
        return f"{first} 무엇을 기다리는지 살펴볼 단서가 되는 구간이에요."
    if re.search(r"어디로|가려고|향하", query):
        target_index = next((index for index, event in enumerate(events[:len(observations)])
                             if str(event.get("target_object") or "").strip() not in {"", "없음", "반려동물"}), None)
        target = str(events[target_index].get("target_object") or "").strip() if target_index is not None else ""
        target_observation = observations[target_index] if target_index is not None else observations[0]
        target_evidence = target_observation + ("이 보여요." if descriptions[target_index or 0].endswith("모습") else " 모습이 보여요.")
        return (f"{target} 쪽으로 향한 것으로 예상돼요. {target_evidence}" if target
                else f"움직임의 방향을 살펴보려면 {first_time or '이 구간'}부터 확인해 보세요. {first}")
    if re.search(r"먹고\s*싶|배\s*고프", query) and _FOOD.search(evidence):
        return f"먹이에 관심을 보이는 행동으로 예상돼요. {first}"
    if re.search(r"이유|왜|때문", query) and "기다" in evidence:
        return f"{observed} 잠시 머무른 모습은 기다리는 행동과 이어진 것으로 예상돼요."
    if _FOOD.search(evidence):
        return f"먹이를 기다리거나 먹는 흐름이 중심이에요. {observed}"
    return f"{first} 질문하신 상태를 살펴볼 참고 구간으로 골랐어요."
