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


def _unsupported_focus(query: str, evidence: str) -> str:
    """Name a requested behavior only when the selected events do not describe it."""
    focus_patterns = (
        (r"다른\s*(?:동물|강아지|고양이|개)", "다른 동물에게 관심을 보이는 모습",
         r"다른\s*(?:동물|강아지|고양이|개)|두\s*마리|서로|상호작용|교감"),
        (r"(?:사람|보호자|주인).*(?:반가워|관심|교감)|(?:반가워|교감).*(?:사람|보호자|주인)",
         "사람과 반갑게 교감하는 모습", r"사람|보호자|주인|상호작용|교감"),
        (r"(?:주변|사방).*(?:경계|살피|둘러)|경계|살피|둘러보", "주변을 살피는 모습",
         r"경계|살피|둘러|탐색|주변을\s*보"),
        (r"(?:계속|같은\s*곳).*(?:바라보|응시)|바라보|응시", "한곳을 바라보는 모습",
         r"바라보|응시|주시|쳐다보"),
        (r"멈춰|가만히|머무르", "멈춰 머무는 모습", r"멈추|가만|머무|기다"),
        (r"갑자기|급하게|급히", "갑작스럽게 움직이는 모습", r"갑자기|급하게|급히|빠르게|순간"),
        (r"기다리", "무언가를 기다리는 모습", r"기다리|대기"),
        (r"쉬고\s*싶|피곤", "쉬려는 모습", r"쉬|휴식|누워|잠"),
        (r"목이\s*(?:마르|마른|말라)|갈증", "갈증을 느끼는 모습", _DRINK.pattern),
        (r"배\s*고프|먹고\s*싶", "먹이를 찾는 모습", _FOOD.pattern),
    )
    for question_pattern, focus, evidence_pattern in focus_patterns:
        if re.search(question_pattern, query) and not re.search(evidence_pattern, evidence):
            return focus
    return ""


def _main_behavior(evidence: str, first_description: str) -> str:
    if _DRINK.search(evidence):
        return "물을 마시는 행동"
    if re.search(r"장애물.{0,12}넘", evidence):
        return "장애물을 넘으려는 행동"
    if "기다" in evidence and _FOOD.search(evidence):
        return "먹이를 기다리는 행동"
    if _FOOD.search(evidence):
        return "먹이를 먹는 행동"
    if _ACTIVE.search(evidence):
        return "움직이며 활동하는 행동"
    return first_description if first_description.endswith("모습") else first_description + " 모습"


def is_inferential_question(query: str) -> bool:
    """Detect an inference request, not a particular saved question sentence."""
    return bool(_INFERENCE.search(query))


def choose_context_events(query: str, events: list[dict[str, Any]], limit: int = 2) -> list[dict[str, Any]]:
    """Prefer an action related to the question, then a salient observed action."""
    wants_drink = bool(re.search(r"목이\s*(?:마르|마른|말라)|갈증|물\s*마시", query))
    wants_food = bool(re.search(r"배\s*고프|먹고\s*싶|음식|사료", query))
    wants_wait = "기다" in query
    wants_calm = bool(re.search(r"차분|편안|쉬고\s*싶|피곤", query))
    wants_other_animal = bool(re.search(r"다른\s*(?:동물|강아지|고양이|개)", query))
    wants_person = bool(re.search(r"사람|보호자|주인", query))
    wants_looking = bool(re.search(r"경계|살피|둘러보|바라보|응시", query))

    def rank(event: dict[str, Any]) -> tuple[float, float, float]:
        description = " ".join(str(event.get(key) or "") for key in ("action", "summary", "target_object"))
        semantic = (
            (4 if wants_drink and _DRINK.search(description) else 0)
            + (4 if wants_food and _FOOD.search(description) else 0)
            + (4 if wants_wait and "기다" in description else 0)
            + (4 if wants_calm and _QUIET.search(description) else 0)
            + (6 if wants_other_animal and re.search(r"다른\s*(?:동물|강아지|고양이|개)|두\s*마리|서로|상호작용|교감", description) else 0)
            + (6 if wants_person and re.search(r"사람|보호자|주인|상호작용|교감", description) else 0)
            + (4 if wants_looking and re.search(r"경계|살피|둘러|탐색|바라보|응시|주시", description) else 0)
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
    first_evidence = " ".join(str(events[0].get(key) or "") for key in ("action", "summary", "target_object"))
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
    unsupported = _unsupported_focus(query, evidence)
    if unsupported:
        main_behavior = _main_behavior(first_evidence, descriptions[0])
        if re.search(r"이유|왜|때문", query):
            return f"{first} 이 구간에서는 {main_behavior}이 두드러져요. {unsupported}의 이유를 추정하기보다 이 행동을 먼저 살펴보세요."
        return f"{unsupported}보다는 {main_behavior}이 두드러져요. {first} 이 장면은 어때요?"
    if re.search(r"이유|왜|때문", query) and "기다" in evidence:
        return f"{observed} 잠시 머무른 모습은 기다리는 행동과 이어진 것으로 예상돼요."
    if _FOOD.search(evidence):
        return f"먹이를 기다리거나 먹는 흐름이 중심이에요. {observed}"
    main_behavior = _main_behavior(first_evidence, descriptions[0])
    return f"{main_behavior}이 이 영상에서 두드러져요. {first} 이 장면은 어때요?"
