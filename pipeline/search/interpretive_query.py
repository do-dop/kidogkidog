"""Explain interpretive pet questions with the selected video's observed actions."""

from __future__ import annotations

import re
from typing import Any

from pipeline.search.video_time import format_event_time


def interpretive_question_kind(query: str) -> str | None:
    """Only route questions whose answer needs an inference beyond a visible action."""
    if re.search(r"배(?:가|는)?\s*(?:고프|고픈|고파)|배고픔|허기|식욕", query):
        return "hunger"
    if re.search(r"가장.*행복|행복.*순간|기분.*어때|어떤.*기분|즐거워\s*보|신나\s*보", query):
        return "happiness" if "행복" in query else "mood"
    if re.search(r"무엇을\s*하려|뭘\s*하려|뭐\s*하려|하려고\s*움직|무슨\s*의도|목적이\s*뭐", query):
        return "intent"
    if (re.search(r"왜|이유|때문", query)
            and re.search(r"반려동물|강아지|고양이|개가|개는", query)
            and re.search(r"움직|뛰|달리|걸|다가|접근|올라|내려", query)):
        return "cause"
    return None


def _clock_seconds(label: str) -> float:
    """화면에 보이는 'MM:SS'(또는 'H:MM:SS') 시각을 초로 바꿔 정렬 기준으로 쓴다.

    청크 안의 초(moment)는 청크마다 0부터 다시 시작해 영상 시각 순서와 다르다.
    """
    try:
        total = 0.0
        for part in label.split(":"):
            total = total * 60 + float(part)
        return total
    except ValueError:
        return float("inf")


def _description(event: dict[str, Any]) -> str:
    raw = str(event.get("action") or event.get("summary") or "").strip()
    generic = r"있는 구간으로 감지|감지됨|초 동안 움직임을 보인|추정되는 구간"
    if re.search(generic, raw):
        summary = str(event.get("summary") or "").strip()
        raw = summary if summary and not re.search(generic, summary) else ""
    raw = re.sub(r"^(?:반려동물|강아지|고양이)(?:이|가|은|는)\s*", "", raw)
    raw = re.sub(r"것으로 보임\.?$", "모습", raw)
    raw = re.sub(r"(하고|하는) 모습이 관찰됨\.?$", r"\1 모습", raw)
    raw = re.sub(r"함\.?$", "하는 모습", raw)
    raw = re.sub(r"(?:입니다|있어요|합니다|했어요|보입니다|보임|있음)\.?$", "", raw)
    return raw.strip(" .")[:90]


def select_context_events(kind: str, events: list[dict[str, Any]], limit: int = 3) -> list[dict[str, Any]]:
    """Choose distinct, relevant actions; never use an unrelated search hit as proof."""
    preferred = {
        "hunger": r"사료|먹이|음식|밥|간식|급식|먹|그릇",
        "happiness": r"놀|장난감|꼬리|교감|함께|상호작용|쉬|휴식",
        "mood": r"놀|장난감|꼬리|쉬|휴식|상호작용|먹|마시",
        "intent": r"향해|접근|다가|기다|먹|마시|올라|내려|놀",
        "cause": r"반응|다가|접근|향해|먹|마시|놀|움직",
    }[kind]

    def score(event: dict[str, Any]) -> tuple[float, float, float]:
        description = " ".join(str(event.get(key) or "") for key in ("action", "summary", "target_object"))
        match = len(re.findall(preferred, description))
        if kind == "happiness":
            if re.search(r"놀|꼬리\s*흔|교감|상호작용", description):
                match += 20
            elif re.search(r"사료|먹이|음식|밥|간식|급식|먹", description):
                match += 5 + len(re.findall(r"사료|먹이|음식|밥|간식|급식|먹", description))
        if kind == "hunger" and re.search(r"물\s*(?:그릇|마시)|음수", description) and not re.search(r"사료|먹이|음식|밥|간식|급식|먹", description):
            match = 0
        return (float(match), float(event.get("interestingness") or 0), float(event.get("confidence") or 0))

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for event in sorted(events, key=score, reverse=True):
        description = _description(event)
        if not description or description in seen:
            continue
        selected.append(event)
        seen.add(description)
        if len(selected) >= limit:
            break
    return selected


def build_interpretive_answer(kind: str, events: list[dict[str, Any]]) -> str:
    """State what is visible, then give a bounded interpretation of that evidence."""
    if not events:
        return (
            "영상의 행동 분석 정보가 준비되면 관찰된 장면을 바탕으로 설명해드릴게요."
        )

    scenes = []
    for event in events[:3]:
        action = _description(event)
        if not action:
            continue
        moment = event.get("answer_time", event.get("start_time"))
        try:
            time_label = format_event_time(event, float(moment)) if moment is not None else ""
            order = _clock_seconds(time_label)
        except (TypeError, ValueError):
            time_label, order = "", float("inf")
        scenes.append((order, f"{time_label} {action if action.endswith('모습') else action + ' 모습'}".strip()))
    # 시간순으로 한 줄씩 보여 줘서 읽기 쉽게 한다.
    observed = "\n\n영상에서 확인된 장면이에요.\n" + "\n".join(f"• {text}" for _, text in sorted(scenes))
    evidence = " ".join(str(event.get(key) or "") for event in events for key in ("action", "summary", "target_object"))
    food_noun = bool(re.search(r"사료|먹이|음식|밥|간식|급식", evidence))
    drinking = bool(re.search(r"물(?:을|그릇)?\s*(?:마시|먹)|음수", evidence))
    food = food_noun or (bool(re.search(r"먹", evidence)) and not drinking)
    play = bool(re.search(r"놀|꼬리\s*흔|교감|상호작용", evidence))
    resting = bool(re.search(r"쉬|휴식|누워|잠", evidence))
    moving = bool(re.search(r"움직|이동|걷|달리|뛰|다가|접근|향하|올라|내려", evidence))
    moving_event = next((event for event in events if re.search(
        r"움직|이동|걷|달리|뛰|다가|접근|향하|올라|내려",
        str(event.get("action") or event.get("summary") or ""),
    )), None)
    target = str((moving_event or {}).get("target_object") or "").strip()
    if target in {"없음", "반려동물"}:
        target = ""
    moving_text = " ".join(str((moving_event or {}).get(key) or "") for key in ("action", "summary", "target_object"))
    food_movement = bool(re.search(r"사료|먹이|음식|밥|간식|급식", moving_text))
    obstacle = bool(re.search(r"장애물.{0,12}넘", evidence))

    if kind == "hunger":
        if food:
            assessment = "먹이를 찾거나 먹는 행동이 배고픔과 관련된 단서로 보여요. 배가 고팠을 가능성이 있어 보여요."
        elif drinking:
            assessment = "이 장면은 물을 마시는 행동이 중심으로 보여요. 수분을 섭취하는 모습으로 예상돼요."
        elif resting:
            assessment = "이 장면은 쉬는 행동이 중심으로 보여요. 휴식을 취하는 모습으로 예상돼요."
        else:
            assessment = f"이 장면은 배고픔보다는 {_description(events[0])}에 가까워 보여요."
    elif kind == "happiness":
        if play:
            assessment = "놀이·상호작용 장면이 행복해 보이는 순간의 후보로 예상돼요. 이 장면을 먼저 살펴보세요."
        elif food:
            assessment = "먹이를 먹는 장면이 행복해 보이는 순간의 후보로 예상돼요. 먹이에 관심을 보이는 행동을 근거로 제시해요."
        else:
            assessment = "영상에서 확인된 행동이 두드러지는 장면을 행복감을 살펴볼 참고 장면으로 제시해요."
    elif kind == "mood":
        if play:
            assessment = "놀이·상호작용에 관심을 보이며 즐거워하는 듯한 모습으로 예상돼요."
        elif food:
            assessment = "먹이에 관심을 보이는 모습으로 예상돼요."
        elif resting:
            assessment = "편안하게 쉬는 모습으로 예상돼요."
        else:
            assessment = "영상에서 보이는 행동에 집중하는 모습으로 예상돼요."
    elif kind == "intent":
        if target and moving and food_movement and re.search(r"사료|먹이|음식|밥|간식|급식", target):
            assessment = f"{target}에 다가가 먹이를 먹으려는 움직임으로 예상돼요."
        elif drinking:
            assessment = "물을 마시려는 움직임으로 예상돼요."
        elif obstacle:
            assessment = "장애물을 넘어가려는 움직임으로 예상돼요."
        elif target and moving:
            assessment = f"{target} 쪽으로 관심을 보이며 움직인 것으로 예상돼요."
        else:
            assessment = "영상에서 보이는 행동을 이어가려는 움직임으로 예상돼요."
    else:
        if drinking:
            assessment = "물을 마시기 위한 움직임으로 예상돼요."
        elif food:
            where = f"{target}에 " if target else ""
            assessment = f"{where}다가가 먹이를 먹으려고 한 것으로 보여요."
        elif obstacle:
            assessment = "장애물을 넘으려는 시도에서 움직임이 이어진 것으로 예상돼요."
        elif target and moving:
            assessment = f"{target}에 관심을 두고 그쪽으로 움직인 것으로 예상돼요."
        else:
            assessment = "영상에서 보이는 행동과 연결된 움직임으로 예상돼요."
    return assessment + observed
