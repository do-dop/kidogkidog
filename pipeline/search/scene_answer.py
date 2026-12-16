"""Short Korean answers based only on returned scene evidence."""

import re
import math

from pipeline.search.video_time import frame_video_seconds


_ACTIONS = (
    (r"젖.{0,6}먹|수유", "젖 먹는"),
    (r"마시|마심|마셔|음수|(?<![가-힣])물(?:을|도|만)?\s*먹", "물 마시는"),
    (r"(?:사료|음식|먹이|밥|간식).{0,12}(?:먹|섭취)|식사", "밥 먹는"),
    # The description may name the eating motion without naming the food.
    # Nursing and drinking above retain their more specific labels.
    (r"(?<![가-힣])먹(?:고\s*있(?:어요|습니다|다|음|는)"
     r"|는\s*(?:모습|중|장면|행동)|었(?:어요|습니다|다|음)|어요|습니다|는다|음)", "밥 먹는"),
    (r"목욕|씻고|씻는", "목욕하는"),
    (r"잠을 자|잠자|낮잠", "잠자는"),
    (r"몸.{0,5}(?:털|터는)", "몸을 터는"),
)

# Keep the original description when it denies, anticipates, or only infers an
# action. Naming it as an observed action would remove that qualification.
_UNCONFIRMED = re.compile(
    r"지\s*(?:않|못)|(?:으)?려(?:고|는)|고\s*싶|는\s*척|추정"
    r"|것(?:으로\s*보|처럼\s*보|\s*같)|듯|수\s*없"
)


def _action(row):
    description = str(row.get("summary") or "")
    if _UNCONFIRMED.search(description):
        return None
    return next((label for pattern, label in _ACTIONS if re.search(pattern, description)), None)


# 서로 다른 행동이 섞였을 때 답변에 이름을 적는 최대 개수. 더 있으면 "등"으로 줄인다.
_NAMED_ACTIONS = 2


def _scene_names(results):
    """결과에 담긴 행동의 이름을 순서대로, 중복 없이 돌려준다."""
    names = []
    for row in results:
        action = _action(row)
        description = str(row.get("summary") or "").strip().rstrip(".")
        name = f"{action} 장면" if action else f"‘{description}’ 장면" if description else None
        if name and name not in names:
            names.append(name)
    return names


def build_scene_answer(results):
    if not results:
        return "살펴보고 싶은 행동이나 시간대를 골라 주시면 그 구간을 함께 찾아볼게요."
    first = results[0]
    names = _scene_names(results)
    subject = ", ".join(names[:_NAMED_ACTIONS]) or "관련 장면"
    if len(names) > _NAMED_ACTIONS:
        subject += " 등"
    partial = any(row.get("match_level") in {"related", "related_event"} for row in results)
    video_count = len({row.get("video_id") for row in results if row.get("video_id")})
    if video_count > 1:
        answer = f"{subject}을 영상 {video_count}개에서 찾았어요. 아래에서 보고 싶은 장면을 골라 보세요."
    else:
        timestamp = first.get("representative_timestamp")
        if timestamp is None:
            timestamp = first.get("timestamp") or 0
        whole = max(0, math.floor(frame_video_seconds(first, float(timestamp)) or 0))
        minute, second = divmod(whole, 60)
        moment = f"{minute:02d}:{second:02d}"
        location = f"영상 {moment}쯤부터"
        answer = (f"가까운 장면으로 {subject}이 보여요. {location} 살펴보세요." if partial
                  else f"{subject}을 찾았어요. {location} 확인해 보세요.")
    if partial:
        answer += " 이 장면은 어떠세요?"
    return answer
