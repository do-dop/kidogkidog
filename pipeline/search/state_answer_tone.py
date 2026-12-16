"""Keep mood answers cautious when neutral postures invite several readings."""

from __future__ import annotations

import re


_FEELING = re.compile(r"슬퍼|불안해|무서워|외로워|피곤해|편안해|신나|행복해|우울해")
_NEGATION = re.compile(r"보이지.{0,4}않|보이는.{0,8}없|장면은\s*없|기색은\s*없")
_AMBIGUOUS_POSTURE = re.compile(r"뒤.{0,8}바라|조용히\s*앉|가만히\s*앉|고개를\s*돌|멈춰\s*서")


def qualify_emotion_answer(query: str, answer: str) -> str:
    """Do not turn an ambiguous gaze or still pose into proof of no emotion."""
    feeling = _FEELING.search(query)
    posture = _AMBIGUOUS_POSTURE.search(answer)
    if not feeling or not posture or not _NEGATION.search(answer):
        return answer
    cue = posture.group()
    if "바라" in cue:
        scene = "뒤쪽을 바라보는 모습" if "뒤" in cue else "시선을 옮기는 모습"
    elif "앉" in cue:
        scene = "조용히 앉아 있는 모습"
    elif "돌" in cue:
        scene = "고개를 돌리는 모습"
    else:
        scene = "잠시 멈춰 있는 모습"
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", answer) if part.strip()]
    detail = " ".join(sentences[1:])
    first = f"{scene}은 {feeling.group()} 보인다고 느껴질 수도 있어요."
    return f"{first} {detail}" if detail else first
