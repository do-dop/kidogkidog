import re

from db.behavior_events import get_top_behavior_events
from pipeline.search.grounded_event_questions import grounded_event_question_items
from pipeline.search.question_generator import generate_question_items_from_behavior_events
from pipeline.storage.vector_store import get_indexed_frames
from pipeline.search.species_verification import has_confirmed_cat

_WATER_CONTEXT = re.compile(r"(?<![가-힣])물(?:을|이|에|에서|속|로|과|위|놀이|그릇|병|\s|$)|마시|수영|목욕|씻|water")
_HEDGED_ACTION = re.compile(r"것으로 보임|것 같|추정|듯함")

def _event_text(event: dict) -> str:
    """행동 이벤트에서 분류에 쓸 텍스트를 모은다."""
    return " ".join(
        str(event.get(key, "") or "")
        for key in [
            "subject",
            "action",
            "target_object",
            "summary",
            "evidence",
        ]
    ).lower().replace("반려동물", "")


def _event_category(event: dict) -> str:
    """비슷한 행동 이벤트를 하나의 카테고리로 묶는다."""
    text = _event_text(event)

    vehicle_words = ["차", "차량", "자동차", "바퀴", "vehicle", "car", "wheel"]
    under_words = ["아래", "밑", "숨", "들어", "under", "hide", "enter"]
    food_words = ["먹", "음식", "먹이", "사료", "밥", "그릇", "bowl", "food"]
    person_words = ["사람", "보호자", "손", "person", "human", "hand"]

    if any(word in text for word in vehicle_words) and any(word in text for word in under_words):
        return "vehicle_under"

    if any(word in text for word in vehicle_words):
        return "vehicle"

    if any(word in text for word in food_words):
        return "food"

    if _WATER_CONTEXT.search(text):
        return "water"

    if any(word in text for word in person_words):
        return "person"

    if any(word in text for word in under_words):
        return "hide_or_enter"

    return "other"


def _event_score(event: dict) -> float:
    try:
        interest = float(event.get("interestingness") or 0)
        confidence = float(event.get("confidence") or 0.5)
    except Exception:
        return 0.0
    description = " ".join(str(event.get(key) or "") for key in ("action", "summary"))
    return 0.8 * interest + 0.2 * confidence - (0.2 if _HEDGED_ACTION.search(description) else 0.0)


def _dedupe_events_by_category(events: list[dict], limit: int) -> list[dict]:
    """
    같은 종류 이벤트는 1개만 남긴다.
    음식 이벤트가 많이 잡혀도 추천 후보를 독점하지 않게 한다.
    """
    best_by_category: dict[str, dict] = {}

    for event in events:
        category = _event_category(event)

        if category not in best_by_category:
            best_by_category[category] = event
            continue

        if _event_score(event) > _event_score(best_by_category[category]):
            best_by_category[category] = event

    priority = [
        "vehicle_under",
        "vehicle",
        "hide_or_enter",
        "person",
        "water",
        "food",
        "other",
    ]

    result = []
    for category in priority:
        if category in best_by_category:
            result.append(best_by_category[category])

    return result[:limit]


def _question_category(question: str) -> str:
    text = question.lower()

    if any(word in text for word in ["차", "차량", "자동차", "바퀴", "밑", "아래"]):
        return "vehicle"
    if any(word in text for word in ["먹", "음식", "먹이", "사료", "밥", "그릇"]):
        return "food"
    if any(word in text for word in ["물", "마시"]):
        return "water"
    if any(word in text for word in ["사람", "보호자", "손"]):
        return "person"
    if any(word in text for word in ["숨", "들어", "머문"]):
        return "hide_or_enter"

    return "other"


def _dedupe_questions_by_category(questions: list[str], limit: int) -> list[str]:
    """
    같은 종류 질문은 1개만 남긴다.
    예: 음식 질문 3개 → 음식 질문 1개
    """
    result = []
    seen_categories = set()

    for question in questions:
        category = _question_category(question)

        if category in seen_categories:
            continue

        result.append(question)
        seen_categories.add(category)

        if len(result) >= limit:
            break

    return result


def _is_low_value_question(question: str) -> bool:
    """
    검색 결과로 이어지기 어려운 너무 넓은 추천 질문을 제외한다.
    예: 주변 물체 근처, 오래 이어진 행동처럼 구체적인 장면이 없는 질문.
    """
    text = str(question or "").strip()

    if not text:
        return True

    weak_phrases = [
        "주변 물체",
        "주변 객체",
        "주변 환경",
        "오래 이어진 행동",
        "행동이 있는 구간",
        "행동 후보",
    ]

    if any(phrase in text for phrase in weak_phrases):
        return True

    return False


def suggest_queries(
    user_id: str | None = None,
    video_id: str | None = None,
    limit: int = 3,
) -> list[str]:
    """
    추천 질문 생성.

    현재 방향:
    - 객체/장면 후보 기반 추천 질문은 사용하지 않는다.
    - 사용자 빈출 검색어도 섞지 않는다.
    - 현재 영상의 behavior_events 기반 질문만 만든다.
    """
    return [
        item["question"]
        for item in suggest_query_items(
            user_id=user_id,
            video_id=video_id,
            limit=limit,
        )
    ]


def suggest_query_items(
    user_id: str | None = None,
    video_id: str | None = None,
    limit: int = 3,
) -> list[dict]:
    """
    추천 질문과 해당 질문의 근거 behavior event metadata를 함께 반환한다.
    """
    if limit <= 0:
        return []

    behavior_events = get_top_behavior_events(
        video_id=video_id,
        limit=max(limit * 8, 30),
    )

    if behavior_events:
        grounded_items = grounded_event_question_items(behavior_events, limit)
        if len(grounded_items) >= limit:
            return grounded_items

        video_specific_questions = _generate_video_specific_questions(
            events=behavior_events,
            video_id=video_id,
            limit=limit,
        )
        generated_items = generate_question_items_from_behavior_events(
            events=behavior_events,
            limit=max((limit - len(grounded_items)) * 3, 9),
        )

        # 문장 선정 순서는 그대로 두고, 선택된 문장의 원본 metadata를 보존한다.
        generated_by_question = {}
        for item in grounded_items + generated_items:
            generated_by_question.setdefault(item["question"], item)

        generated_questions = [
            question
            for question in generated_by_question
            if not _is_low_value_question(question)
        ]

        grounded_questions = [item["question"] for item in grounded_items]
        generated_questions = grounded_questions + _dedupe_questions_by_category(
            [question for question in generated_questions if question not in grounded_questions],
            limit=limit - len(grounded_questions),
        )
        # 행동 기반 질문(생성 함수의 fallback 포함)을 먼저 선정한다.
        selected_questions = generated_questions[:limit]
        remaining_count = max(0, limit - len(selected_questions))

        # 빈 자리만 라벨 질문으로 보충하며, 이미 선정된 문장은 제외한다.
        if remaining_count:
            supplemental_questions = [
                question
                for question in _deduplicate_keep_order(video_specific_questions)
                if question not in selected_questions
                # A label can prove the object is present, but cannot prove
                # that the pet moved near it or inspected it.
                and "근처에서 움직인" not in question
                and "살펴보는" not in question
            ]
            selected_questions.extend(supplemental_questions[:remaining_count])

        if selected_questions:
            return [
                dict(generated_by_question[question])
                if question in generated_by_question else
                dict(
                    _build_question_item(
                        question=question,
                        # "고양이가 보이는 장면"은 한 이벤트가 아니라 영상 전체에서 찾아야 한다.
                        event=None if _SPECIES_PRESENCE.search(question)
                        else _best_event_for_question(question, behavior_events),
                    ),
                    question_source="label fallback",
                    original_event_id=None,
                )
                for question in selected_questions
            ]

    indexed_questions = _generate_questions_from_indexed_frames(
        video_id=video_id,
        limit=limit,
    )

    if indexed_questions:
        return [
            {
                "question": question,
                "source_event_id": None,
                "event_start": None,
                "event_end": None,
                "question_source": "frame fallback",
                "original_event_id": None,
            }
            for question in indexed_questions
        ]

    return []


def get_suggestion_behavior_events(
    video_id: str | None = None,
    limit: int = 5,
) -> list[dict]:
    """
    UI에서 '오늘 발견한 주요 행동'을 보여주기 위한 행동 이벤트 반환.
    같은 종류의 행동은 1개만 남겨서 음식 질문이 여러 개 반복되지 않게 한다.
    """
    events = get_top_behavior_events(
        video_id=video_id,
        limit=max(limit * 8, 30),
    )

    filtered_events = []
    seen_signatures = set()

    for event in events:
        confidence = event.get("confidence")

        if confidence is None:
            confidence = 0.5

        if float(confidence) < 0.3:
            continue

        signature = _behavior_event_signature(event)
        if signature in seen_signatures:
            continue

        seen_signatures.add(signature)
        filtered_events.append(event)

    # 여기서 카테고리별로 1개만 남김
    # 예: 음식 이벤트가 여러 개 있어도 food 1개만 남음
    deduped_events = _dedupe_events_by_category(
        filtered_events,
        limit=limit,
    )

    return deduped_events[:limit]


def get_suggestion_events(
    video_id: str | None = None,
    limit: int = 5,
) -> list[dict]:
    """
    예전 scene_event 기반 추천 근거 함수.

    현재는 객체/장면 후보 기반 추천을 사용하지 않으므로 빈 리스트를 반환한다.
    app.py에서 이 함수를 import하고 있을 수 있어서 함수 이름만 유지한다.
    """
    return []


def has_behavior_events(video_id: str | None = None) -> bool:
    """
    특정 영상에 행동 이벤트가 존재하는지 확인한다.
    """
    behavior_events = get_top_behavior_events(
        video_id=video_id,
        limit=1,
    )

    return bool(behavior_events)


def _generate_video_specific_questions(
    events: list[dict],
    video_id: str | None,
    limit: int = 3,
) -> list[str]:
    labels = _labels_from_behavior_events(events)

    if len(labels) < 2:
        labels.extend(_labels_from_indexed_frames(video_id=video_id))

    if "cat" in labels and not has_confirmed_cat(video_id):
        labels = [label for label in labels if label != "cat"]

    questions = []

    for label in labels:
        label_text = _label_to_question_text(label)
        if not label_text:
            continue

        if label in {"cat", "dog"}:
            questions.append(f"{label_text}가 보이는 장면 보여줘")
            questions.append(f"{label_text}가 움직인 장면 찾아줘")
        elif label == "person":
            questions.append("사람이 함께 보이는 장면 있어?")
        else:
            questions.append(f"{label_text} 근처에서 움직인 장면 찾아줘")
            questions.append(f"{label_text}을 살펴보는 장면 있어?")

        if len(questions) >= limit:
            break

    return _deduplicate_keep_order(questions)[:limit]


def _labels_from_behavior_events(events: list[dict]) -> list[str]:
    label_counts: dict[str, int] = {}

    for event in events:
        target = str(event.get("target_object") or event.get("target") or "").strip().lower()
        if target:
            label_counts[target] = label_counts.get(target, 0) + 2

        for frame in event.get("source_frames") or []:
            if not isinstance(frame, dict):
                continue

            for label in _parse_object_labels(frame.get("object_labels")):
                label_counts[label] = label_counts.get(label, 0) + 1

    return _sort_labels(label_counts)


def _labels_from_indexed_frames(video_id: str | None) -> list[str]:
    try:
        frames = get_indexed_frames(video_id=video_id)
    except Exception as exc:
        print(f"영상별 추천 질문용 프레임 라벨 조회 실패: {exc}", flush=True)
        return []

    label_counts: dict[str, int] = {}

    for frame in frames:
        for label in _parse_object_labels(frame.get("object_labels")):
            label_counts[label] = label_counts.get(label, 0) + 1

    return _sort_labels(label_counts)


def _sort_labels(label_counts: dict[str, int]) -> list[str]:
    priority = {
        "cat": 0,
        "dog": 1,
        "person": 2,
        "bowl": 3,
        "cup": 4,
        "bottle": 5,
        "sports ball": 6,
        "ball": 7,
        "couch": 8,
        "bed": 9,
    }

    return [
        label
        for label, _count in sorted(
            label_counts.items(),
            key=lambda item: (
                priority.get(item[0], 50),
                -item[1],
                item[0],
            ),
        )
    ]


def _behavior_event_signature(event: dict) -> str:
    # Only collapse the same recorded action here. Broad food/water/person
    # categories are applied later, after each action can compete on evidence.
    action = re.sub(r"\s+", "", str(event.get("action") or "").lower())
    target = re.sub(r"\s+", "", str(event.get("target_object") or "").lower())
    return f"{action}:{target}" if action or target else str(event.get("id"))


def _deduplicate_keep_order(items: list[str]) -> list[str]:
    seen = set()
    result = []

    for item in items:
        normalized = str(item).strip()

        if not normalized:
            continue

        if normalized in seen:
            continue

        seen.add(normalized)
        result.append(normalized)

    return result


def _build_question_item(question: str, event: dict | None) -> dict:
    if not event:
        return {
            "question": question,
            "source_event_id": None,
            "event_start": None,
            "event_end": None,
        }

    return {
        "question": question,
        "source_event_id": event.get("id"),
        "event_start": event.get("start_time"),
        "event_end": event.get("end_time"),
    }


def _best_event_for_question(question: str, events: list[dict]) -> dict | None:
    if not events:
        return None

    # 점수는 공통 키워드(+1) / 문자열 토큰(+0.2)의 합이다.
    # 토큰 하나(예: "보이는")만 겹친 정도로는 연결하지 않고, 질문이 고양이나 강아지 한쪽만
    # 말하면 그 동물로 적힌 이벤트에만 연결한다.
    matched_events = [
        event for event in events
        if _question_event_score(question, event) >= _MIN_LINK_SCORE and _event_fits_species(question, event)
    ]
    if not matched_events:
        return None

    return max(
        matched_events,
        key=lambda event: (
            _question_event_score(question, event),
            float(event.get("interestingness") or 0.0),
            float(event.get("confidence") or 0.0),
        ),
    )


_MIN_LINK_SCORE = 0.4
_CAT_TEXT = re.compile(r"고양이|냥이|캣|\bcats?\b|kitten", re.I)
_DOG_TEXT = re.compile(r"강아지|멍멍이|\bdogs?\b|puppy|(?<![가-힣])개(?![가-힣])", re.I)
_SPECIES_PRESENCE = re.compile(r"(?:고양이|강아지|개|냥이|멍멍이)(?:가|를|는|도)?\s*(?:보이는|나오는|나온)\s*장면")


def _species_of(text: str) -> str | None:
    cat, dog = bool(_CAT_TEXT.search(text)), bool(_DOG_TEXT.search(text))
    if cat == dog:
        return None
    return "cat" if cat else "dog"


def _event_fits_species(question: str, event: dict) -> bool:
    """질문이 한 동물만 말하면 이벤트도 그 동물이어야 한다. 동물이 안 적힌 이벤트는 확인할 수 없으므로 제외한다."""
    wanted = _species_of(str(question or ""))
    if wanted is None:
        return True
    text = " ".join(str(event.get(key) or "") for key in ("subject", "action", "target_object", "summary"))
    return _species_of(text) == wanted


def _question_event_score(question: str, event: dict) -> float:
    question_text = str(question or "").lower().replace(" ", "")
    event_text = " ".join(
        str(event.get(key) or "")
        for key in ("subject", "action", "target_object", "summary")
    ).lower().replace(" ", "")

    evidence = event.get("evidence") or []
    if isinstance(evidence, list):
        event_text += "".join(str(item).lower().replace(" ", "") for item in evidence)

    score = 0.0
    keywords = [
        "먹", "밥", "사료", "물", "마시", "그릇", "bowl", "food", "water",
        "사람", "손", "person", "hand",
        "움직", "걷", "이동", "탐색",
        "만지", "건드", "비비", "긁",
        "가방", "공", "장난감", "소파", "침대",
    ]

    for keyword in keywords:
        if keyword in question_text and keyword in event_text:
            score += 1.0

    for token in question.replace("?", " ").replace(",", " ").split():
        normalized = token.strip().lower().replace(" ", "")
        if len(normalized) >= 2 and normalized in event_text:
            score += 0.2

    return score


def _generate_questions_from_indexed_frames(
    video_id: str | None = None,
    limit: int = 3,
) -> list[str]:
    """
    behavior_events가 아직 없는 영상도 빈 추천 영역으로 남지 않도록
    인덱싱된 프레임의 객체 라벨을 기반으로 검색 가능한 질문을 만든다.
    """
    try:
        frames = get_indexed_frames(video_id=video_id)
    except Exception as exc:
        print(f"프레임 기반 추천 질문 생성 실패: {exc}", flush=True)
        return []

    label_counts: dict[str, int] = {}

    for frame in frames:
        labels = _parse_object_labels(frame.get("object_labels"))
        for label in labels:
            label_counts[label] = label_counts.get(label, 0) + 1

    sorted_labels = [
        label
        for label, _count in sorted(
            label_counts.items(),
            key=lambda item: item[1],
            reverse=True,
        )
    ]
    if "cat" in sorted_labels and not has_confirmed_cat(video_id, frames=frames):
        sorted_labels = [label for label in sorted_labels if label != "cat"]

    questions = []

    for label in sorted_labels:
        label_text = _label_to_question_text(label)
        if not label_text:
            continue

        questions.extend([
            f"{label_text} 근처에 머문 장면 보여줘",
            f"{label_text}을 만지거나 살펴보는 장면 있어?",
            f"{label_text} 주변에서 움직인 장면 찾아줘",
        ])

        if len(questions) >= limit:
            break

    if len(questions) < limit and frames:
        questions.extend([
            "움직임이 잘 보이는 장면 찾아줘",
            "반려동물이 머무른 장면 보여줘",
            "주변 물체를 살펴보는 장면 있어?",
        ])

    questions = [
        question
        for question in _deduplicate_keep_order(questions)
        if not _is_low_value_question(question)
    ]

    return questions[:limit]


def _parse_object_labels(value) -> list[str]:
    if not value:
        return []

    if isinstance(value, list):
        raw_labels = value
    else:
        raw_labels = str(value).split(",")

    labels = []
    for label in raw_labels:
        normalized = str(label).strip().lower()
        if normalized:
            labels.append(normalized)

    return labels


def _label_to_question_text(label: str) -> str | None:
    label_map = {
        "dog": "강아지",
        "cat": "고양이",
        "person": "사람",
        "bowl": "그릇",
        "cup": "컵",
        "bottle": "물병",
        "sports ball": "공",
        "ball": "공",
        "backpack": "가방",
        "handbag": "가방",
        "suitcase": "가방",
        "chair": "의자",
        "couch": "소파",
        "bed": "침대",
        "dining table": "테이블",
        "toy": "장난감",
    }

    return label_map.get(label, label if len(label) <= 12 else None)
