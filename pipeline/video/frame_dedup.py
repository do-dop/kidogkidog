"""직전에 남긴 프레임과 거의 같은 '움직임 없음' 프레임을 임베딩 전에 걸러낸다.

펫캠은 대부분 정지 화면이라, 2초마다 뽑은 보조 프레임이 서로 거의 같다. 이런 프레임에
CLIP 임베딩(CPU에서 프레임당 약 2초)과 GCS 업로드를 쓰는 것은 낭비다.

규칙:
- 움직임이 감지된 프레임(motion_detected=True)은 절대 버리지 않는다.
- 청크의 첫 프레임은 항상 남긴다.
- 움직임 없는 프레임은 "마지막으로 남긴 프레임"과 비교해 차이가 임계값 미만일 때만 버린다.
  (바로 앞 프레임이 아니라 남긴 프레임과 비교하므로, 천천히 변하는 장면은 누적되어 결국 남는다.)
- 임계값(IDLE_FRAME_MIN_DIFF, 기본 1.0) 0 이하이면 기능을 끈다.
  정지 영상 청크 12개 표본에서 1.0은 보조 프레임의 약 80%를 걸렀고, 센서 노이즈(연속 프레임 차이
  중앙값 0.04~1.2)는 이 값 아래, 눈에 띄는 움직임은 대부분 위였다.
"""
import os

import cv2
import numpy as np

# 비교용 축소 크기. 작을수록 빠르고 센서 노이즈에 둔감하다.
_COMPARE_SIZE = (64, 36)


def _default_threshold():
    try:
        return float(os.getenv("IDLE_FRAME_MIN_DIFF", "1.0"))
    except ValueError:
        return 0.0


def _signature(frame_path):
    image = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    small = cv2.resize(image, _COMPARE_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32)


def frame_difference(signature_a, signature_b):
    """두 서명의 평균 절대 차이(0~255)."""
    return float(np.mean(np.abs(signature_a - signature_b)))


def drop_unchanged_idle_frames(frames, threshold=None):
    """변화 없는 움직임 없음 프레임을 목록과 디스크에서 제거한다.

    Args:
        frames: extract_frames가 돌려준 dict 목록(timestamp 순).
        threshold: 평균 절대 차이(0~255) 기준. None이면 환경변수 IDLE_FRAME_MIN_DIFF.

    Returns:
        (남은 프레임 목록, 버린 프레임 수)
    """
    if threshold is None:
        threshold = _default_threshold()
    if threshold <= 0 or len(frames) < 2:
        return frames, 0

    kept = []
    dropped = 0
    last_signature = None

    for frame in frames:
        signature = _signature(frame["frame_path"])

        # 읽지 못한 프레임이나 움직임이 있는 프레임, 첫 프레임은 판단하지 않고 남긴다.
        if signature is None or frame.get("motion_detected") or last_signature is None:
            kept.append(frame)
            if signature is not None:
                last_signature = signature
            continue

        if frame_difference(signature, last_signature) < threshold:
            dropped += 1
            try:
                os.remove(frame["frame_path"])
            except OSError:
                pass
            continue

        kept.append(frame)
        last_signature = signature

    return kept, dropped
