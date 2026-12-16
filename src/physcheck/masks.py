"""유효 영역 마스크: 물리 가정이 성립하는 픽셀만 남긴다."""

from __future__ import annotations

import numpy as np

from .radiometry import to_unit_float


def valid_mask(
    *images: np.ndarray,
    low: float = 5 / 255,
    high: float = 250 / 255,
    roi: np.ndarray | None = None,
) -> np.ndarray:
    """모든 입력 이미지에서 너무 어둡지도 포화되지도 않은 픽셀만 True.

    판정은 **저장 값(선형화 전)** 기준이다. 포화·잡음은 센서 값에서 생기기 때문이다.
    컬러 이미지는 채널 중 하나라도 범위를 벗어나면 제외한다.
    roi(관심 영역, 예: 배경 제외·구역 분리 마스크)가 있으면 함께 적용한다.
    """
    if not images:
        raise ValueError("이미지가 최소 1장 필요합니다.")
    shape = images[0].shape[:2]
    mask = np.ones(shape, dtype=bool)
    for img in images:
        if img.shape[:2] != shape:
            raise ValueError(f"크기가 다릅니다: {img.shape[:2]} vs {shape}")
        v = to_unit_float(img)
        ok = (v >= low) & (v <= high)
        if ok.ndim == 3:
            ok = ok.all(axis=-1)
        mask &= ok
    if roi is not None:
        mask &= roi.astype(bool)
    return mask


def coverage(mask: np.ndarray, roi: np.ndarray | None = None) -> float:
    """검사 범위 비율: (검사한 픽셀 수) / (검사 대상 픽셀 수). 결과와 함께 반드시 보고한다."""
    denom = int(roi.astype(bool).sum()) if roi is not None else mask.size
    return float(mask.sum()) / denom if denom else 0.0
