"""감마 곡선 처리: 저장된 픽셀 값 <-> 빛의 양에 비례하는 선형 값.

물리 검사(나눗셈, 덧셈)는 선형 값에서만 성립하므로 모든 검사 전에 선형화한다.
곡선을 모르는 데이터는 sRGB를 가정하고, `CURVES`의 다른 곡선으로 민감도를 본다.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def to_unit_float(img: np.ndarray) -> np.ndarray:
    """uint8/uint16 이미지를 0~1 float32로 바꾼다. float 입력은 그대로 둔다."""
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    if img.dtype == np.uint16:
        return img.astype(np.float32) / 65535.0
    return img.astype(np.float32, copy=False)


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    """sRGB(IEC 61966-2-1) 역변환. 입력은 0~1."""
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055).astype(np.float32)


def gamma_to_linear(gamma: float) -> Callable[[np.ndarray], np.ndarray]:
    """순수 거듭제곱 곡선. gamma=1.0이면 이미 선형(머신비전 카메라 기본값인 경우가 많다고 알려져 있음, 확인 필요)."""

    def _f(v: np.ndarray) -> np.ndarray:
        return (np.clip(v, 0.0, 1.0) ** gamma).astype(np.float32)

    return _f


# 민감도 분석용 곡선 모음. 기본 가정은 "srgb".
CURVES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "srgb": srgb_to_linear,
    "linear": gamma_to_linear(1.0),
    "gamma1.8": gamma_to_linear(1.8),
    "gamma2.2": gamma_to_linear(2.2),
    "gamma2.4": gamma_to_linear(2.4),
}


def linearize(img: np.ndarray, curve: str = "srgb") -> np.ndarray:
    """저장된 이미지를 선형 값(0~1 float32)으로 바꾼다."""
    if curve not in CURVES:
        raise ValueError(f"알 수 없는 곡선 {curve!r}; 가능한 값={list(CURVES)}")
    return CURVES[curve](to_unit_float(img))
