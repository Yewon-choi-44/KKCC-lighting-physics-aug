"""검사 ② 빛의 중첩 (생성기 비교 잣대).

선형 공간에서 I(A+B) + I(0) = I(A) + I(B).
I(0)은 추가 광원 없이 기존(앰비언트) 조명만 있는 사진이다. 기존 조명이 없으면 0으로 둔다.
"""

from __future__ import annotations

import numpy as np


def superposition_residual(
    i_a: np.ndarray,
    i_b: np.ndarray,
    i_ab: np.ndarray,
    mask: np.ndarray,
    i_0: np.ndarray | None = None,
) -> float:
    """상대 잔차 = |I(A+B) + I(0) − I(A) − I(B)| 의 평균 / I(A+B)의 평균 (마스크 안, 선형 값).

    포화가 있으면 선형성이 깨지므로 mask에서 포화 픽셀을 반드시 빼야 한다.
    """
    base = np.zeros_like(i_ab) if i_0 is None else i_0
    resid = np.abs(i_ab + base - i_a - i_b)
    if resid.ndim == 3:
        resid = resid.mean(axis=-1)
        ref = i_ab.mean(axis=-1)
    else:
        ref = i_ab
    if mask.sum() == 0:
        return float("nan")
    return float(resid[mask].mean() / (ref[mask].mean() + 1e-6))
