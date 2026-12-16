"""검사 ① 반사율 불변.

조명만 바뀌면 I = R·S 에서 R(반사율)이 그대로이므로,
비율 사진 I_gen / I_src = S_gen / S_src 에는 물체의 무늬·질감이 나타나면 안 된다.

현재 구현: 비율 사진 계산, 중앙값/MAD 표준화(Küchler 외 2026의 SIE 아이디어),
"비율 사진의 윤곽이 원본 무늬 윤곽과 얼마나 겹치나" 점수.
합격선은 아직 없다. 대조군 결과로 정한다(docs/physics_checks.md).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-6


def _gray(lin: np.ndarray) -> np.ndarray:
    """선형 RGB → 선형 휘도(Rec.709 계수). 이미 1채널이면 그대로."""
    if lin.ndim == 2:
        return lin
    return (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).astype(np.float32)


def ratio_image(src_lin: np.ndarray, gen_lin: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """log(gen/src). 마스크 밖은 NaN. 로그를 쓰면 곱셈이 덧셈이 되어 다루기 쉽다."""
    r = np.log(_gray(gen_lin) + EPS) - np.log(_gray(src_lin) + EPS)
    return np.where(mask, r, np.nan).astype(np.float32)


def robust_standardize(x: np.ndarray) -> np.ndarray:
    """중앙값/MAD 표준화. 전역 노출 차이(로그 비율의 상수 이동)에 불변."""
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    return (x - med) / (1.4826 * mad + EPS)


def _grad_mag(x: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(np.nan_to_num(x, nan=0.0))
    return np.hypot(gx, gy)


def texture_leak_score(src_lin: np.ndarray, gen_lin: np.ndarray, mask: np.ndarray) -> float:
    """비율 사진의 윤곽과 원본 무늬 윤곽의 상관(마스크 안).

    0에 가까울수록 "조명만 바뀐" 쪽, 클수록 "원본 무늬가 비율에 새어 나옴(재질 변화)" 쪽.
    캐스트 섀도 경계는 원본 무늬와 겹치지 않으므로 이 점수를 크게 올리지 않는다.
    가정: 무광(Lambertian). 정반사·포화 영역에서는 신뢰도가 떨어진다.
    """
    log_r = ratio_image(src_lin, gen_lin, mask)
    g_ratio = _grad_mag(log_r)
    g_src = _grad_mag(np.log(_gray(src_lin) + EPS))
    m = mask & np.isfinite(log_r)
    # 경계 픽셀의 기울기는 마스크 밖 NaN→0 때문에 부풀 수 있어 한 칸 안쪽만 쓴다.
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False
    if m.sum() < 2:
        return float("nan")
    a, b = g_ratio[m], g_src[m]
    if a.std() < EPS or b.std() < EPS:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])
