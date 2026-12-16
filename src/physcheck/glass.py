"""유리 영역 검사 (vial). 아직 설계 단계: 인터페이스와 할 일만 둔다.

(a) 구역 분리   : train 한 장으로 불투명/유리 마스크를 한 번 만든다 (test 사용 금지).
(b) 굴절 윤곽 불변: 조명만 바뀌면 유리 안쪽 윤곽선의 위치·방향은 그대로.
(c) 하이라이트 위치: 반각 벡터 법칙. 원기둥 가정 + 카메라 위치 가정 필요.
(d) 하이라이트 색: 비금속 정반사는 광원 색 → 흰 조명이면 무채색.
"""

from __future__ import annotations

import numpy as np


def refraction_edge_invariance(src: np.ndarray, gen: np.ndarray, glass_mask: np.ndarray) -> float:
    """(b) TODO: 윤곽 지도(예: Canny 또는 기울기 방향) 비교. 후보: LightGlue 매칭 개수(Kang 외 2025)."""
    raise NotImplementedError


def highlight_shift_sign(
    src: np.ndarray, gen: np.ndarray, glass_mask: np.ndarray, light_azimuth_change_deg: float
) -> bool:
    """(c) TODO: 하이라이트 중심 이동 방향이 광원 방위각 변화와 같은 부호인지."""
    raise NotImplementedError


def highlight_chroma(gen_lin: np.ndarray, highlight_mask: np.ndarray) -> float:
    """(d) 하이라이트 영역의 평균 채도(0=무채색). 선형 RGB 입력.

    채도 = (max(RGB) − min(RGB)) / max(RGB) 의 평균.
    """
    if highlight_mask.sum() == 0:
        return float("nan")
    px = gen_lin[highlight_mask]
    mx = px.max(axis=-1)
    mn = px.min(axis=-1)
    return float(np.mean((mx - mn) / (mx + 1e-6)))
