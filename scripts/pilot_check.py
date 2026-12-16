"""시험 촬영(파일럿) 점검 스크립트.

사용법:
    uv run python scripts/pilot_check.py <촬영 폴더>

폴더 안의 파일 이름 규칙은 docs/capture_protocol.md 5절을 따른다.
  - 선형성: *_LIN060.dng, *_LIN030.dng, *_LIN015.dng, *_LIN008.dng
  - 조명 위치: {재질}_{물체}_L1.dng ~ L5.dng

점검 항목
  1. 선형성: 셔터 시간이 2배면 픽셀 값도 2배인가 (RAW 처리 경로가 선형인지)
  2. 정렬: 조명만 바꾼 사진끼리 픽셀이 어긋나지 않았나 (위상 상관으로 이동량 추정)
  3. 검사 ①: 같은 물체의 L1~L5 쌍마다 texture_leak_score와 검사 범위 비율
"""

from __future__ import annotations

import itertools
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physcheck import coverage, texture_leak_score, valid_mask  # noqa: E402

SHUTTER = {"LIN060": 1 / 60, "LIN030": 1 / 30, "LIN015": 1 / 15, "LIN008": 1 / 8}


def load_linear(path: Path) -> np.ndarray:
    """DNG → 선형 float32(0~1). 감마·자동 밝기·화이트밸런스 없음."""
    import rawpy

    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
            use_camera_wb=False,
            user_wb=[1.0, 1.0, 1.0, 1.0],
            half_size=True,  # 속도를 위해 절반 해상도
        )
    return rgb.astype(np.float32) / 65535.0


def check_linearity(files: dict[str, Path]) -> None:
    keys = [k for k in SHUTTER if k in files]
    if len(keys) < 2:
        print("[선형성] 파일 부족 → 건너뜀")
        return
    imgs = {k: load_linear(files[k]) for k in keys}
    ref = imgs[keys[0]]
    m = valid_mask(*[(v * 255).astype(np.uint8) for v in imgs.values()])
    print("[선형성] 기대 배율 vs 실제 배율 (중앙값, 유효 픽셀 %.1f%%)" % (100 * coverage(m)))
    for k in keys[1:]:
        expected = SHUTTER[k] / SHUTTER[keys[0]]
        actual = float(np.median(imgs[k][m] / (ref[m] + 1e-6)))
        print(f"  {keys[0]}→{k}: 기대 {expected:.2f}, 실제 {actual:.2f}, 오차 {100 * (actual / expected - 1):+.1f}%")


def shift_estimate(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """위상 상관으로 b가 a에 비해 몇 픽셀 이동했는지 추정."""
    ga, gb = a.mean(axis=-1), b.mean(axis=-1)
    fa, fb = np.fft.fft2(ga - ga.mean()), np.fft.fft2(gb - gb.mean())
    r = fa * np.conj(fb)
    r /= np.abs(r) + 1e-12
    corr = np.abs(np.fft.ifft2(r))
    dy, dx = np.unravel_index(np.argmax(corr), corr.shape)
    h, w = corr.shape
    return (dy - h if dy > h // 2 else dy, dx - w if dx > w // 2 else dx)


def main(folder: Path) -> None:
    files = {p.stem: p for p in sorted(folder.glob("*.dng"))}
    lin = {m.group(1): p for s, p in files.items() if (m := re.search(r"(LIN\d{3})$", s))}
    check_linearity(lin)

    groups: dict[str, dict[str, Path]] = {}
    for s, p in files.items():
        m = re.match(r"(.+_o\d+)_(L[1-5])$", s)
        if m:
            groups.setdefault(m.group(1), {})[m.group(2)] = p
    for obj, lights in sorted(groups.items()):
        print(f"\n[{obj}] 조명 {sorted(lights)}")
        imgs = {k: load_linear(v) for k, v in sorted(lights.items())}
        for a, b in itertools.combinations(sorted(imgs), 2):
            dy, dx = shift_estimate(imgs[a], imgs[b])
            m = valid_mask((imgs[a] * 255).astype(np.uint8), (imgs[b] * 255).astype(np.uint8))
            score = texture_leak_score(imgs[a], imgs[b], m)
            flag = "  ← 어긋남! 재촬영" if abs(dy) + abs(dx) > 1 else ""
            print(f"  {a}-{b}: 이동 ({dy},{dx})px, 검사범위 {100 * coverage(m):.1f}%, 검사① {score:+.3f}{flag}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
