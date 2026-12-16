#!/usr/bin/env python3
"""
Albumentations Random Lighting Demo

- MVTec 품목에서 원하는 수의 정상 이미지를 선택
- 원본 1장당 원하는 개수만큼 random variant 생성
- case1~4 중 하나를 랜덤 선택
- 선택된 case 내부의 angle / intensity / center / sigma / 반복 횟수 등을 랜덤화
- 선택된 실제 파라미터를 metadata.json에 기록
- 기존 프로젝트의 generated_dir / anomaly_dir / model_dir / symbolic link를 사용하지 않음
"""

from __future__ import annotations

import datetime as dt
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import albumentations as A
except ImportError as exc:
    raise SystemExit(
        'Albumentations import 실패. uv 프로젝트라면: uv add "albumentationsx[headless]"'
    ) from exc


# =============================================================================
# 사용자 설정: 이 CONFIG만 수정하면 됩니다.
# =============================================================================
CONFIG = {
    # MVTec 품목
    "category": "vial",

    # 데이터 split
    "split": "train",

    # 특정 이미지 번호를 직접 지정하려면 예: [0, 3, 10]
    # None이면 start_index부터 num_images개를 사용
    "image_indices": None,
    "start_index": 0,
    "num_images": 2,

    # 원본 이미지 1장당 생성할 random variant 수
    "variants_per_image": 4,

    # 랜덤 선택 대상 case
    "random_case_pool": ["case1", "case2", "case3", "case4"],

    # 재현성
    "seed": 42,

    # True: 일부 variant에 색채/채도 변화까지 랜덤 추가
    # False: Illumination 기반 명암 변화만 생성
    "enable_color_transforms": False,

    # True일 때 색채 transform을 실제로 붙일 확률
    "color_transform_probability": 0.50,

    # None이면 OUTPUT_ROOT / "albumentations_random_results"
    "output_root": None,
}


try:
    from ad.data.dataloader import MVTecCategory
except Exception:
    from dataloader import MVTecCategory

try:
    from ad.mvtec_variable import ALL_OBJECTS
except Exception:
    from mvtec_variable import ALL_OBJECTS

try:
    from ad.paths import OUTPUT_ROOT, padded_dir
except Exception:
    from paths import OUTPUT_ROOT, padded_dir


VALID_CASES = ("case1", "case2", "case3", "case4")


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def narrow_range(value: float, eps: float, lo: float, hi: float) -> tuple[float, float]:
    """Albumentations 범위 인자에 거의 고정된 값을 넣기 위한 좁은 범위."""
    a = clamp(value - eps, lo, hi)
    b = clamp(value + eps, lo, hi)
    if a >= b:
        if b < hi:
            b = min(hi, a + eps)
        else:
            a = max(lo, b - eps)
    return (a, b)


def require_api() -> None:
    needed = ("Illumination", "HueSaturationValue", "RGBShift", "PlanckianJitter")
    missing = [name for name in needed if not hasattr(A, name)]
    if missing:
        raise RuntimeError(
            f"필요한 Albumentations transform이 없습니다: {missing}\n"
            f"설치 버전={getattr(A, '__version__', 'unknown')}"
        )


def validate_config() -> None:
    if CONFIG["category"] not in ALL_OBJECTS:
        raise ValueError(
            f"지원하지 않는 category={CONFIG['category']!r}; 가능한 값={ALL_OBJECTS}"
        )

    if CONFIG["image_indices"] is not None:
        values = CONFIG["image_indices"]
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError("image_indices는 None 또는 비어 있지 않은 list/tuple이어야 합니다.")
        if any((not isinstance(i, int) or i < 0) for i in values):
            raise ValueError("image_indices 값은 모두 0 이상의 정수여야 합니다.")
    else:
        if not isinstance(CONFIG["start_index"], int) or CONFIG["start_index"] < 0:
            raise ValueError("start_index는 0 이상의 정수여야 합니다.")
        if not isinstance(CONFIG["num_images"], int) or CONFIG["num_images"] <= 0:
            raise ValueError("num_images는 1 이상의 정수여야 합니다.")

    if not isinstance(CONFIG["variants_per_image"], int) or CONFIG["variants_per_image"] <= 0:
        raise ValueError("variants_per_image는 1 이상의 정수여야 합니다.")

    pool = CONFIG["random_case_pool"]
    if not isinstance(pool, (list, tuple)) or not pool:
        raise ValueError("random_case_pool은 비어 있지 않은 list/tuple이어야 합니다.")
    invalid = [x for x in pool if x not in VALID_CASES]
    if invalid:
        raise ValueError(f"지원하지 않는 case가 있습니다: {invalid}")

    if not isinstance(CONFIG["enable_color_transforms"], bool):
        raise ValueError("enable_color_transforms는 True/False여야 합니다.")

    p = CONFIG["color_transform_probability"]
    if not (0.0 <= p <= 1.0):
        raise ValueError("color_transform_probability는 0~1 사이여야 합니다.")


def collect_good_paths() -> list[Path]:
    dataset = MVTecCategory(
        CONFIG["category"],
        split=CONFIG["split"],
        root=padded_dir,
    )
    paths = [Path(p) for p in dataset.image_paths if Path(p).parent.name == "good"]

    if not paths:
        raise FileNotFoundError(
            f"{CONFIG['category']=}, {CONFIG['split']=} 에서 good 이미지를 찾지 못했습니다."
        )
    return paths


def resolve_indices(paths: list[Path]) -> list[int]:
    if CONFIG["image_indices"] is not None:
        indices = list(CONFIG["image_indices"])
    else:
        start = CONFIG["start_index"]
        indices = list(range(start, start + CONFIG["num_images"]))

    invalid = [i for i in indices if not (0 <= i < len(paths))]
    if invalid:
        raise IndexError(
            f"이미지 인덱스 범위 오류: {invalid}; good 이미지 수={len(paths)}"
        )
    return indices


def make_output_dir() -> Path:
    base = (
        Path(CONFIG["output_root"])
        if CONFIG["output_root"] is not None
        else OUTPUT_ROOT / "albumentations_random_results"
    )

    if base.exists() and base.is_symlink():
        raise RuntimeError(f"output root가 symbolic link입니다: {base}")

    base.mkdir(parents=True, exist_ok=True)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = base / f"{timestamp}_Alb_random"

    counter = 1
    while out.exists() or out.is_symlink():
        out = base / f"{timestamp}_Alb_random_{counter:02d}"
        counter += 1

    out.mkdir(parents=False, exist_ok=False)
    (out / "sources").mkdir(exist_ok=False)
    for case_name in VALID_CASES:
        (out / case_name).mkdir(exist_ok=False)

    return out


def sample_color_transform(rng: random.Random):
    """
    enable_color_transforms=True일 때만 사용.
    하나의 random color transform만 선택해 조명 효과와 색채 효과를 구분하기 쉽게 한다.
    """
    if not CONFIG["enable_color_transforms"]:
        return [], {"enabled": False}

    if rng.random() > CONFIG["color_transform_probability"]:
        return [], {"enabled": True, "applied": False}

    color_kind = rng.choice(["hsv", "rgb", "warm", "cool"])

    if color_kind == "hsv":
        hue = rng.uniform(-25.0, 25.0)
        sat = rng.uniform(-50.0, 80.0)
        val = rng.uniform(-15.0, 15.0)
        transform = A.HueSaturationValue(
            hue_shift_range=narrow_range(hue, 0.1, -180.0, 180.0),
            sat_shift_range=narrow_range(sat, 0.1, -255.0, 255.0),
            val_shift_range=narrow_range(val, 0.1, -255.0, 255.0),
            p=1.0,
        )
        meta = {"enabled": True, "applied": True, "kind": "hsv",
                "hue": hue, "sat": sat, "val": val}
        return [transform], meta

    if color_kind == "rgb":
        r = rng.uniform(-35.0, 35.0)
        g = rng.uniform(-35.0, 35.0)
        b = rng.uniform(-35.0, 35.0)
        transform = A.RGBShift(
            r_shift_range=narrow_range(r, 0.1, -255.0, 255.0),
            g_shift_range=narrow_range(g, 0.1, -255.0, 255.0),
            b_shift_range=narrow_range(b, 0.1, -255.0, 255.0),
            p=1.0,
        )
        meta = {"enabled": True, "applied": True, "kind": "rgb",
                "r": r, "g": g, "b": b}
        return [transform], meta

    if color_kind == "warm":
        transform = A.PlanckianJitter(
            mode="blackbody",
            temperature_range=(3000, 6000),
            sampling_method="uniform",
            p=1.0,
        )
        return [transform], {
            "enabled": True, "applied": True, "kind": "warm_planckian",
            "temperature_range": [3000, 6000],
        }

    transform = A.PlanckianJitter(
        mode="blackbody",
        temperature_range=(6000, 15000),
        sampling_method="uniform",
        p=1.0,
    )
    return [transform], {
        "enabled": True, "applied": True, "kind": "cool_planckian",
        "temperature_range": [6000, 15000],
    }


def build_random_case1(rng: random.Random, compose_seed: int):
    """랜덤 directional brighten."""
    angle = rng.uniform(0.0, 360.0)
    intensity = rng.uniform(0.10, 0.20)
    repeats = rng.randint(1, 2)

    illumination = [
        A.Illumination(
            mode="linear",
            intensity_range=narrow_range(intensity, 0.0005, 0.01, 0.20),
            effect_type="brighten",
            angle_range=narrow_range(angle, 0.25, 0.0, 360.0),
            p=1.0,
        )
        for _ in range(repeats)
    ]

    color, color_meta = sample_color_transform(rng)
    transform = A.Compose(
        illumination + color,
        seed=compose_seed,
        save_applied_params=True,
    )
    meta = {
        "case": "case1",
        "angle_deg": angle,
        "intensity_per_pass": intensity,
        "repeats": repeats,
        "color": color_meta,
    }
    return transform, meta


def build_random_case2(rng: random.Random, compose_seed: int):
    """랜덤 directional darken."""
    angle = rng.uniform(0.0, 360.0)
    intensity = rng.uniform(0.11, 0.20)
    repeats = rng.randint(2, 3)

    illumination = [
        A.Illumination(
            mode="linear",
            intensity_range=narrow_range(intensity, 0.0005, 0.01, 0.20),
            effect_type="darken",
            angle_range=narrow_range(angle, 0.25, 0.0, 360.0),
            p=1.0,
        )
        for _ in range(repeats)
    ]

    color, color_meta = sample_color_transform(rng)
    transform = A.Compose(
        illumination + color,
        seed=compose_seed,
        save_applied_params=True,
    )
    meta = {
        "case": "case2",
        "angle_deg": angle,
        "intensity_per_pass": intensity,
        "repeats": repeats,
        "color": color_meta,
    }
    return transform, meta


def build_random_case3(rng: random.Random, compose_seed: int):
    """
    넓은 bright/dark 영역을 반대쪽에 배치.
    위치 자체를 랜덤화하되 서로 어느 정도 떨어지도록 만든다.
    """
    dark_x = rng.uniform(0.60, 0.90)
    dark_y = rng.uniform(0.10, 0.40)

    # dark와 반대쪽을 기본 bright 중심으로 두고 약간 흔든다.
    bright_x = clamp(1.0 - dark_x + rng.uniform(-0.08, 0.08), 0.10, 0.90)
    bright_y = clamp(1.0 - dark_y + rng.uniform(-0.08, 0.08), 0.10, 0.90)

    dark_sigma = rng.uniform(0.55, 0.95)
    bright_sigma = rng.uniform(0.55, 0.95)
    dark_intensity = rng.uniform(0.14, 0.20)
    bright_intensity = rng.uniform(0.12, 0.20)
    dark_repeats = rng.randint(2, 3)
    bright_repeats = rng.randint(1, 2)

    dark = A.Illumination(
        mode="gaussian",
        num_spots_range=(1, 1),
        gaussian_spots=((dark_x, dark_y, dark_sigma, -dark_intensity),),
        p=1.0,
    )
    bright = A.Illumination(
        mode="gaussian",
        num_spots_range=(1, 1),
        gaussian_spots=((bright_x, bright_y, bright_sigma, bright_intensity),),
        p=1.0,
    )

    illumination = [dark] * dark_repeats + [bright] * bright_repeats
    color, color_meta = sample_color_transform(rng)

    transform = A.Compose(
        illumination + color,
        seed=compose_seed,
        save_applied_params=True,
    )
    meta = {
        "case": "case3",
        "dark": {
            "center": [dark_x, dark_y],
            "sigma": dark_sigma,
            "intensity": -dark_intensity,
            "repeats": dark_repeats,
        },
        "bright": {
            "center": [bright_x, bright_y],
            "sigma": bright_sigma,
            "intensity": bright_intensity,
            "repeats": bright_repeats,
        },
        "color": color_meta,
    }
    return transform, meta


def build_random_case4(rng: random.Random, compose_seed: int):
    """2~5개의 local bright/dark Gaussian spot을 랜덤 생성."""
    num_spots = rng.randint(2, 5)
    spots = []

    for _ in range(num_spots):
        x = rng.uniform(0.10, 0.90)
        y = rng.uniform(0.10, 0.90)
        sigma = rng.uniform(0.20, 0.40)
        magnitude = rng.uniform(0.10, 0.20)
        sign = rng.choice([-1.0, 1.0])
        spots.append((x, y, sigma, sign * magnitude))

    repeats = rng.randint(1, 3)

    multi = A.Illumination(
        mode="gaussian",
        num_spots_range=(num_spots, num_spots),
        gaussian_spots=tuple(spots),
        p=1.0,
    )

    illumination = [multi] * repeats
    color, color_meta = sample_color_transform(rng)

    transform = A.Compose(
        illumination + color,
        seed=compose_seed,
        save_applied_params=True,
    )
    meta = {
        "case": "case4",
        "num_spots": num_spots,
        "spots": [list(s) for s in spots],
        "repeats": repeats,
        "color": color_meta,
    }
    return transform, meta


RANDOM_BUILDERS = {
    "case1": build_random_case1,
    "case2": build_random_case2,
    "case3": build_random_case3,
    "case4": build_random_case4,
}


def json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def main() -> None:
    validate_config()
    require_api()

    paths = collect_good_paths()
    indices = resolve_indices(paths)
    output_dir = make_output_dir()

    rng = random.Random(CONFIG["seed"])
    records = []

    print("=== Albumentations Random Lighting Demo ===")
    print(f"category                 : {CONFIG['category']}")
    print(f"selected source images   : {len(indices)}")
    print(f"variants per image       : {CONFIG['variants_per_image']}")
    print(f"random case pool         : {CONFIG['random_case_pool']}")
    print(f"enable color transforms  : {CONFIG['enable_color_transforms']}")
    print(f"seed                     : {CONFIG['seed']}")

    for image_index in indices:
        source_path = paths[image_index]
        image = np.asarray(Image.open(source_path).convert("RGB"), dtype=np.uint8)

        source_copy = (
            output_dir / "sources" /
            f"source_{CONFIG['category']}_idx{image_index:03d}_{source_path.name}"
        )
        shutil.copy2(source_path, source_copy)

        for variant_no in range(CONFIG["variants_per_image"]):
            case_name = rng.choice(CONFIG["random_case_pool"])

            # variant별 독립 Compose seed
            compose_seed = rng.randrange(0, 2**31 - 1)

            transform, sampled = RANDOM_BUILDERS[case_name](rng, compose_seed)
            result = transform(image=image)
            augmented = result["image"]

            output_path = (
                output_dir / case_name /
                f"{CONFIG['category']}_idx{image_index:03d}_"
                f"v{variant_no + 1:02d}_{case_name}.png"
            )
            Image.fromarray(augmented).save(output_path)

            record = {
                "image_index": image_index,
                "variant_no": variant_no + 1,
                "case": case_name,
                "source_path": str(source_path),
                "source_copy": str(source_copy),
                "output_path": str(output_path),
                "compose_seed": compose_seed,
                "sampled_parameters": sampled,
                "applied_transforms": json_safe(result.get("applied_transforms")),
            }
            records.append(record)

            print(
                f"[저장] idx={image_index:03d} "
                f"variant={variant_no + 1:02d} "
                f"case={case_name} -> {output_path.name}"
            )

    metadata = {
        "albumentations_version": getattr(A, "__version__", "unknown"),
        "config": json_safe(CONFIG),
        "selected_indices": indices,
        "run_folder": str(output_dir),
        "symbolic_links_created": False,
        "num_source_images": len(indices),
        "num_generated_images": len(records),
        "records": records,
    }

    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[완료] {output_dir}")
    print(
        f"[요약] 원본 {len(indices)}장 × "
        f"variant {CONFIG['variants_per_image']}개 = "
        f"생성 {len(records)}장"
    )


if __name__ == "__main__":
    main()
