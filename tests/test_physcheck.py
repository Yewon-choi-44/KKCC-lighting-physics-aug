import numpy as np

from physcheck import (
    coverage,
    linearize,
    srgb_to_linear,
    superposition_residual,
    texture_leak_score,
    valid_mask,
)
from physcheck.radiometry import linear_to_srgb


def _scene(seed=0, n=128):
    rng = np.random.default_rng(seed)
    albedo = 0.3 + 0.5 * rng.random((n, n)).astype(np.float32)  # 무늬(반사율)
    y, x = np.mgrid[0:n, 0:n] / n
    shade_a = (0.3 + 0.7 * x).astype(np.float32)  # 왼→오 밝아짐
    shade_b = (0.3 + 0.7 * (1 - y)).astype(np.float32)  # 위→아래 어두워짐
    return albedo, shade_a, shade_b


def test_srgb_roundtrip():
    v = np.linspace(0, 1, 101, dtype=np.float32)
    assert np.allclose(linear_to_srgb(srgb_to_linear(v)), v, atol=1e-5)


def test_linearize_uint8_range():
    img = np.array([[0, 128, 255]], dtype=np.uint8)
    lin = linearize(img)
    assert lin.min() == 0.0 and abs(lin.max() - 1.0) < 1e-6


def test_valid_mask_excludes_dark_and_saturated():
    a = np.array([[0, 100, 255]], dtype=np.uint8)
    b = np.array([[100, 100, 100]], dtype=np.uint8)
    m = valid_mask(a, b)
    assert m.tolist() == [[False, True, False]]
    assert abs(coverage(m) - 1 / 3) < 1e-9


def test_relighting_only_has_low_texture_leak():
    albedo, s_a, s_b = _scene()
    src, gen = albedo * s_a, albedo * s_b  # 조명만 바뀜
    mask = np.ones_like(src, dtype=bool)
    assert abs(texture_leak_score(src, gen, mask)) < 0.1


def test_material_change_has_high_texture_leak():
    albedo, s_a, _ = _scene()
    src = albedo * s_a
    gen = np.full_like(albedo, 0.55) * s_a  # 무늬가 사라짐(재질 변화), 조명 동일
    mask = np.ones_like(src, dtype=bool)
    assert texture_leak_score(src, gen, mask) > 0.5


def test_superposition_exact_for_physical_light():
    albedo, s_a, s_b = _scene()
    i_a, i_b, i_ab = albedo * s_a, albedo * s_b, albedo * (s_a + s_b)
    mask = np.ones_like(i_a, dtype=bool)
    assert superposition_residual(i_a, i_b, i_ab, mask) < 1e-6


def test_superposition_detects_nonlinear_generator():
    albedo, s_a, s_b = _scene()
    i_a, i_b = albedo * s_a, albedo * s_b
    i_ab = np.sqrt(albedo * (s_a + s_b))  # 물리와 다른 결합
    mask = np.ones_like(i_a, dtype=bool)
    assert superposition_residual(i_a, i_b, i_ab, mask) > 0.1
