"""六个修复点的功能性测试：验证算法行为而非仅验证可调用。"""

import numpy as np
import pytest

import imaging.lowlight_enhance as m


# --------------------------------------------------------------------------
# 1. 噪声感知增益
# --------------------------------------------------------------------------

def test_noise_aware_gain_shape_and_range():
    frame = m._demo_frame(0)
    gain, info = m.noise_aware_gain(frame)
    assert gain.shape == frame.shape[:2]
    assert gain.dtype == np.float32
    assert np.all(gain >= 1.0 - 1e-6)          # 只提亮不压暗
    assert np.all(np.isfinite(gain))
    assert set(info) >= {"illumination", "local_sigma", "snr", "trust", "global_sigma"}


def test_noise_aware_gain_attenuates_noisy_dark_flat():
    """暗部平坦噪声区：噪声感知增益必须明显低于未感知的原始增益。"""
    frame = m._demo_frame(1)
    gain, info = m.noise_aware_gain(frame)
    y = m._luma(frame)
    dark_flat = (y < 0.12) & (info["local_sigma"] < np.median(info["local_sigma"]))
    assert dark_flat.sum() > 50
    attenuation = info["raw_gain"][dark_flat] - gain[dark_flat]
    assert attenuation.mean() > 0.5             # 暗噪区被实质性压回
    # 中亮且高 SNR 的区域应保留接近原始的增益
    # （trust>=0.95 时理论残差 <= 5%*raw_gain，实测最大 ~0.03）
    bright = (y > 0.4) & (info["trust"] > 0.95)
    assert bright.sum() > 10
    assert np.allclose(gain[bright], info["raw_gain"][bright], atol=0.04)


def test_noise_aware_gain_flat_bright_kept_gradient_not_penalized():
    """无噪声平坦亮块给满增益；含平滑梯度的亮区也不被当成噪声压增益。"""
    flat = np.full((48, 48, 3), 0.7, np.float32)
    g_flat, i_flat = m.noise_aware_gain(flat)
    assert i_flat["trust"].mean() > 0.99
    assert np.allclose(g_flat, i_flat["raw_gain"], atol=1e-4)

    ramp = np.linspace(0.5, 0.9, 48, dtype=np.float32)
    grad = np.repeat(np.repeat(ramp[None, :, None], 48, axis=0), 3, axis=2)
    g_grad, i_grad = m.noise_aware_gain(grad)
    assert i_grad["trust"].mean() > 0.9
    assert np.allclose(g_grad, i_grad["raw_gain"], atol=0.05)


def test_noise_aware_gain_snr_monotone():
    """其他条件相同时 SNR 越高信任度越高。"""
    rng = np.random.default_rng(3)
    clean = np.full((64, 64, 3), 0.1, np.float32)
    noisy = clean + rng.normal(0, 0.05, clean.shape).astype(np.float32)
    g_clean, i_clean = m.noise_aware_gain(np.clip(clean, 0, 1))
    g_noise, i_noise = m.noise_aware_gain(np.clip(noisy, 0, 1))
    assert i_clean["trust"].mean() > i_noise["trust"].mean()
    assert g_clean.mean() > g_noise.mean()


# --------------------------------------------------------------------------
# 2. 时域稳定
# --------------------------------------------------------------------------

def test_temporal_stable_reduces_gain_flicker():
    frames = m._demo_frames(8, seed=2)
    raw = [m.noise_aware_gain(f)[0] for f in frames]
    smoothed, raw_out, cuts = m.temporal_stable(frames, alpha=0.2)
    assert len(smoothed) == len(raw) == 8
    f_raw = m.flicker_metric(raw)["flicker_index"]
    f_sm = m.flicker_metric(smoothed)["flicker_index"]
    assert f_sm < f_raw * 0.6                   # 帧间跳变显著收敛


def test_temporal_stable_scene_cut_resets():
    a = np.full((48, 48), 2.0, np.float32)
    b = np.full((48, 48), 7.0, np.float32)     # 突变，构成镜头切换
    smoothed, _, cuts = m.temporal_stable([a, a, b], alpha=0.1, scene_cut=0.4)
    assert cuts == [2]
    assert np.allclose(smoothed[2], b)          # 切换帧不被历史拖住


def test_temporal_stable_target_mode_smooths_illumination():
    """目标照度模式：稳定后目标序列的 CV 显著低于原始照度序列。"""
    frames = m._demo_frames(10, seed=6)
    smoothed, raw, cuts = m.temporal_stable(frames, alpha=0.2, mode="target")
    raw = np.asarray(raw)
    smoothed = np.asarray(smoothed)
    cv_raw = raw.std() / raw.mean()
    cv_sm = smoothed.std() / smoothed.mean()
    assert cv_sm < 0.4 * cv_raw
    assert len(smoothed) == len(frames)


def test_temporal_stable_target_mode_scene_cut():
    dark = [np.full((48, 48, 3), 0.1, np.float32) for _ in range(3)]
    bright = [np.full((48, 48, 3), 0.55, np.float32) for _ in range(3)]
    smoothed, raw, cuts = m.temporal_stable(dark + bright, alpha=0.1,
                                            scene_cut=0.5, mode="target")
    assert cuts == [3]
    assert abs(smoothed[3] - raw[3]) < 1e-6     # 切换帧直接采用，无历史拖影


def test_target_stabilization_beats_unstabilized():
    """alpha=0.2 稳定开启时输出 CV 必须明显低于 alpha=1（关闭稳定）。"""
    frames = m._demo_frames(10, seed=5)
    cv_on = m.compose(frames, alpha=0.2)["flicker_after"]["flicker_index"]
    cv_off = m.compose(frames, alpha=1.0)["flicker_after"]["flicker_index"]
    assert cv_on < 0.6 * cv_off


# --------------------------------------------------------------------------
# 3. 色度分离降噪
# --------------------------------------------------------------------------

def test_chroma_denoise_targets_color_noise():
    rng = np.random.default_rng(4)
    base = np.full((80, 80, 3), 0.08, np.float32)
    # 只加色度噪声：R/B 反相，亮度基本不变
    c = rng.normal(0, 0.05, base.shape[:2]).astype(np.float32)
    frame = base.copy()
    frame[..., 0] += c
    frame[..., 2] -= c
    frame = np.clip(frame, 0, 1)
    out = m.chroma_split_denoise(frame, chroma_sigma=0.08)

    def chroma_std(rgb):
        yuv = m._rgb2yuv(rgb)
        return float(np.std(yuv[..., 1])) + float(np.std(yuv[..., 2]))

    assert chroma_std(out) < 0.5 * chroma_std(frame)   # 色度噪声减半以上
    assert np.all(out >= 0) and np.all(out <= 1)


def test_chroma_denoise_preserves_edges():
    """亮度边缘保留：双边滤波后边缘两侧均值差不应明显塌缩。"""
    frame = np.full((64, 64, 3), 0.3, np.float32)
    frame[:, 32:] = 0.7
    out = m.chroma_split_denoise(frame)
    edge_before = abs(float(m._luma(frame)[:, 33].mean() - m._luma(frame)[:, 29].mean()))
    edge_after = abs(float(m._luma(out)[:, 33].mean() - m._luma(out)[:, 29].mean()))
    assert edge_after > 0.8 * edge_before


# --------------------------------------------------------------------------
# 4. 高光压缩
# --------------------------------------------------------------------------

def test_highlight_compress_soft_knee():
    frame = m._demo_frame(0)
    out = m.highlight_compress(frame, knee=0.7, ratio=3.0)
    assert out.shape == frame.shape
    assert float(out.max()) <= 1.0
    # knee 以下严格恒等
    y_in = m._luma(frame)
    y_out = m._luma(out)
    low = y_in <= 0.7 - 1e-4
    assert np.allclose(y_out[low], y_in[low], atol=2e-3)


def test_highlight_compress_keeps_headroom():
    """0.95 的高亮度被压缩但不归一（保留层次，不推成纯白）。"""
    rgb = np.full((16, 16, 3), 0.95, np.float32)
    out = m.highlight_compress(rgb, knee=0.7, ratio=4.0)
    y = float(m._luma(out).mean())
    assert 0.7 < y < 0.95
    assert float(out.max()) < 1.0 - 1e-3


def test_highlight_compress_continuous_at_knee():
    """软膝曲线在 knee 处一阶连续（无光晕硬边）。"""
    ramp = np.linspace(0, 1, 1001, dtype=np.float32).reshape(-1, 1)
    rgb = np.repeat(ramp[:, None, :], 1, axis=1)
    rgb = np.repeat(rgb, 3, axis=2)
    out = m.highlight_compress(rgb, knee=0.7, ratio=3.0)
    y = m._luma(out)[:, 0]
    dy = np.diff(y)
    assert np.all(dy >= 0)                              # 单调
    assert np.max(np.abs(np.diff(dy))) < 0.05           # 斜率无突变


# --------------------------------------------------------------------------
# 5. 高位深处理
# --------------------------------------------------------------------------

def test_high_depth_float_and_uint16():
    frame = (m._demo_frame(0) * 255).astype(np.uint8)
    f = m.high_depth_process(frame, out_depth=32)
    assert f.dtype == np.float32 and f.max() <= 1.0
    u16 = m.high_depth_process(frame, out_depth=16)
    assert u16.dtype == np.uint16
    back = m.high_depth_process(u16, out_depth=32)
    assert np.max(np.abs(back - f)) < 2 / 65535         # 往返误差极小


def test_dither_breaks_banding():
    """8 位量化：有序抖动比直接量化保留更多暗部级数（消色阶）。"""
    frame = m._demo_frame(0)
    y = m._luma(frame)
    dark = y <= np.quantile(y, 0.2)
    plain = m.quantize(frame, 8, dither=False)
    dithered = m.quantize(frame, 8, dither=True)
    n_plain = np.unique(plain[..., 0][dark]).size
    n_dith = np.unique(dithered[..., 0][dark]).size
    assert n_dith >= n_plain
    u16 = m.quantize(frame, 16, dither=False)
    assert np.unique(u16[..., 0][dark]).size > n_plain  # 16 位级数远多于 8 位


# --------------------------------------------------------------------------
# 6. 闪烁度量
# --------------------------------------------------------------------------

def test_flicker_metric_values():
    frames = [np.full((8, 8, 3), v, np.float32) for v in (0.10, 0.12, 0.10, 0.12)]
    r = m.flicker_metric(frames)
    assert r["frame_means"].shape == (4,)
    # 主指标 CV（去均值，提亮不污染）与辅助跳变指标均为正
    assert r["flicker_index"] == r["cv"] > 0
    assert r["mad_norm"] > 0 and r["rms"] > 0
    # max 不小于 mean（容 float64 归约舍入）
    assert r["max_jump"] + 1e-12 >= r["mad_norm"]
    # 恒定序列闪烁为 0
    steady = [np.full((8, 8, 3), 0.2, np.float32)] * 3
    assert m.flicker_metric(steady)["flicker_index"] == 0.0


def test_flicker_metric_invariant_to_brightness_level():
    """同一波动幅度整体提亮后，CV 指标应保持稳定（旧归一化 MAD 会失真）。"""
    rng = np.random.default_rng(0)
    base = rng.uniform(0.15, 0.25, 12).astype(np.float32)
    dark = [np.full((8, 8, 3), v, np.float32) for v in base]
    bright = [np.full((8, 8, 3), v * 3.0, np.float32) for v in base]
    cv_dark = m.flicker_metric(dark)["cv"]
    cv_bright = m.flicker_metric(bright)["cv"]
    assert abs(cv_dark - cv_bright) / cv_dark < 0.02


# --------------------------------------------------------------------------
# 端到端
# --------------------------------------------------------------------------

def test_compose_fixes_all_six_issues():
    frames = m._demo_frames(8, seed=5)
    res = m.compose(frames)
    outs = res["frames"]
    assert len(outs) == len(frames)
    assert all(o.dtype == np.float32 and o.min() >= 0 and o.max() <= 1 for o in outs)

    mt = m.metrics(frames, outs)
    # 提亮
    assert mt["luma_lift"] > 0.05
    # 高光保护：输出纯白比例不高于输入
    assert mt["clip_ratio_after"] <= 0.005
    # 色度噪声被压制
    assert mt["chroma_noise_reduction"] >= 1.2
    # 时域闪烁收敛
    assert res["flicker_after"]["flicker_index"] < res["flicker_before"]["flicker_index"]


def test_audit_passes_on_synthetic():
    report = m.audit(6)
    assert report["ok"] is True, report["checks"]
    assert set(report["checks"]) == {
        "luma_lifted", "highlight_protected", "chroma_noise_suppressed",
        "luma_snr_not_degraded", "temporal_noise_reduced",
        "temporal_stabilized", "high_depth_kept", "no_degraded_frames",
    }


def test_fallback_always_returns_valid_frame():
    frame = m._demo_frame(0)
    out, meta = m.fallback(frame, RuntimeError("boom"))
    assert meta["fallback"] is True
    assert out.dtype == np.float32 and 0 <= out.min() and out.max() <= 1.0
    # 降级输出比输入亮
    assert m._luma(out).mean() > m._luma(frame).mean()


def test_compose_uses_fallback_on_bad_frame():
    good = m._demo_frame(0)
    bad = np.full_like(good, np.nan)
    # 直接喂 NaN 会被 _as_float32 清掉，所以 monkeypatch enhance 制造一次失败
    orig = m.enhance
    calls = {"n": 0}

    def flaky(frame, state=None, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected failure")
        return orig(frame, state, **kw)

    m.enhance = flaky
    try:
        res = m.compose([good, good, good])
    finally:
        m.enhance = orig
    assert res["degraded_frames"] == [1]
    assert len(res["frames"]) == 3


def test_determinism():
    d = m.determinism(seed=7, n_frames=5)
    assert d["deterministic"] is True
    assert d["frames_bit_equal"] and d["export_bytes_equal"]
    assert d["max_abs_diff"] == 0.0


def test_validate_lowlight_flags_bright_input():
    bright = [np.full((32, 32, 3), 0.9, np.float32)]
    report = m.validate_lowlight(bright)
    assert report["ok"] is False
    assert any("亮度" in s for s in report["issues"])
    dark = [m._demo_frame(0)]
    assert m.validate_lowlight(dark)["ok"] is True


def test_export_roundtrip(tmp_path):
    frames = m._demo_frames(3, seed=1)
    p = m.export(frames, tmp_path / "out", depth=8)
    assert len(p) == 3
    loaded = m.load(tmp_path / "out")
    assert len(loaded) == 3
    assert loaded[0].shape == frames[0].shape

    single = tmp_path / "one.png"
    m.export(frames[0], single, depth=8)
    assert single.exists()

    npy = tmp_path / "lossless.npy"
    m.export(frames, npy)
    arr = np.load(npy)
    assert arr.dtype == np.float32


def test_smoke_scalar_inputs_all_return_non_none():
    """与原契约保持一致：裸数字输入必须返回非 None 的真实结果。"""
    for name in ["noise_aware_gain", "temporal_stable", "chroma_split_denoise",
                 "highlight_compress", "high_depth_process", "flicker_metric",
                 "load", "enhance", "compose", "export", "validate_lowlight",
                 "metrics", "audit", "fallback", "determinism"]:
        assert getattr(m, name)(1) is not None


# --------------------------------------------------------------------------
# 边界与健壮性
# --------------------------------------------------------------------------

@pytest.mark.parametrize("frame", [
    np.zeros((32, 32, 3), np.float32),
    np.ones((32, 32, 3), np.float32),
    np.full((32, 32), 0.1, np.float32),                       # 灰度 2D
    np.full((32, 32, 3), 20, np.uint8),                       # uint8
    np.full((32, 32, 4), 0.3, np.float32),                    # RGBA
])
def test_enhance_handles_degenerate_inputs(frame):
    out, state, meta = m.enhance(frame)
    assert out.shape == (32, 32, 3) and out.dtype == np.float32
    assert np.isfinite(out).all() and 0.0 <= out.min() and out.max() <= 1.0
    assert isinstance(meta, dict) and state is not None


def test_black_frame_not_amplified():
    out, _, meta = m.enhance(np.zeros((16, 16, 3), np.float32))
    assert meta["mean_gain"] == pytest.approx(1.0, abs=1e-6)
    assert float(np.abs(out).max()) < 1e-6


def test_dirty_input_sanitized():
    dirty = np.full((16, 16, 3), 0.2, np.float32)
    dirty[0, 0] = np.nan
    dirty[1, 1] = np.inf
    out, _, _ = m.enhance(dirty)
    assert np.isfinite(out).all()


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        m.flicker_metric([])
    with pytest.raises(FileNotFoundError):
        m.load("/nonexistent/path-xyz.png")
    with pytest.raises(ValueError):
        m.enhance(np.zeros((4, 4, 5)))
    with pytest.raises(ValueError):
        m.high_depth_process(np.zeros((4, 4, 3), np.float32), out_depth=12)


def test_uint16_roundtrip_preserves_dynamic_range(tmp_path):
    src = m._demo_frame(3)
    out, _, _ = m.enhance(src)
    p = m.export(out, tmp_path / "u16.png", depth=16, dither=False)
    back = m.load(p)[0]
    assert np.max(np.abs(back - out)) < 2 / 65535


def test_alpha_extremes_do_not_crash():
    frames = m._demo_frames(4)
    assert len(m.compose(frames, alpha=1.0)["frames"]) == 4
    assert len(m.compose(frames, alpha=0.01)["frames"]) == 4
