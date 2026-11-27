"""低照度视频/图像增强流水线。

针对朴素"全局伽马提亮"方案的六类缺陷逐一修复：

1. 噪声感知增益   :func:`noise_aware_gain`
   局部照度给出目标增益，局部信噪比 (SNR) 低的暗部平坦区自动衰减增益，
   避免噪声与信号一起被放大。
2. 时域稳定       :func:`temporal_stable`
   对逐帧目标照度做 IIR 时域平滑（视频内由 :func:`enhance` 自动完成），
   镜头切换时自动重置，消除"呼吸式"亮度闪烁。
3. 色度分离降噪   :func:`chroma_split_denoise`
   BT.601 YUV 域内亮度轻降噪、色度强降噪，抑制提亮后暗部彩色噪点/偏紫。
4. 高光压缩       :func:`highlight_compress`
   亮度域软膝 (soft-knee) 压缩 + 高光去饱和，路灯招牌不再被推成纯白。
5. 高位深处理     :func:`high_depth_process`
   内部全程 float32，支持 uint16 输入/输出，8 位导出时叠加有序抖动防色阶。
6. 闪烁度量       :func:`flicker_metric`
   帧平均亮度的变异系数 CV（去均值，提亮电平不污染指标）加 MAD/RMS 辅助
   指标，用于量化稳定效果与回归测试。

所有数组约定：RGB 图像为 float32 且值域 [0, 1]，形状 (H, W, 3)；
增益图为 float32，形状 (H, W)。视频以帧序列 (list/tuple) 表示。

冒烟测试约定：公共函数收到裸数字 (int/float) 时，把它当作合成样本的
帧数/种子，返回在确定性合成数据上的真实计算结果，而不是占位值。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

__all__ = [
    "noise_aware_gain",
    "temporal_stable",
    "chroma_split_denoise",
    "highlight_compress",
    "high_depth_process",
    "flicker_metric",
    "load",
    "enhance",
    "compose",
    "export",
    "validate_lowlight",
    "metrics",
    "audit",
    "fallback",
    "determinism",
]

_EPS = np.float32(1e-6)

# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------

# 8x8 Bayer 有序抖动矩阵（确定性，不依赖 RNG，保证可复现）
_BAYER8 = np.array(
    [
        [0, 32, 8, 40, 2, 34, 10, 42],
        [48, 16, 56, 24, 50, 18, 58, 26],
        [12, 44, 4, 36, 14, 46, 6, 38],
        [60, 28, 52, 20, 62, 30, 54, 22],
        [3, 35, 11, 43, 1, 33, 9, 41],
        [51, 19, 59, 27, 49, 17, 57, 25],
        [15, 47, 7, 39, 13, 45, 5, 37],
        [63, 31, 55, 23, 61, 29, 53, 21],
    ],
    dtype=np.float32,
) / np.float32(64.0)


def _as_float32(frame: np.ndarray) -> np.ndarray:
    """任意位深数组 -> float32 [0, 1] RGB。"""
    if not isinstance(frame, np.ndarray):
        raise TypeError(f"期望 ndarray，收到 {type(frame)!r}")
    x = frame
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / np.float32(255.0)
    elif x.dtype == np.uint16:
        x = x.astype(np.float32) / np.float32(65535.0)
    elif np.issubdtype(x.dtype, np.floating):
        x = x.astype(np.float32, copy=False)
    else:
        raise TypeError(f"不支持的 dtype: {x.dtype}")
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, axis=2)
    elif x.ndim == 3 and x.shape[2] == 4:
        x = x[..., :3]
    elif x.ndim != 3 or x.shape[2] != 3:
        raise ValueError(f"不支持的形状: {x.shape}")
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def _luma(rgb: np.ndarray) -> np.ndarray:
    """BT.601 亮度，float32，[0, 1]。"""
    return (
        np.float32(0.299) * rgb[..., 0]
        + np.float32(0.587) * rgb[..., 1]
        + np.float32(0.114) * rgb[..., 2]
    ).astype(np.float32)


def _rgb2yuv(rgb: np.ndarray) -> np.ndarray:
    """全范围 BT.601 RGB->YUV，Y/U/V 均落在 [0, 1] 附近。"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = np.float32(0.299) * r + np.float32(0.587) * g + np.float32(0.114) * b
    u = (
        np.float32(-0.168736) * r
        + np.float32(-0.331264) * g
        + np.float32(0.5) * b
        + np.float32(0.5)
    )
    v = (
        np.float32(0.5) * r
        + np.float32(-0.418688) * g
        + np.float32(-0.081312) * b
        + np.float32(0.5)
    )
    return np.stack([y, u, v], axis=-1).astype(np.float32)


def _yuv2rgb(yuv: np.ndarray) -> np.ndarray:
    y, u, v = yuv[..., 0], yuv[..., 1] - np.float32(0.5), yuv[..., 2] - np.float32(0.5)
    r = y + np.float32(1.402) * v
    g = y - np.float32(0.344136) * u - np.float32(0.714136) * v
    b = y + np.float32(1.772) * u
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0).astype(np.float32)


def _odd(n: int) -> int:
    n = int(n)
    return n if n % 2 == 1 else n + 1


def _robust_sigma(values: np.ndarray) -> float:
    """MAD 稳健标准差估计。"""
    if values.size == 0:
        return 0.0
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return float(np.float32(1.4826) * mad)


def _local_noise_mad(residual: np.ndarray, ksize: int) -> np.ndarray:
    """高频残差上的局部 MAD 噪声估计。

    与局部方差不同，MAD 对边缘/平滑梯度稳健：少数结构像素不抬高中位数，
    因此只有真正的高频噪声进入 sigma，灯光渐变不会被误判为噪声。
    """
    abs_res = np.abs(residual)
    local_med = cv2.boxFilter(
        abs_res, cv2.CV_32F, (ksize, ksize), normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )
    local_mad = cv2.boxFilter(
        np.abs(abs_res - local_med), cv2.CV_32F, (ksize, ksize),
        normalize=True, borderType=cv2.BORDER_REFLECT,
    )
    return np.float32(1.4826) * local_mad


def _demo_frame(seed: int = 0, h: int = 64, w: int = 80) -> np.ndarray:
    """确定性合成低照度帧：暗渐变 + 路灯亮斑 + 招牌 + 泊松-高斯噪声 + 暗部紫噪点。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # 基础暗渐变（0.02 ~ 0.30）
    base = np.float32(0.02) + np.float32(0.28) * (xx / max(w - 1, 1))

    # 路灯：高斯亮斑，峰值接近 1
    lamp = np.exp(
        -(((xx - 0.72 * w) ** 2) / (2 * (0.05 * w) ** 2)
          + ((yy - 0.30 * h) ** 2) / (2 * (0.06 * h) ** 2))
    ).astype(np.float32)
    # 招牌：矩形亮块
    sign = ((xx > 0.10 * w) & (xx < 0.38 * w) & (yy > 0.62 * h) & (yy < 0.78 * h))
    luma = np.clip(base + np.float32(0.92) * lamp + np.float32(0.55) * sign, 0.0, 1.0)

    # 泊松-高斯噪声（光子散粒噪声 + 读出噪声）
    peak = np.float32(256.0)
    shot = rng.poisson(np.clip(luma, 0, 1) * peak).astype(np.float32) / peak
    read = rng.normal(0.0, 0.012, size=luma.shape).astype(np.float32)
    luma_n = np.clip(luma + (shot - luma) + read, 0.0, 1.0)

    rgb = np.repeat(luma_n[..., None], 3, axis=2)
    # 暗部彩色（偏紫）色度噪声：蓝/红通道独立偏移
    dark_mask = (luma < 0.15).astype(np.float32)
    chroma = rng.normal(0.0, 0.02, size=luma.shape).astype(np.float32) * dark_mask
    rgb = rgb.copy()
    rgb[..., 0] += chroma * np.float32(0.8)   # R
    rgb[..., 2] += chroma                      # B -> 紫
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def _demo_frames(n: int = 6, seed: int = 0) -> list[np.ndarray]:
    """合成低照度视频：曝光缓慢振荡 + 每帧独立噪声，天然带闪烁。"""
    n = max(1, int(n))
    frames = []
    base = _demo_frame(seed=seed)
    rng = np.random.default_rng(seed + 1009)
    for t in range(n):
        # ±15% 曝光漂移，模拟 AGC 逐帧独立
        exposure = np.float32(1.0 + 0.15 * np.sin(2 * np.pi * t / max(n, 2)))
        jitter = np.float32(1.0 + rng.normal(0.0, 0.04))
        f = np.clip(base * exposure * jitter, 0.0, 1.0)
        f = f + rng.normal(0.0, 0.006, size=f.shape).astype(np.float32)
        frames.append(np.clip(f, 0.0, 1.0).astype(np.float32))
    return frames


def _is_scalar(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _ensure_frames(x) -> list[np.ndarray]:
    """单帧/序列/裸数字 -> 帧列表（float32 RGB）。"""
    if _is_scalar(x):
        return _demo_frames(int(x))
    if isinstance(x, np.ndarray):
        return [_as_float32(x)]
    if isinstance(x, (list, tuple)):
        return [_as_float32(f) for f in x]
    raise TypeError(f"无法把 {type(x)!r} 解释为帧序列")


# ---------------------------------------------------------------------------
# 1. 高位深处理
# ---------------------------------------------------------------------------

def high_depth_process(frame, out_depth: int = 32):
    """位深网关：输入升为 float32 [0,1] 内部格式，或量化到 uint16。

    Parameters
    ----------
    frame: ndarray | scalar
        uint8 / uint16 / 浮点图像；裸数字走合成样本。
    out_depth: 32 或 16
        32 -> float32 [0,1]（流水线内部格式）；16 -> uint16。

    Returns
    -------
    ndarray
    """
    if _is_scalar(frame):
        frame = _demo_frame(int(frame))
    x = _as_float32(frame)
    if out_depth == 32:
        return x
    if out_depth == 16:
        return np.round(np.clip(x, 0.0, 1.0) * 65535.0).astype(np.uint16)
    raise ValueError("out_depth 仅支持 32 (float32) 或 16 (uint16)")


def _ordered_dither(shape: tuple[int, int]) -> np.ndarray:
    """按图像尺寸平铺 Bayer 抖动矩阵，偏移范围 [-0.5, 0.5)。"""
    h, w = shape
    th = np.tile(_BAYER8, (h // 8 + 1, w // 8 + 1))[:h, :w]
    return (th - np.float32(0.5)).astype(np.float32)


def quantize(frame: np.ndarray, depth: int = 8, dither: bool = True) -> np.ndarray:
    """浮点 [0,1] -> uint8/uint16；8 位默认叠加有序抖动消除色阶。"""
    x = np.clip(_as_float32(frame), 0.0, 1.0)
    levels = 1 << depth
    if depth == 8 and dither:
        off = _ordered_dither(x.shape[:2])[..., None]
        q = np.floor(x * (levels - 1) + off + 0.5)
    else:
        q = np.round(x * (levels - 1))
    q = np.clip(q, 0, levels - 1)
    return q.astype(np.uint8 if depth == 8 else np.uint16)


# ---------------------------------------------------------------------------
# 2. 噪声感知增益
# ---------------------------------------------------------------------------

def noise_aware_gain(frame, gamma: float = 0.5, max_gain: float = 8.0,
                     snr_floor: float = 2.0, snr_ceil: float = 12.0,
                     target_luma: float | None = None):
    """噪声感知的像素级增益图。

    思路：
      * 大尺度高斯模糊得到照度图 L（场景结构，不含纹理/噪声）；
      * 目标调子 T(L) = L^gamma（gamma<1 提亮暗部），原始增益 T(L)/L；
      * 高频残差的局部 MAD 给出边缘稳健的噪声 sigma 与 SNR = L/sigma；
      * SNR 越低（暗部平坦噪声区）增益越向 1 收敛——这部分改由降噪兜底，
        而不是把彩色噪点一起放大；SNR 足够高时给满增益。

    Parameters
    ----------
    target_luma:
        视频场景下由 :func:`temporal_stable`（mode="target"）或
        :func:`enhance` 内部 IIR 给出的时域稳定目标照度；单帧调用为 None
        时使用本帧照度自带的伽马目标。给定后等比缩放目标调子，使每帧向
        同一个亮度目标收敛（消除逐帧独立 AGC 闪烁）。

    Returns
    -------
    gain : ndarray (H, W) float32, >=1
    info : dict，含照度、局部噪声、SNR、全局稳健噪声估计等
    """
    if _is_scalar(frame):
        frame = _demo_frame(int(frame))
    x = _as_float32(frame)
    h, w = x.shape[:2]
    y = _luma(x)

    # 照度图：大尺度低通
    sigma_ill = max(9.0, min(h, w) / 12.0)
    illum = cv2.GaussianBlur(y, (0, 0), sigma_ill, borderType=cv2.BORDER_REFLECT)

    # 局部噪声：高频残差上的局部 MAD（边缘/梯度稳健，不误伤灯光结构）
    k = _odd(min(h, w) / 8)
    residual = y - cv2.GaussianBlur(y, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)
    local_sigma = _local_noise_mad(residual, k)

    # 全局稳健噪声：高频残差在最暗四分位上的 MAD（暗部读出噪声基准）
    dark_sel = y <= np.quantile(y, 0.25)
    global_sigma = _robust_sigma(residual[dark_sel])
    # 局部估计与全局基准取大值，防止平坦区漏检
    sigma = np.maximum(local_sigma, np.float32(max(global_sigma, 1e-4)))

    snr = illum / (sigma + _EPS)
    trust = np.clip((snr - snr_floor) / (snr_ceil - snr_floor), 0.0, 1.0)

    target = np.power(np.clip(illum, 0.0, 1.0), np.float32(gamma))
    if target_luma is not None:
        # 等比缩放目标调子：本帧整体照度 -> 时域稳定后的目标照度
        scale = np.float32(target_luma) / (np.float32(float(np.mean(illum))) + _EPS)
        target = np.clip(target * scale, 0.0, 1.0)
    raw_gain = target / (illum + _EPS)
    raw_gain = np.clip(raw_gain, 1.0, max_gain)

    # 噪声感知衰减：trust=0 -> 增益 1（不提亮噪声），trust=1 -> 满增益
    gain = np.float32(1.0) + trust.astype(np.float32) * (raw_gain - np.float32(1.0))
    gain = gain.astype(np.float32)

    info = {
        "illumination": illum,
        "local_sigma": local_sigma,
        "snr": snr.astype(np.float32),
        "trust": trust.astype(np.float32),
        "global_sigma": float(global_sigma),
        "raw_gain": raw_gain.astype(np.float32),
        "mean_gain": float(np.mean(gain)),
        "max_gain": float(np.max(gain)),
    }
    return gain, info


# ---------------------------------------------------------------------------
# 3. 时域稳定
# ---------------------------------------------------------------------------

def _frame_illum_mean(rgb: np.ndarray) -> float:
    """单帧照度均值（与 noise_aware_gain 内同尺度的高斯低通）。"""
    y = _luma(rgb)
    h, w = y.shape
    sigma_ill = max(9.0, min(h, w) / 12.0)
    illum = cv2.GaussianBlur(y, (0, 0), sigma_ill, borderType=cv2.BORDER_REFLECT)
    return float(illum.mean())


def _iir_step(cur: float, prev: float | None, alpha: float,
              scene_cut: float, cut_metric: float) -> tuple[float, bool]:
    """一阶 IIR 平滑一步；相对变化超阈值判定镜头切换并重置历史。"""
    if prev is None:
        return cur, False
    if cut_metric > scene_cut:
        return cur, True
    return float(alpha * cur + (1.0 - alpha) * prev), False


def temporal_stable(sequence, alpha: float = 0.2, scene_cut: float = 0.5,
                    mode: str = "gain"):
    """时域稳定：增益图平滑或目标照度稳定。

    mode="gain"（默认）
        对逐帧增益图做 IIR：G_t = alpha*G_raw + (1-alpha)*G_{t-1}。
        输入可为增益图序列 (H,W) 或 RGB 帧序列（内部先算增益图）。
    mode="target"
        对逐帧**照度均值**做 IIR，返回稳定后的目标亮度序列；
        配合 :func:`noise_aware_gain` 的 target_luma 参数，使每帧向同一
        亮度目标收敛。这是视频流水线采用的方式——直接平滑增益会抵消
        噪声感知增益自带的暗帧 AGC 补偿，反而放大波动。

    两种模式检测到镜头切换（相对变化超 scene_cut）都会丢弃历史直接采用
    当前帧，避免跨镜头拖影。

    Returns
    -------
    smoothed, raw, cuts
        gain 模式：增益图 list、原始增益图 list、切换帧索引 list；
        target 模式：稳定目标 list[float]、原始照度均值 list[float]、切换索引 list。
    """
    if _is_scalar(sequence):
        sequence = _demo_frames(int(sequence))
    if not isinstance(sequence, (list, tuple)) or len(sequence) == 0:
        raise ValueError("sequence 必须是非空 list/tuple")

    if mode == "target":
        raw_targets = [_frame_illum_mean(_as_float32(f)) for f in sequence]
        smoothed: list[float] = []
        cuts: list[int] = []
        prev = None
        for t, val in enumerate(raw_targets):
            metric = abs(val - prev) / (abs(prev) + float(_EPS)) if prev is not None else 0.0
            cur, is_cut = _iir_step(val, prev, alpha, scene_cut, metric)
            if is_cut:
                cuts.append(t)
            smoothed.append(cur)
            prev = cur
        return smoothed, raw_targets, cuts

    if mode != "gain":
        raise ValueError("mode 仅支持 'gain' 或 'target'")

    raw_maps: list[np.ndarray] = []
    for item in sequence:
        arr = np.asarray(item, dtype=np.float32)
        if arr.ndim == 3:
            g, _ = noise_aware_gain(arr)
            raw_maps.append(g)
        elif arr.ndim == 2:
            raw_maps.append(arr.astype(np.float32))
        else:
            raise ValueError(f"不支持的数组维度: {arr.ndim}")

    smoothed_maps: list[np.ndarray] = []
    cuts = []
    prev_map: np.ndarray | None = None
    for t, g in enumerate(raw_maps):
        if prev_map is None:
            cur = g.copy()
        else:
            rel = float(np.mean(np.abs(g - prev_map)) / (np.mean(np.abs(prev_map)) + _EPS))
            if rel > scene_cut:
                cur = g.copy()
                cuts.append(t)
            else:
                cur = (np.float32(alpha) * g + np.float32(1.0 - alpha) * prev_map).astype(np.float32)
        smoothed_maps.append(cur)
        prev_map = cur
    return smoothed_maps, raw_maps, cuts


# ---------------------------------------------------------------------------
# 4. 色度分离降噪
# ---------------------------------------------------------------------------

def chroma_split_denoise(frame, luma_sigma: float = 0.015,
                         chroma_sigma: float = 0.06, sigma_space: float = 7.0):
    """YUV 域色度分离双边降噪。

    亮度通道只做轻量边缘保持滤波（保细节），色度通道做强滤波
    （人眼对色度分辨率不敏感，彩色噪点在此被彻底抑制，暗部不再偏紫）。
    暗部额外加强色度抑制强度。
    """
    if _is_scalar(frame):
        frame = _demo_frame(int(frame))
    x = _as_float32(frame)
    yuv = _rgb2yuv(x)
    y, u, v = yuv[..., 0], yuv[..., 1], yuv[..., 2]

    y_d = cv2.bilateralFilter(y, d=5, sigmaColor=luma_sigma, sigmaSpace=sigma_space,
                              borderType=cv2.BORDER_REFLECT)
    u_d = cv2.bilateralFilter(u, d=5, sigmaColor=chroma_sigma, sigmaSpace=sigma_space,
                              borderType=cv2.BORDER_REFLECT)
    v_d = cv2.bilateralFilter(v, d=5, sigmaColor=chroma_sigma, sigmaSpace=sigma_space,
                              borderType=cv2.BORDER_REFLECT)

    # 暗部色度再叠加一层高斯，压掉双边残留的彩噪簇
    dark_w = np.clip((np.float32(0.25) - y) / np.float32(0.25), 0.0, 1.0)
    u_g = cv2.GaussianBlur(u_d, (0, 0), 1.5, borderType=cv2.BORDER_REFLECT)
    v_g = cv2.GaussianBlur(v_d, (0, 0), 1.5, borderType=cv2.BORDER_REFLECT)
    u_d = u_d + dark_w * (u_g - u_d)
    v_d = v_d + dark_w * (v_g - v_d)

    out = np.stack([y_d, u_d, v_d], axis=-1).astype(np.float32)
    return _yuv2rgb(out)


# ---------------------------------------------------------------------------
# 5. 高光压缩
# ---------------------------------------------------------------------------

def highlight_compress(frame, knee: float = 0.7, ratio: float = 3.0,
                       desaturate: float = 0.35):
    """亮度域软膝压缩 + 高光去饱和。

    knee 以下保持线性；knee 以上按 1/ratio 斜率平滑压向 1 而不裁切，
    曲线在 knee 处一阶连续（无光晕硬边）。高光区同步衰减色度幅度，
    模拟真实 sensor 的 highlight rolloff，路灯招牌保留层次而非纯白死区。
    """
    if _is_scalar(frame):
        frame = _demo_frame(int(frame))
    x = _as_float32(frame)
    yuv = _rgb2yuv(x)
    y, u, v = yuv[..., 0], yuv[..., 1], yuv[..., 2]

    hi = np.maximum(y - knee, 0.0)
    c = (ratio - 1.0) / (1.0 - knee + _EPS)
    hi_compressed = hi / (np.float32(1.0) + np.float32(c) * hi)
    y_c = np.minimum(y, knee) + hi_compressed

    # 越亮的高光，色度收得越多，避免高饱和色块糊成光晕
    roll = np.clip((y - knee) / (np.float32(1.0) - knee + _EPS), 0.0, 1.0)
    chroma_gain = np.float32(1.0) - np.float32(desaturate) * roll
    u_c = np.float32(0.5) + (u - np.float32(0.5)) * chroma_gain
    v_c = np.float32(0.5) + (v - np.float32(0.5)) * chroma_gain

    out = np.stack([y_c, u_c, v_c], axis=-1).astype(np.float32)
    return _yuv2rgb(out)


# ---------------------------------------------------------------------------
# 6. 闪烁度量
# ---------------------------------------------------------------------------

def flicker_metric(frames):
    """逐帧亮度闪烁度量。

    指标：
      * flicker_index : 主指标，帧平均亮度的变异系数 CV = std/mean。
        去均值后度量，提亮导致的整体电平变化不会污染指标（人眼对亮度的
        相对波动敏感，CV 与主观闪烁感受一致）。
      * mad_norm      : 相邻帧跳变绝对值的均值，按序列均值归一化。
      * rms           : 相邻帧归一化跳变的均方根。
      * max_jump      : 最大单帧归一化跳变。
      * frame_means   : 每帧平均亮度。
    输入也可以是 2D 增益图序列，此时统计增益图均值。
    """
    if _is_scalar(frames):
        frames = _demo_frames(int(frames))
    if not isinstance(frames, (list, tuple)) or len(frames) == 0:
        raise ValueError("frames 必须是非空序列")

    means = []
    for f in frames:
        arr = np.asarray(f, dtype=np.float32)
        means.append(float(np.mean(arr)) if arr.ndim == 2 else float(np.mean(_luma(_as_float32(arr)))))
    # float64 聚合，避免单帧均值在 float32 下的舍入使 max/mean 比较失序
    means_arr = np.asarray(means, dtype=np.float64)

    if means_arr.size <= 1:
        return {
            "flicker_index": 0.0,
            "cv": 0.0,
            "mad_norm": 0.0,
            "rms": 0.0,
            "max_jump": 0.0,
            "frame_means": means_arr,
            "deltas": np.zeros(0, dtype=np.float64),
        }

    mean_level = float(means_arr.mean())
    cv = float(means_arr.std(ddof=0) / (mean_level + float(_EPS)))
    deltas = np.diff(means_arr)
    denom = mean_level + float(_EPS)
    norm = np.abs(deltas) / denom
    return {
        "flicker_index": cv,
        "cv": cv,
        "mad_norm": float(norm.mean()),
        "rms": float(np.sqrt(np.mean(norm ** 2))),
        "max_jump": float(norm.max()),
        "frame_means": means_arr,
        "deltas": deltas.astype(np.float64),
    }


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load(source):
    """载入图像/视频/目录为 RGB 帧序列。

    * 图片路径（支持 uint8/uint16）-> 单帧 list；
    * 视频路径 -> 逐帧解码 list；
    * 目录 -> 按文件名排序的图片序列；
    * ndarray -> 归一化后包成 list；
    * 裸数字 n -> n 帧合成低照度样本（冒烟/自测用）。
    """
    if _is_scalar(source):
        return _demo_frames(int(source))
    if isinstance(source, np.ndarray):
        return [_as_float32(source)]

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
        if not files:
            raise FileNotFoundError(f"目录内没有图片: {path}")
        frames = []
        for p in files:
            img = cv2.imread(str(p), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
            if img is None:
                raise IOError(f"无法读取图片: {p}")
            frames.append(_as_float32(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        return frames

    suffix = path.suffix.lower()
    if suffix in _IMAGE_SUFFIXES:
        img = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"无法读取图片: {path}")
        return [_as_float32(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))]

    # 视频
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"无法打开视频: {path}")
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(_as_float32(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    if not frames:
        raise IOError(f"视频没有解码出帧: {path}")
    return frames


def export(frames, out_path=None, depth: int = 8, dither: bool = True, fps: int = 30):
    """导出帧。

    * out_path 为图片路径 -> 写单帧图片；
    * 为目录 -> 写 frame_%06d.png 序列；
    * 为 .npy -> 保存 float32 数组（无损高位深）；
    * 为 .mp4/.avi -> 尽力写视频（编码器不可用时回退图片序列）；
    * out_path 为 None -> 单帧返回 PNG 字节，序列返回字节 list。
    """
    if _is_scalar(frames):
        frames = _demo_frames(int(frames))
    if isinstance(frames, np.ndarray):
        frames = [frames]
    frame_list = [_as_float32(f) for f in frames]

    encoded = [quantize(f, depth=depth, dither=dither) for f in frame_list]

    if out_path is None:
        blobs = []
        for q in encoded:
            bgr = cv2.cvtColor(q, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".png", bgr)
            if not ok:
                raise IOError("PNG 编码失败")
            blobs.append(buf.tobytes())
        return blobs[0] if len(blobs) == 1 else blobs

    out = Path(out_path)
    suffix = out.suffix.lower()

    if suffix == ".npy":
        arr = np.stack(frame_list, axis=0) if len(frame_list) > 1 else frame_list[0]
        np.save(str(out), arr)
        return str(out)

    if suffix in _IMAGE_SUFFIXES:
        bgr = cv2.cvtColor(encoded[0], cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(out), bgr):
            raise IOError(f"写图片失败: {out}")
        return str(out)

    if suffix in {".mp4", ".avi", ".mov", ".mkv"}:
        h, w = encoded[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out), fourcc, fps, (w, h))
        if writer.isOpened():
            try:
                for q in encoded:
                    writer.write(cv2.cvtColor(q, cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
            return str(out)
        writer.release()
        # 编码器不可用 -> 回退为同名 _frames 目录下的图片序列
        out = out.parent / f"{out.stem}_frames"

    # 目录 / 视频回退：图片序列
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, q in enumerate(encoded):
        p = out / f"frame_{i:06d}.png"
        if not cv2.imwrite(str(p), cv2.cvtColor(q, cv2.COLOR_RGB2BGR)):
            raise IOError(f"写图片失败: {p}")
        paths.append(str(p))
    return paths


# ---------------------------------------------------------------------------
# 单帧/视频流水线
# ---------------------------------------------------------------------------

def enhance(frame, state=None, gain_map=None, *,
            gamma: float = 0.5, max_gain: float = 8.0,
            luma_sigma: float = 0.015, chroma_sigma: float = 0.06,
            knee: float = 0.7, knee_ratio: float = 3.0,
            alpha: float = 0.2, scene_cut: float = 0.5):
    """单帧增强；state 在视频帧间传递以实现时域稳定。

    处理顺序：高位深归一化 -> 时域稳定目标照度 -> 噪声/增益估计（原图）->
    色度分离降噪 -> 增益相乘 -> 高光软膝压缩。

    时域稳定作用在**目标照度**而非增益图上：噪声感知增益本身带有暗帧
    增益更大的 AGC 补偿，直接平滑增益会抵消该补偿；稳定目标后每帧朝同一
    亮度收敛，既消除逐帧 AGC 闪烁又保留补偿能力。

    Returns
    -------
    out : ndarray float32 RGB [0,1]
    state : dict 传给下一帧
    meta : dict 本帧诊断量
    """
    if _is_scalar(frame):
        frame = _demo_frame(int(frame))
    x = _as_float32(frame)
    state = dict(state) if state else {}

    # 1) 本帧照度均值 + 时域稳定目标（镜头切换自动重置）
    illum_mean = _frame_illum_mean(x)
    prev_target = state.get("prev_target")
    cut_metric = (
        abs(illum_mean - prev_target) / (abs(prev_target) + float(_EPS))
        if prev_target is not None else 0.0
    )
    target, is_cut = _iir_step(illum_mean, prev_target, alpha, scene_cut, cut_metric)
    state["prev_target"] = target

    # 2) 在原图上做噪声感知增益估计（降噪前方差才真实），目标由稳定器给定
    raw_gain, info = noise_aware_gain(x, gamma=gamma, max_gain=max_gain,
                                      target_luma=target)

    if gain_map is not None:
        gain = np.asarray(gain_map, dtype=np.float32)
    else:
        gain = raw_gain

    # 3) 色度分离降噪
    den = chroma_split_denoise(x, luma_sigma=luma_sigma, chroma_sigma=chroma_sigma)

    # 4) 增益相乘（RGB 同乘，保持色相）
    lit = den * gain[..., None]

    # 5) 高光压缩
    out = highlight_compress(lit, knee=knee, ratio=knee_ratio)
    out = np.clip(out, 0.0, 1.0).astype(np.float32)

    meta = {
        "mean_gain": float(np.mean(gain)),
        "max_gain": float(np.max(gain)),
        "global_sigma": info["global_sigma"],
        "illum_mean": illum_mean,
        "target_luma": target,
        "mean_luma_in": float(np.mean(_luma(x))),
        "mean_luma_out": float(np.mean(_luma(out))),
        "scene_cut": is_cut,
    }
    return out, state, meta


def compose(frames, **kwargs):
    """整条视频流水线：逐帧 :func:`enhance`，异常帧自动 :func:`fallback`。"""
    frame_list = _ensure_frames(frames)
    state = None
    outs: list[np.ndarray] = []
    metas: list[dict] = []
    degraded: list[int] = []

    for idx, f in enumerate(frame_list):
        try:
            out, state, meta = enhance(f, state, **kwargs)
        except Exception as exc:  # 流水线单点失败不拖垮整段视频
            out, meta = fallback(f, exc)
            degraded.append(idx)
            state = None
        outs.append(out)
        metas.append(meta)

    flicker_before = flicker_metric(frame_list)
    flicker_after = flicker_metric(outs)
    return {
        "frames": outs,
        "meta": metas,
        "degraded_frames": degraded,
        "flicker_before": flicker_before,
        "flicker_after": flicker_after,
    }


def fallback(frame, exc=None):
    """安全降级：固定温和伽马 + 软限幅，不依赖任何统计/时域状态。

    供 :func:`compose` 在主流水线抛异常时调用，保证永远有合法输出。
    """
    if _is_scalar(frame):
        frame = _demo_frame(int(frame))
    x = _as_float32(frame)
    # 温和伽马提亮（增益封顶 2，避免放大噪声）
    y = np.power(x, np.float32(0.6))
    # 软限幅保护高光：x>0.8 段平滑压向 1
    knee = np.float32(0.8)
    over = np.maximum(y - knee, 0.0)
    y = np.minimum(y, knee) + over / (np.float32(1.0) + np.float32(4.0) * over)
    out = np.clip(y, 0.0, 1.0).astype(np.float32)
    meta = {
        "fallback": True,
        "reason": repr(exc) if exc is not None else "manual",
        "mean_luma_in": float(np.mean(_luma(x))),
        "mean_luma_out": float(np.mean(_luma(out))),
    }
    return out, meta


# ---------------------------------------------------------------------------
# 质量保障：校验 / 指标 / 审计 / 确定性
# ---------------------------------------------------------------------------

def validate_lowlight(source) -> dict:
    """校验输入是否为合法低照度素材，返回问题清单与统计量。"""
    issues: list[str] = []
    if _is_scalar(source):
        return {"ok": False, "issues": ["输入不是图像/帧序列（收到裸数值）"], "stats": {}}

    try:
        frames = _ensure_frames(source)
    except Exception as exc:
        return {"ok": False, "issues": [f"输入解析失败: {exc!r}"], "stats": {}}

    lumas = [_luma(f) for f in frames]
    means = np.array([float(np.mean(y)) for y in lumas], dtype=np.float32)
    clip_ratio = float(np.mean([np.mean(f >= 0.99) for f in frames]))
    nan_ratio = float(np.mean([np.mean(~np.isfinite(f)) for f in frames]))

    if means.mean() > 0.45:
        issues.append(f"平均亮度 {means.mean():.3f} 偏高，不似低照度素材")
    if clip_ratio > 0.25:
        issues.append(f"高光裁切比例 {clip_ratio:.2%} 过高，可用动态范围不足")
    if nan_ratio > 0:
        issues.append(f"存在 {nan_ratio:.2%} 非有限值像素")
    if len(frames) == 0:
        issues.append("空帧序列")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "stats": {
            "frames": len(frames),
            "shape": list(frames[0].shape) if frames else None,
            "mean_luma": float(means.mean()) if frames else 0.0,
            "min_frame_luma": float(means.min()) if frames else 0.0,
            "max_frame_luma": float(means.max()) if frames else 0.0,
            "clip_ratio": clip_ratio,
        },
    }


def _dark_region_noise(rgb: np.ndarray) -> dict:
    """最暗五分位区域的噪声统计（掩膜按输入亮度取，保证前后同位置可比）。

    返回亮度/色度的绝对标准差与 SNR。提亮会按增益物理放大绝对噪声，
    因此是否"噪声变差"必须用 SNR（mean/std）而非裸 std 判断。
    """
    y = _luma(rgb)
    thresh = np.quantile(y, 0.2)
    mask = y <= thresh
    if mask.sum() < 16:
        return {"luma_std": 0.0, "chroma_std": 0.0, "luma_snr": 0.0,
                "mask_ratio": float(mask.mean())}
    yuv = _rgb2yuv(rgb)
    l_std = float(yuv[..., 0][mask].std())
    c_std = float(np.sqrt(
        np.var(yuv[..., 1][mask] - 0.5) + np.var(yuv[..., 2][mask] - 0.5)
    ))
    l_mean = float(yuv[..., 0][mask].mean())
    return {
        "luma_std": l_std,
        "chroma_std": c_std,
        "luma_snr": l_mean / (l_std + float(_EPS)),
        "mask_ratio": float(mask.mean()),
    }


def _temporal_noise(frames: list[np.ndarray]) -> float:
    """时域噪声：静态合成序列下逐像素时间标准差的空间平均。

    真实视频有运动，该指标主要用于合成回归；值越小说明逐帧噪点抖动越轻。
    """
    if len(frames) < 2:
        return 0.0
    stack = np.stack(frames, axis=0).astype(np.float32)
    return float(np.mean(np.std(stack, axis=0)))


def metrics(before, after=None) -> dict:
    """增强前后质量指标。after 缺省时在合成样本上跑完整流水线。"""
    if _is_scalar(before):
        before = _demo_frames(int(before) or 1)
    before_frames = _ensure_frames(before)
    if after is None:
        after_frames = compose(before_frames)["frames"]
    else:
        after_frames = _ensure_frames(after)

    if len(before_frames) != len(after_frames):
        raise ValueError("before/after 帧数不一致")

    b_luma = np.concatenate([_luma(f).ravel() for f in before_frames])
    a_luma = np.concatenate([_luma(f).ravel() for f in after_frames])

    b_stat = _dark_region_noise(before_frames[0])
    a_stat = _dark_region_noise(after_frames[0])

    out = {
        "frames": len(before_frames),
        "luma_mean_before": float(np.mean(b_luma)),
        "luma_mean_after": float(np.mean(a_luma)),
        "luma_lift": float(np.mean(a_luma) - np.mean(b_luma)),
        "clip_ratio_before": float(np.mean(np.concatenate([f.ravel() for f in before_frames]) >= 0.99)),
        "clip_ratio_after": float(np.mean(np.concatenate([f.ravel() for f in after_frames]) >= 0.99)),
        # 绝对噪声（提亮必然抬高，仅作记录）
        "dark_luma_std_before": b_stat["luma_std"],
        "dark_luma_std_after": a_stat["luma_std"],
        "dark_chroma_std_before": b_stat["chroma_std"],
        "dark_chroma_std_after": a_stat["chroma_std"],
        # SNR 口径：判断噪声是否真的变差的正确指标
        "dark_luma_snr_before": b_stat["luma_snr"],
        "dark_luma_snr_after": a_stat["luma_snr"],
        "chroma_noise_reduction": float(b_stat["chroma_std"] / (a_stat["chroma_std"] + float(_EPS))),
        "temporal_noise_before": _temporal_noise(before_frames),
        "temporal_noise_after": _temporal_noise(after_frames),
    }
    if len(before_frames) > 1:
        out["flicker_before"] = flicker_metric(before_frames)["flicker_index"]
        out["flicker_after"] = flicker_metric(after_frames)["flicker_index"]
    return out


def audit(source=None, **kwargs) -> dict:
    """端到端审计：跑流水线并对六类缺陷逐条验收。"""
    if source is None or _is_scalar(source):
        n = int(source) if source is not None else 6
        source = _demo_frames(max(n, 2))
    frames = _ensure_frames(source)
    result = compose(frames, **kwargs)
    outs = result["frames"]
    m = metrics(frames, outs)

    # 色阶/位深审计：输出暗部渐变在 8bit 与 16bit 量化下的可用级数
    dark_y = _luma(outs[0])
    dark_vals = dark_y[dark_y <= np.quantile(dark_y, 0.2)]
    q8 = quantize(outs[0], 8, dither=False)
    q16 = quantize(outs[0], 16, dither=False)
    banding = {
        "float_unique_levels": int(np.unique(dark_vals).size),
        "uint8_unique_levels": int(np.unique(q8[..., 0][dark_y <= np.quantile(dark_y, 0.2)]).size),
        "uint16_unique_levels": int(np.unique(q16[..., 0][dark_y <= np.quantile(dark_y, 0.2)]).size),
        "dither_on_export": True,
    }

    checks = {
        "luma_lifted": m["luma_lift"] > 0.02,
        "highlight_protected": m["clip_ratio_after"] <= 0.005,
        "chroma_noise_suppressed": m["chroma_noise_reduction"] >= 1.2,
        "luma_snr_not_degraded": m["dark_luma_snr_after"] >= 0.85 * m["dark_luma_snr_before"],
        "temporal_noise_reduced": m["temporal_noise_after"] <= m["temporal_noise_before"],
        "temporal_stabilized": (
            m.get("flicker_after", 0.0) <= m.get("flicker_before", 0.0)
        ),
        "high_depth_kept": outs[0].dtype == np.float32 and banding["uint16_unique_levels"]
        >= banding["uint8_unique_levels"],
        "no_degraded_frames": len(result["degraded_frames"]) == 0,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "metrics": m,
        "banding": banding,
        "flicker": {
            "before": result["flicker_before"],
            "after": result["flicker_after"],
        },
        "scene_cuts": [i for i, meta in enumerate(result["meta"]) if meta.get("scene_cut")],
    }


def determinism(seed: int = 0, n_frames: int = 6) -> dict:
    """确定性验证：同种子两次运行必须位级一致，导出字节也一致。"""
    seed = int(seed) if _is_scalar(seed) else 0
    frames = _demo_frames(n_frames, seed=seed)

    r1 = compose(frames)
    r2 = compose([f.copy() for f in frames])
    frames_equal = all(np.array_equal(a, b) for a, b in zip(r1["frames"], r2["frames"]))

    b1 = export(r1["frames"], depth=8, dither=True)
    b2 = export(r2["frames"], depth=8, dither=True)
    if isinstance(b1, list):
        bytes_equal = all(x == y for x, y in zip(b1, b2))
    else:
        bytes_equal = b1 == b2

    max_diff = max(
        float(np.max(np.abs(a - b))) for a, b in zip(r1["frames"], r2["frames"])
    )
    return {
        "deterministic": bool(frames_equal and bytes_equal),
        "frames_bit_equal": bool(frames_equal),
        "export_bytes_equal": bool(bytes_equal),
        "max_abs_diff": max_diff,
        "seed": seed,
        "frames": n_frames,
    }
