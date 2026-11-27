# pairwise-lowlight-enhance

## 领域

游戏、图形与多媒体

## 主题

低照度增强

## 说明

针对朴素"全局伽马提亮"方案的六类缺陷，实现一条视频/图像低照度增强流水线
（`imaging/lowlight_enhance.py`，numpy + OpenCV，内部全程 float32 高位深）：

| 缺陷 | 修复 | 入口 |
| --- | --- | --- |
| 全局伽马连噪声一起放大，暗部彩色噪点雨 | 局部照度 + 高频残差局部 MAD 估计 SNR，低 SNR 暗噪区增益向 1 收敛，交给降噪兜底 | `noise_aware_gain` |
| 增益逐帧独立，画面呼吸式闪烁 | 对**目标照度**做时域 IIR（而非平滑增益，避免抵消 AGC 补偿），镜头切换自动重置 | `temporal_stable` / `enhance` |
| RGB 域降噪压不住色度噪声，暗部偏紫 | BT.601 YUV 域亮度轻双边、色度强双边，暗部再叠一层色度高斯 | `chroma_split_denoise` |
| 高光被推成纯白、光晕糊开 | 亮度域一阶连续软膝压缩 + 高光 rolloff 去饱和，保留层次不裁切 | `highlight_compress` |
| 8 位域拉伸产生断层/色阶 | 内部 float32，支持 uint16 往返，8 位导出叠加 8×8 Bayer 有序抖动 | `high_depth_process` / `quantize` / `export` |
| 闪烁无法量化回归 | 帧均值变异系数 CV（去均值，提亮电平不污染指标）+ MAD/RMS/max 辅助指标 | `flicker_metric` |

外围能力：`load`（图片/视频/目录/uint16）、`export`（PNG/序列/MP4/npy）、
`compose`（整段视频流水线，异常帧自动 `fallback`）、`validate_lowlight`、
`metrics`（SNR/色度噪声/时域噪声口径）、`audit`（六类缺陷逐条验收）、
`determinism`（同种子位级可复现）。

公共函数收到裸数字时在确定性合成低照度样本上返回真实计算结果，便于冒烟自测。

## 运行

```bash
python -m pytest -q
```

包含原 15 个契约冒烟测试与 36 个行为/边界测试，期望全部通过。
