# dsp-lab-python — 数字信号处理课程 Python 学习工具包

把《测试信号分析与处理》/ 数字信号处理课本里的核心概念做成**可运行、可视化、可验证**的 Python 代码：每个函数都对应一个课本知识点，带中文注释，配单元测试和示例脚本。纯 Python + numpy，matplotlib 仅用于示例绘图。

A hands-on Python toolkit for DSP courses: convolution & boundary effects, DTFT, window-method FIR design, bilinear-transform Butterworth IIR, quantization SNR, and sampling/aliasing — every function maps to a textbook concept, with unit tests and runnable examples. Pure Python + numpy; matplotlib only for example plots.

## 功能 / Features

| 模块 | 内容 | 课程章节 |
|---|---|---|
| `dsp_lab.convolution` | 线性卷积、滑动平均、边界效应（暂态/稳态划分） | 第 4 章 卷积与系统响应 |
| `dsp_lab.dtft` | DTFT 计算、幅度/相位谱、频率响应 | 第 6 章 DTFT 与频谱分析 |
| `dsp_lab.windows_fir` | 矩形/汉宁/哈明/布莱克曼窗 FIR 低通设计、窗指标表 | 第 8 章 FIR 滤波器设计 |
| `dsp_lab.iir_butterworth` | 双线性变换法巴特沃斯 IIR（预畸变、极点、稳定性） | 第 9 章 IIR 滤波器设计 |
| `dsp_lab.quantization` | 量化步长、量化噪声、SNR = 6.02B + 1.76 dB | 第 3 章 A/D 与有限字长 |
| `dsp_lab.sampling` | 采样、奈奎斯特频率、混叠表观频率 | 第 2 章 采样定理 |

## 安装 / Install

```bash
pip install numpy          # 核心依赖
pip install matplotlib     # 可选：运行 examples/ 绘图示例
git clone https://github.com/Dr-Dragon-cpu/dsp-lab-python.git
cd dsp-lab-python
```

## 快速开始 / Quick start

```python
import numpy as np
from dsp_lab import convolution, windows_fir, iir_butterworth

# 卷积与边界效应：11 点滑动平均的暂态区有 10 个点
report = convolution.boundary_effect_report(np.ones(100), np.ones(11) / 11)
print(report["transient_len"])            # 10

# 窗函数法 FIR 低通：截止 0.3π，哈明窗，101 抽头
h = windows_fir.fir_lowpass(0.3 * np.pi, 101, "hamming")

# 双线性变换巴特沃斯 IIR：4 阶，截止 1 kHz，fs = 8 kHz
b, a = iir_butterworth.butterworth_lowpass(4, 1000.0, 8000.0)
print(iir_butterworth.is_stable(b, a))    # True
```

## 示例与测试 / Examples & tests

```bash
python examples/example_convolution_boundary.py   # 边界效应
python examples/example_fir_windows.py            # 四种窗对比
python examples/example_sampling_aliasing.py      # 采样混叠
python -m unittest discover -s tests -v           # 全部单元测试
```

测试覆盖：卷积与 `numpy.convolve` 对照、窗函数与 numpy 对照及阻带衰减排序、FIR 截止点 -6 dB、IIR 截止点 -3 dB 与稳定性（装有 scipy 时自动与 `scipy.signal.butter` 交叉验证）、量化 SNR 与理论值对照、混叠采样值恒等。

## 说明 / Notes

- IIR 设计为自研实现（模拟原型极点 → 预畸变 → 双线性变换），不依赖 scipy；scipy 仅在测试中作可选交叉验证。
- 代码以教学可读性优先：卷积、DTFT 均按定义式实现，便于对照课本公式。

## 许可证 / License

MIT © Dr-Dragon-cpu
