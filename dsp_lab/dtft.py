"""DTFT 与频率响应（对应教材第 6 章：离散时间傅里叶变换）。

核心概念：
- DTFT：X(e^{jω}) = sum_n x[n] e^{-jωn}，ω 是数字角频率（rad/sample），
  频谱以 2π 为周期，这是与连续时间傅里叶变换的根本区别。
- 频率响应 H(e^{jω}) 是系统对复指数/正弦输入的增益与相移：
  输入 cos(ω0 n) → 输出 |H(e^{jω0})| cos(ω0 n + ∠H(e^{jω0}))。
"""
import numpy as np


def dtft(x, omega):
    """计算序列 x 在数字角频率 omega（数组，rad/sample）处的 DTFT。

    返回与 omega 同形状的复数数组。x 的下标从 0 开始。
    """
    x = np.asarray(x, dtype=float)
    omega = np.asarray(omega, dtype=float)
    n = np.arange(len(x))
    # 外积构造 e^{-jωn} 矩阵后求和，教学上直观对应定义式
    return np.exp(-1j * np.outer(omega, n)) @ x


def magnitude_phase(x, omega):
    """返回 DTFT 的幅度谱与相位谱（相位单位 rad，未展开）。"""
    spectrum = dtft(x, omega)
    return np.abs(spectrum), np.angle(spectrum)


def freq_response(b, a, omega):
    """由差分方程系数求频率响应 H(e^{jω}) = B(e^{jω}) / A(e^{jω})。

    b、a 分别为差分方程 y[n] = sum b[k]x[n-k] - sum_{k>=1} a[k]y[n-k]
    的系数（a[0] 应为 1）。FIR 时 a=[1]。
    """
    omega = np.asarray(omega, dtype=float)
    numerator = dtft(np.asarray(b, dtype=float), omega)
    denominator = dtft(np.asarray(a, dtype=float), omega)
    return numerator / denominator


def gain_db(response):
    """把复数频率响应换算为增益（dB）：20*log10|H|。"""
    return 20 * np.log10(np.abs(response))
