"""量化与量化噪声（对应教材第 3 章：A/D 转换与有限字长效应）。

核心概念：
- B 位量化把满量程分成 2^B 个电平，量化步长 Δ = 满量程 / 2^B。
- 量化误差近似为 [-Δ/2, Δ/2] 均匀分布的白噪声，功率 Δ²/12。
- 满幅正弦输入的理论信噪比 SNR ≈ 6.02B + 1.76 dB：
  每增加 1 位，信噪比提高约 6 dB。
"""
import numpy as np


def quantization_step(bits, vmin=-1.0, vmax=1.0):
    """量化步长 Δ = (vmax - vmin) / 2^bits。"""
    if bits < 1:
        raise ValueError("bits 必须 >= 1")
    return (vmax - vmin) / (2 ** bits)


def quantize(x, bits, vmin=-1.0, vmax=1.0):
    """把信号 x 量化到 bits 位（中点取整，超量程饱和截断）。

    返回量化后的信号，取值是量化电平的中点。
    """
    step = quantization_step(bits, vmin, vmax)
    codes = np.floor((np.asarray(x, dtype=float) - vmin) / step)
    codes = np.clip(codes, 0, 2 ** bits - 1)
    return vmin + (codes + 0.5) * step


def snr_theory_db(bits):
    """满幅正弦输入的理论量化信噪比（dB）：6.02B + 1.76。"""
    return 6.02 * bits + 1.76


def measured_snr_db(x, x_quantized):
    """实测信噪比（dB）：10*log10(信号功率 / 量化误差功率)。"""
    x = np.asarray(x, dtype=float)
    error = x - np.asarray(x_quantized, dtype=float)
    return 10 * np.log10(np.mean(x ** 2) / np.mean(error ** 2))
