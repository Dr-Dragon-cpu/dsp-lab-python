"""双线性变换法 IIR 巴特沃斯低通设计（对应教材第 9 章）。

核心概念：
- 巴特沃斯滤波器通带最大平坦，阶数越高过渡带越陡。
- 双线性变换 s = (2/T)(1-z^-1)/(1+z^-1) 把模拟滤波器映射到
  数字域，左半 s 平面 → 单位圆内，保证稳定性；但频率轴被压缩，
  设计时必须先做频率预畸变 Ωc = (2/T) tan(ωc T/2)。
- 本实现不依赖 scipy：模拟原型极点 → 双线性变换 → 多项式展开。
  若装有 scipy，可用 scipy.signal.butter 交叉验证（见 tests）。
"""
import numpy as np


def _poly_from_roots_z_inv(roots):
    """由 z^-1 多项式的根展开系数（复数），返回 [1, c1, c2, ...]。"""
    poly = np.array([1.0 + 0j])
    for r in roots:
        poly = np.convolve(poly, np.array([1.0, -r], dtype=complex))
    return poly


def butterworth_lowpass(order, cutoff_hz, fs):
    """设计数字巴特沃斯低通滤波器，返回 (b, a) 差分方程系数。

    order：阶数；cutoff_hz：-3 dB 截止频率（Hz）；fs：采样频率（Hz）。
    直流增益归一化为 1，截止频率处增益为 -3 dB（预畸变保证）。
    """
    if order < 1:
        raise ValueError("order 必须 >= 1")
    if not 0 < cutoff_hz < fs / 2:
        raise ValueError("cutoff_hz 必须在 (0, fs/2) 内")
    # 1) 频率预畸变：数字截止 ωc → 模拟截止 Ωc
    omega_c = 2 * fs * np.tan(np.pi * cutoff_hz / fs)
    # 2) 模拟巴特沃斯极点（左半平面，半径 Ωc）
    k = np.arange(order)
    angles = np.pi / 2 + (2 * k + 1) * np.pi / (2 * order)
    analog_poles = omega_c * np.exp(1j * angles)
    # 3) 双线性变换把每个模拟极点映射为数字极点：
    #    s = 2fs (1-z^-1)/(1+z^-1)  ⇒  z = (2fs + s)/(2fs - s)
    digital_poles = (2 * fs + analog_poles) / (2 * fs - analog_poles)
    # 4) 分母多项式由数字极点展开；分子为增益常数 × (1+z^-1)^order
    #    （模拟域无有限零点，双线性变换把零点全部映射到 z=-1）
    a = _poly_from_roots_z_inv(digital_poles).real
    b = np.array([1.0])
    for _ in range(order):
        b = np.convolve(b, [1.0, 1.0])
    # 5) 直流增益归一化：H(1) = sum(b)/sum(a) = 1
    b = b * (np.sum(a) / np.sum(b))
    return b, a


def poles(b, a):
    """返回滤波器极点（分母多项式在 z 平面的根），用于稳定性判断：
    全部极点模 < 1（在单位圆内）⇔ 系统稳定。"""
    return np.roots(a)


def is_stable(b, a):
    """判断 IIR 滤波器是否稳定（极点全在单位圆内）。"""
    return bool(np.all(np.abs(poles(b, a)) < 1.0))
