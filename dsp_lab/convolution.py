"""线性卷积与边界效应（对应教材第 4 章：卷积与系统响应）。

核心概念：
- 线性卷积 y[n] = sum_k x[k] * h[n-k]，输出长度 = len(x) + len(h) - 1。
- 边界效应（暂态）：输出前 len(h)-1 个点是滤波器“还没装满”数据的
  暂态区，之后才进入稳态；滑动平均是其最常见的特例。
"""
import numpy as np


def linear_convolution(x, h):
    """计算两个有限长序列的线性卷积。

    参数 x, h：一维序列。返回长度为 len(x)+len(h)-1 的数组。
    用定义式直接实现（教学版），结果与 numpy.convolve 一致。
    """
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    if x.ndim != 1 or h.ndim != 1 or len(x) == 0 or len(h) == 0:
        raise ValueError("x 和 h 必须是非空一维序列")
    y = np.zeros(len(x) + len(h) - 1)
    for n in range(len(y)):
        k_min = max(0, n - (len(h) - 1))
        k_max = min(n, len(x) - 1)
        y[n] = np.dot(x[k_min:k_max + 1], h[n - k_max:n - k_min + 1][::-1])
    return y


def moving_average(x, taps):
    """滑动平均滤波：h[n] = 1/taps（0<=n<taps）的卷积。

    对应教材“滑动平均滤波器”：本质是 FIR 低通，零点在
    omega = 2*pi*k/taps 处，taps 越大平滑越强、暂态越长。
    返回完整卷积输出（含暂态区），长度 len(x)+taps-1。
    """
    if taps < 1:
        raise ValueError("taps 必须 >= 1")
    h = np.ones(taps) / taps
    return linear_convolution(x, h)


def boundary_effect_report(x, h):
    """分析卷积输出的边界效应（暂态区与稳态区划分）。

    返回 dict：output（完整输出）、transient_len（暂态点数 = len(h)-1）、
    steady_slice（稳态区切片，输出中与输入等长的部分）、
    valid_slice（“valid”区：滤波器完全重叠输入的输出段）。
    """
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    y = linear_convolution(x, h)
    transient = len(h) - 1
    return {
        "output": y,
        "transient_len": transient,
        # 稳态区：暂态结束且输入尚未结束的区段（滤波器完全装满数据）
        "steady_slice": slice(transient, len(x)),
        "valid_slice": slice(transient, len(x)),
    }
