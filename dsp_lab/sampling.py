"""采样与混叠（对应教材第 2 章：采样定理）。

核心概念：
- 采样定理：fs > 2*fmax 才能无失真恢复；fs/2 称为奈奎斯特频率。
- 欠采样时高频分量“折叠”到低频处形成混叠，折叠后的表观频率
  f_alias = |f - k*fs|（取落在 [0, fs/2] 内的值），
  采样后的数据无法区分它与真实的 f_alias 正弦。
"""
import numpy as np


def alias_frequency(freq_hz, fs):
    """频率 freq_hz 以采样率 fs 采样后的表观（混叠）频率（Hz）。"""
    folded = abs(freq_hz - round(freq_hz / fs) * fs)
    return folded


def sample_sinusoid(freq_hz, fs, duration, phase=0.0):
    """生成正弦信号的采样序列，返回 (t, x)：采样时刻与采样值。"""
    count = int(round(duration * fs))
    t = np.arange(count) / fs
    return t, np.cos(2 * np.pi * freq_hz * t + phase)


def aliasing_demo(freq_hz=900.0, fs=1000.0, duration=0.01):
    """混叠演示数据：高频正弦欠采样后与低频正弦采样值完全相同。

    默认 900 Hz 以 1000 Hz 采样，表观频率 100 Hz。
    返回 dict：t、samples（900 Hz 的采样值）、
    alias_samples（100 Hz 的采样值）、alias_hz、max_abs_diff。
    """
    t, samples = sample_sinusoid(freq_hz, fs, duration)
    f_alias = alias_frequency(freq_hz, fs)
    # 折叠可能带来相位翻转：f = k*fs - f_alias 时 cos 采样值与
    # cos(2π f_alias t) 相同（余弦偶对称），此处直接对比
    _, alias_samples = sample_sinusoid(f_alias, fs, duration)
    return {
        "t": t,
        "samples": samples,
        "alias_samples": alias_samples,
        "alias_hz": f_alias,
        "max_abs_diff": float(np.max(np.abs(samples - alias_samples))),
    }
