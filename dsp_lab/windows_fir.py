"""窗函数法 FIR 低通设计（对应教材第 8 章：FIR 滤波器设计）。

核心概念：
- 理想低通的单位脉冲响应是无限长 sinc，非因果、不可实现；
  截断（加窗）后得到可实现的 FIR，代价是过渡带与通带/阻带波纹。
- 窗的选择是主瓣宽度（决定过渡带）与旁瓣衰减（决定阻带衰减）
  的折中：矩形窗主瓣最窄但旁瓣最高（吉布斯现象），
  布莱克曼窗相反。
"""
import numpy as np

from .dtft import freq_response

# 各窗的典型指标：主瓣宽度（以 2π/N 为单位）与最小阻带衰减（dB）
WINDOW_SPECS = {
    "rectangular": {"mainlobe_width": 2, "stopband_attenuation_db": 21},
    "hann": {"mainlobe_width": 4, "stopband_attenuation_db": 44},
    "hamming": {"mainlobe_width": 4, "stopband_attenuation_db": 53},
    "blackman": {"mainlobe_width": 6, "stopband_attenuation_db": 74},
}


def window(name, num_taps):
    """生成长度为 num_taps 的窗序列（对称窗，线性相位 FIR 用）。

    name: 'rectangular' | 'hann' | 'hamming' | 'blackman'
    公式与教材一致，如汉宁窗 w[n]=0.5-0.5cos(2πn/(N-1))。
    """
    if num_taps < 1:
        raise ValueError("num_taps 必须 >= 1")
    n = np.arange(num_taps)
    if num_taps == 1:
        return np.ones(1)
    phase = 2 * np.pi * n / (num_taps - 1)
    if name == "rectangular":
        return np.ones(num_taps)
    if name == "hann":
        return 0.5 - 0.5 * np.cos(phase)
    if name == "hamming":
        return 0.54 - 0.46 * np.cos(phase)
    if name == "blackman":
        return 0.42 - 0.5 * np.cos(phase) + 0.08 * np.cos(2 * phase)
    raise ValueError(f"未知窗函数: {name}，可选 {list(WINDOW_SPECS)}")


def fir_lowpass(cutoff_rad, num_taps, window_name="hamming"):
    """窗函数法设计线性相位 FIR 低通滤波器。

    cutoff_rad：截止数字角频率（rad/sample，0<ωc<π），在该频率处
    增益约为 -6 dB（理想砖墙响应的中点）。
    返回系数 h[0..N-1]，已归一化使直流增益为 1；
    num_taps 取奇数时群延迟为整数 (N-1)/2 个采样点。
    """
    if not 0 < cutoff_rad < np.pi:
        raise ValueError("cutoff_rad 必须在 (0, π) 内")
    n = np.arange(num_taps)
    delay = (num_taps - 1) / 2
    # 理想低通脉冲响应：h_d[n] = sin(ωc (n-α)) / (π (n-α))
    with np.errstate(divide="ignore", invalid="ignore"):
        ideal = np.sin(cutoff_rad * (n - delay)) / (np.pi * (n - delay))
    ideal[n == delay] = cutoff_rad / np.pi
    h = ideal * window(window_name, num_taps)
    return h / np.sum(h)  # 直流增益归一化为 1


def fir_response_db(h, omega):
    """FIR 滤波器在 omega 处的增益（dB）。"""
    return 20 * np.log10(np.abs(freq_response(h, [1.0], omega)))
