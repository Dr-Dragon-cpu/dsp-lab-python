"""dsp_lab：面向数字信号处理课程的 Python 学习工具包。

把《测试信号分析与处理》/数字信号处理课本概念做成可运行、
可视化的代码：卷积与边界效应、DTFT、窗函数 FIR、
双线性变换 IIR、量化、采样混叠。
"""
from . import convolution, dtft, iir_butterworth, quantization, sampling, windows_fir

__version__ = "0.1.0"
__all__ = [
    "convolution",
    "dtft",
    "windows_fir",
    "iir_butterworth",
    "quantization",
    "sampling",
]
