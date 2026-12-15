"""示例 3：采样混叠——900 Hz 以 1000 Hz 采样后与 100 Hz 不可区分。

运行：python examples/example_sampling_aliasing.py
打印数值验证并保存 aliasing.png。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dsp_lab import sampling

demo = sampling.aliasing_demo(freq_hz=900.0, fs=1000.0, duration=0.02)
print(f"900 Hz @ fs=1000 Hz → 表观频率 {demo['alias_hz']:.0f} Hz")
print(f"与真实 100 Hz 采样值的最大差: {demo['max_abs_diff']:.2e}（机器精度量级）")

t_fine = np.linspace(0, 0.02, 4000)
plt.figure(figsize=(8, 3.5))
plt.plot(t_fine * 1000, np.cos(2 * np.pi * 900 * t_fine),
         label="900 Hz (analog)", alpha=0.5)
plt.plot(t_fine * 1000, np.cos(2 * np.pi * 100 * t_fine),
         label="100 Hz (alias)", linestyle="--")
plt.stem(demo["t"] * 1000, demo["samples"], linefmt="r-", markerfmt="ro",
         basefmt=" ", label="samples @ 1 kHz")
plt.xlabel("t (ms)"); plt.legend(); plt.tight_layout()
plt.savefig("aliasing.png", dpi=120)
print("已保存 aliasing.png")
