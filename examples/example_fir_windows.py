"""示例 2：四种窗设计 FIR 低通的频率响应对比。

运行：python examples/example_fir_windows.py
打印各窗阻带衰减并保存 fir_windows.png。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dsp_lab import windows_fir

omega = np.linspace(0, np.pi, 4096)
plt.figure(figsize=(8, 4))
for name, spec in windows_fir.WINDOW_SPECS.items():
    h = windows_fir.fir_lowpass(0.3 * np.pi, 101, name)
    gain = windows_fir.fir_response_db(h, omega)
    stopband = omega > 0.45 * np.pi
    print(f"{name:12s} 远阻带实测衰减 {-gain[stopband].max():5.1f} dB"
          f"（教材最小阻带衰减约 {spec['stopband_attenuation_db']} dB，实测应不低于它）")
    plt.plot(omega / np.pi, gain, label=name)
plt.ylim(-100, 5); plt.xlabel("omega / pi"); plt.ylabel("gain (dB)")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("fir_windows.png", dpi=120)
print("已保存 fir_windows.png")
