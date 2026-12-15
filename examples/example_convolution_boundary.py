"""示例 1：卷积边界效应——滑动平均的暂态区。

运行：python examples/example_convolution_boundary.py
输出数值并保存 boundary_effect.png（Agg 后端，无显示环境可跑）。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dsp_lab import convolution

rng = np.random.default_rng(0)
x = np.concatenate([np.zeros(20), np.ones(60)]) + 0.05 * rng.standard_normal(80)
report = convolution.boundary_effect_report(x, np.ones(11) / 11)
y = report["output"]

print(f"输入长度 {len(x)}，输出长度 {len(y)}，暂态区 {report['transient_len']} 点")
print(f"暂态区前 5 点: {np.round(y[:5], 3)}")
print(f"稳态区均值（应≈阶跃电平）: {y[report['steady_slice']].mean():.3f}")

plt.figure(figsize=(8, 3.5))
plt.plot(x, label="input x[n]", alpha=0.6)
plt.plot(y, label="moving average y[n] (11 taps)")
plt.axvspan(0, report["transient_len"], color="orange", alpha=0.25,
            label="transient (boundary effect)")
plt.legend(); plt.xlabel("n"); plt.tight_layout()
plt.savefig("boundary_effect.png", dpi=120)
print("已保存 boundary_effect.png")
