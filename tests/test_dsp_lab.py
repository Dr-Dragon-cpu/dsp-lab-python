"""dsp_lab 核心函数数值正确性测试（unittest，无第三方测试依赖）。

运行：python -m unittest discover -s tests -v
"""
import unittest

import numpy as np

from dsp_lab import convolution, dtft, iir_butterworth, quantization, sampling, windows_fir

rng = np.random.default_rng(42)


class TestConvolution(unittest.TestCase):
    def test_matches_numpy_convolve(self):
        x, h = rng.standard_normal(50), rng.standard_normal(13)
        np.testing.assert_allclose(
            convolution.linear_convolution(x, h), np.convolve(x, h), atol=1e-12)

    def test_output_length_and_transient(self):
        report = convolution.boundary_effect_report(np.ones(100), np.ones(11) / 11)
        self.assertEqual(len(report["output"]), 110)
        self.assertEqual(report["transient_len"], 10)
        # 稳态区：常数输入经滑动平均后应恒为 1
        np.testing.assert_allclose(
            report["output"][report["steady_slice"]], 1.0, atol=1e-12)

    def test_moving_average_step_response(self):
        y = convolution.moving_average(np.ones(20), 5)
        # 暂态区线性爬升：0.2, 0.4, 0.6, 0.8, 之后恒为 1
        np.testing.assert_allclose(y[:5], [0.2, 0.4, 0.6, 0.8, 1.0], atol=1e-12)


class TestDTFT(unittest.TestCase):
    def test_delta_spectrum_is_flat(self):
        omega = np.linspace(-np.pi, np.pi, 33)
        np.testing.assert_allclose(dtft.dtft([1.0], omega), 1.0, atol=1e-12)

    def test_delayed_delta_phase(self):
        omega = np.array([0.3, 1.0, 2.0])
        spectrum = dtft.dtft([0.0, 0.0, 1.0], omega)  # δ[n-2] → e^{-j2ω}
        np.testing.assert_allclose(spectrum, np.exp(-2j * omega), atol=1e-12)

    def test_moving_average_null(self):
        # 5 点滑动平均在 ω=2π/5 处有零点
        h = np.ones(5) / 5
        response = dtft.freq_response(h, [1.0], np.array([2 * np.pi / 5]))
        self.assertAlmostEqual(abs(response[0]), 0.0, places=12)


class TestWindowsFIR(unittest.TestCase):
    def test_window_endpoints(self):
        self.assertAlmostEqual(windows_fir.window("hann", 101)[0], 0.0, places=12)
        self.assertAlmostEqual(windows_fir.window("hamming", 101)[0], 0.08, places=12)
        np.testing.assert_allclose(windows_fir.window("rectangular", 10), 1.0)

    def test_window_matches_numpy(self):
        np.testing.assert_allclose(
            windows_fir.window("hann", 64), np.hanning(64), atol=1e-12)
        np.testing.assert_allclose(
            windows_fir.window("hamming", 64), np.hamming(64), atol=1e-12)
        np.testing.assert_allclose(
            windows_fir.window("blackman", 64), np.blackman(64), atol=1e-12)

    def test_fir_dc_gain_and_cutoff(self):
        h = windows_fir.fir_lowpass(0.3 * np.pi, 101, "hamming")
        self.assertAlmostEqual(np.sum(h), 1.0, places=12)  # 直流增益 1
        gain_at_cutoff = windows_fir.fir_response_db(h, np.array([0.3 * np.pi]))[0]
        self.assertAlmostEqual(gain_at_cutoff, -6.0, delta=0.5)  # 截止处约 -6 dB

    def test_window_sidelobe_ordering(self):
        # 教材窗指标的本质是窗谱旁瓣峰值：布莱克曼最低、矩形最高
        n_fft = 16384
        omega = np.linspace(0, np.pi, n_fft // 2 + 1)
        sidelobe_db = {}
        for name, spec in windows_fir.WINDOW_SPECS.items():
            spectrum = np.abs(np.fft.rfft(windows_fir.window(name, 101), n_fft))
            spectrum_db = 20 * np.log10(np.maximum(spectrum, 1e-300) / spectrum.max())
            mainlobe_half = spec["mainlobe_width"] * np.pi / 101
            sidelobe_db[name] = spectrum_db[omega > mainlobe_half].max()
        self.assertLess(sidelobe_db["blackman"], sidelobe_db["hamming"])
        self.assertLess(sidelobe_db["hamming"], sidelobe_db["hann"])
        self.assertLess(sidelobe_db["hann"], sidelobe_db["rectangular"])
        # 与教材旁瓣峰值量级一致：哈明约 -43 dB、矩形约 -13 dB
        self.assertAlmostEqual(sidelobe_db["hamming"], -43, delta=3)
        self.assertAlmostEqual(sidelobe_db["rectangular"], -13, delta=3)


class TestIIRButterworth(unittest.TestCase):
    def test_dc_gain_and_minus_3db(self):
        b, a = iir_butterworth.butterworth_lowpass(4, 1000.0, 8000.0)
        omega = np.array([0.0, 2 * np.pi * 1000 / 8000])
        gain = dtft.gain_db(dtft.freq_response(b, a, omega))
        self.assertAlmostEqual(gain[0], 0.0, places=9)       # 直流 0 dB
        self.assertAlmostEqual(gain[1], -3.01, delta=0.05)   # 截止 -3 dB

    def test_stable_and_stopband(self):
        b, a = iir_butterworth.butterworth_lowpass(6, 500.0, 8000.0)
        self.assertTrue(iir_butterworth.is_stable(b, a))
        gain_nyquist = dtft.gain_db(
            dtft.freq_response(b, a, np.array([np.pi])))[0]
        self.assertLess(gain_nyquist, -60)  # 奈奎斯特处深度衰减

    def test_matches_scipy_if_available(self):
        try:
            from scipy.signal import butter
        except ImportError:
            self.skipTest("scipy 未安装，跳过交叉验证")
        b, a = iir_butterworth.butterworth_lowpass(4, 1000.0, 8000.0)
        b_ref, a_ref = butter(4, 1000.0, fs=8000.0)
        np.testing.assert_allclose(b, b_ref, atol=1e-10)
        np.testing.assert_allclose(a, a_ref, atol=1e-10)


class TestQuantization(unittest.TestCase):
    def test_step(self):
        self.assertAlmostEqual(quantization.quantization_step(8, -1, 1), 2 / 256)

    def test_snr_matches_theory(self):
        t = np.arange(200000) / 48000
        x = 0.999 * np.cos(2 * np.pi * 997 * t)  # 满幅正弦（非整周期避免相位锁定）
        for bits in (4, 8, 12):
            measured = quantization.measured_snr_db(
                x, quantization.quantize(x, bits))
            self.assertAlmostEqual(
                measured, quantization.snr_theory_db(bits), delta=1.0)

    def test_saturation(self):
        y = quantization.quantize(np.array([-5.0, 5.0]), 4)
        self.assertTrue(np.all(np.abs(y) <= 1.0))


class TestSampling(unittest.TestCase):
    def test_alias_frequency(self):
        self.assertEqual(sampling.alias_frequency(900, 1000), 100)
        self.assertEqual(sampling.alias_frequency(1300, 1000), 300)
        self.assertEqual(sampling.alias_frequency(400, 1000), 400)

    def test_aliasing_samples_identical(self):
        demo = sampling.aliasing_demo(900.0, 1000.0)
        self.assertEqual(demo["alias_hz"], 100.0)
        self.assertLess(demo["max_abs_diff"], 1e-12)


if __name__ == "__main__":
    unittest.main()
