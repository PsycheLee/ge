import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import compare_laguerre_truth as target


class LaguerreTruthTest(unittest.TestCase):
  def test_negative_order_returns_zero(self):
    x = np.array([-2.0, 0.0, 3.0], dtype=np.float32)
    y = target.laguerre_polynomial_l_numpy(x, -1)
    np.testing.assert_allclose(y, np.zeros_like(x, dtype=np.float64))

  def test_zero_order_returns_one(self):
    x = np.array([-2.0, 0.0, 3.0], dtype=np.float32)
    y = target.laguerre_polynomial_l_numpy(x, 0)
    np.testing.assert_allclose(y, np.ones_like(x, dtype=np.float64))

  def test_linear_order_matches_one_minus_x(self):
    x = np.array([-2.0e-6, 0.0, 2.0e-6], dtype=np.float32)
    y = target.laguerre_polynomial_l_numpy(x, 1)
    np.testing.assert_allclose(y, 1.0 - x.astype(np.float64))

  def test_recursive_order_matches_known_values(self):
    x = np.array([-3.0, -0.5, 0.25, 1.0, 2.0], dtype=np.float32)
    expected = np.array([
        61.375,
        3.8359375,
        0.17724609375,
        -0.625,
        0.3333333333333333,
    ], dtype=np.float64)
    y = target.laguerre_polynomial_l_numpy(x, 4)
    np.testing.assert_allclose(y, expected, rtol=0.0, atol=1.0e-12)

  def test_load_array_supports_npy_txt_and_bin(self):
    x = np.array([-1.0, 0.5, 2.0], dtype=np.float32)
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp = Path(tmpdir)
      np.save(tmp / "x.npy", x)
      np.savetxt(tmp / "x.txt", x)
      x.tofile(tmp / "x.bin")
      np.testing.assert_allclose(target.load_array(tmp / "x.npy", np.float32), x)
      np.testing.assert_allclose(target.load_array(tmp / "x.txt", np.float32), x)
      np.testing.assert_allclose(target.load_array(tmp / "x.bin", np.float32), x)

  def test_compare_summary_reports_max_error(self):
    truth = np.array([1.0, 2.0, 4.0], dtype=np.float64)
    actual = np.array([1.0, 2.5, 3.0], dtype=np.float64)
    summary = target.compute_error_summary(truth, actual)
    self.assertEqual(summary["max_abs_err_index"], 2)
    self.assertAlmostEqual(summary["max_abs_err"], 1.0)
    self.assertGreater(summary["max_rel_err"], 0.0)

  def test_main_prints_truth_and_comparison(self):
    stdout = io.StringIO()
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp = Path(tmpdir)
      ascendc = np.array([1.0, 1.4, 1.9], dtype=np.float32)
      ascendc.tofile(tmp / "ascendc.bin")
      with contextlib.redirect_stdout(stdout):
        exit_code = target.main([
            "--n", "1",
            "--x", "0.0", "-0.5", "1.0",
            "--ascendc-file", str(tmp / "ascendc.bin"),
        ])
    self.assertEqual(exit_code, 0)
    output = stdout.getvalue()
    self.assertIn("numpy_truth", output)
    self.assertIn("ascendc", output)
    self.assertIn("max_abs_err", output)


if __name__ == "__main__":
  unittest.main()
