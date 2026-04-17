# Laguerre Numpy Truth Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 增加一个独立 Python 工具，用 `numpy` 生成 `laguerre_polynomial_l` 真值，并支持和 PyTorch、AscendC 结果做误差对比。

**Architecture:** 工具拆成一个纯数值函数层和一个命令行入口层。数值层只负责用 `numpy` 递推生成真值与误差统计；命令行层负责解析 `x/n`、读取 `.npy/.txt/.bin` 数据、可选调用 PyTorch 并打印对比结果。

**Tech Stack:** Python 3, `numpy`, built-in `unittest`, optional `torch`

---

### Task 1: 写失败测试并固定接口

**Files:**
- Create: `tests/autofuse/v35/tools/test_compare_laguerre_truth.py`
- Test: `tests/autofuse/v35/tools/test_compare_laguerre_truth.py`

- [ ] **Step 1: 写失败测试**

```python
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
            31.375,
            2.8359375,
            0.07177734375,
            -0.625,
            -0.3333333333333333,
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
```

- [ ] **Step 2: 运行测试，确认它因为实现缺失而失败**

Run:
```bash
python3 -m unittest discover -s tests/autofuse/v35/tools -p 'test_*.py' -v
```

Expected:
```text
ImportError: No module named 'compare_laguerre_truth'
```

- [ ] **Step 3: 提交测试骨架**

```bash
git add tests/autofuse/v35/tools/test_compare_laguerre_truth.py
git commit -m "test: add laguerre numpy truth tool tests"
```

### Task 2: 实现 numpy 真值与误差统计

**Files:**
- Create: `tests/autofuse/v35/tools/compare_laguerre_truth.py`
- Modify: `tests/autofuse/v35/tools/test_compare_laguerre_truth.py`
- Test: `tests/autofuse/v35/tools/test_compare_laguerre_truth.py`

- [ ] **Step 1: 写最小实现**

```python
#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np


def parse_dtype(dtype_name: str):
    mapping = {
        "float32": np.float32,
        "float64": np.float64,
    }
    if dtype_name not in mapping:
        raise ValueError(f"unsupported dtype: {dtype_name}")
    return mapping[dtype_name]


def laguerre_polynomial_l_numpy(x, n, compute_dtype=np.float64, output_dtype=None):
    x_arr = np.asarray(x, dtype=compute_dtype)
    if n < 0:
        result = np.zeros_like(x_arr, dtype=compute_dtype)
    elif n == 0:
        result = np.ones_like(x_arr, dtype=compute_dtype)
    elif n == 1:
        result = np.asarray(1.0, dtype=compute_dtype) - x_arr
    else:
        prev = np.ones_like(x_arr, dtype=compute_dtype)
        curr = np.asarray(1.0, dtype=compute_dtype) - x_arr
        for k in range(1, n):
            coef = np.asarray((2 * k) + 1, dtype=compute_dtype)
            next_val = ((coef - x_arr) * curr - (np.asarray(k, dtype=compute_dtype) * prev)) / np.asarray(k + 1, dtype=compute_dtype)
            prev = curr
            curr = next_val
        result = curr
    if output_dtype is not None:
        return result.astype(output_dtype)
    return result


def load_array(path, dtype):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.asarray(np.load(path), dtype=dtype)
    if suffix == ".txt":
        return np.atleast_1d(np.loadtxt(path, dtype=dtype))
    if suffix == ".bin":
        return np.fromfile(path, dtype=dtype)
    raise ValueError(f"unsupported file format: {path}")


def compute_error_summary(truth, actual, eps=1.0e-12):
    if truth.shape != actual.shape:
        raise ValueError(f"shape mismatch: truth={truth.shape}, actual={actual.shape}")
    abs_err = np.abs(actual - truth)
    rel_err = abs_err / np.maximum(np.abs(truth), eps)
    max_abs_index = int(np.argmax(abs_err)) if abs_err.size else -1
    max_rel_index = int(np.argmax(rel_err)) if rel_err.size else -1
    return {
        "abs_err": abs_err,
        "rel_err": rel_err,
        "max_abs_err": float(abs_err[max_abs_index]) if max_abs_index >= 0 else 0.0,
        "max_abs_err_index": max_abs_index,
        "max_rel_err": float(rel_err[max_rel_index]) if max_rel_index >= 0 else 0.0,
        "max_rel_err_index": max_rel_index,
    }
```

- [ ] **Step 2: 运行测试，确认核心数值逻辑通过**

Run:
```bash
python3 -m unittest discover -s tests/autofuse/v35/tools -p 'test_*.py' -v
```

Expected:
```text
... test_main_prints_truth_and_comparison ... ERROR
```

- [ ] **Step 3: 补齐命令行入口和可选 PyTorch 对比**

```python
def maybe_compute_torch(x, n, dtype_name):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is not available in current python environment") from exc
    torch_dtype = torch.float64 if dtype_name == "float64" else torch.float32
    x_tensor = torch.tensor(x, dtype=torch_dtype)
    y_tensor = torch.special.laguerre_polynomial_l(x_tensor, n)
    return y_tensor.detach().cpu().numpy()


def format_array(name, value):
    return f"{name}={np.array2string(np.asarray(value), separator=', ')}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare Laguerre polynomial L truth values.")
    parser.add_argument("--n", required=True, type=int)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--x", nargs="+", type=float)
    input_group.add_argument("--x-file")
    parser.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    parser.add_argument("--compute-dtype", default="float64", choices=("float32", "float64"))
    parser.add_argument("--torch-file")
    parser.add_argument("--ascendc-file")
    parser.add_argument("--compare-torch", action="store_true")
    args = parser.parse_args(argv)

    io_dtype = parse_dtype(args.dtype)
    compute_dtype = parse_dtype(args.compute_dtype)
    x = np.asarray(args.x, dtype=io_dtype) if args.x is not None else load_array(args.x_file, io_dtype)
    truth = laguerre_polynomial_l_numpy(x, args.n, compute_dtype=compute_dtype, output_dtype=compute_dtype)

    print(format_array("x", x))
    print(format_array("numpy_truth", truth))

    comparisons = []
    if args.compare_torch:
        comparisons.append(("torch", maybe_compute_torch(x.astype(io_dtype), args.n, args.dtype)))
    if args.torch_file:
        comparisons.append(("torch_file", load_array(args.torch_file, io_dtype)))
    if args.ascendc_file:
        comparisons.append(("ascendc", load_array(args.ascendc_file, io_dtype)))

    for name, actual in comparisons:
        summary = compute_error_summary(truth, np.asarray(actual, dtype=compute_dtype))
        print(format_array(name, actual))
        print(format_array(f"{name}_abs_err", summary["abs_err"]))
        print(format_array(f"{name}_rel_err", summary["rel_err"]))
        print(f"{name}_max_abs_err={summary['max_abs_err']}, index={summary['max_abs_err_index']}")
        print(f"{name}_max_rel_err={summary['max_rel_err']}, index={summary['max_rel_err_index']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: 运行测试，确认全部通过**

Run:
```bash
python3 -m unittest discover -s tests/autofuse/v35/tools -p 'test_*.py' -v
```

Expected:
```text
OK
```

- [ ] **Step 5: 用真实命令做一次脚本 smoke verify**

Run:
```bash
python3 tests/autofuse/v35/tools/compare_laguerre_truth.py --n 4 --x -3.0 -0.5 0.25 1.0 2.0 --compare-torch
```

Expected:
```text
numpy_truth=...
torch=...
torch_max_abs_err=...
```

- [ ] **Step 6: 提交实现**

```bash
git add tests/autofuse/v35/tools/compare_laguerre_truth.py tests/autofuse/v35/tools/test_compare_laguerre_truth.py docs/superpowers/plans/2026-04-20-laguerre-numpy-truth.md
git commit -m "feat: add laguerre numpy truth compare tool"
```
