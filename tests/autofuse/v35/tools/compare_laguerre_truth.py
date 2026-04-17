#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np


DTYPE_MAP = {
    "float32": np.float32,
    "float64": np.float64,
}


def parse_dtype(dtype_name):
  if dtype_name not in DTYPE_MAP:
    raise ValueError(f"unsupported dtype: {dtype_name}")
  return DTYPE_MAP[dtype_name]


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
      numer = ((coef - x_arr) * curr) - (np.asarray(k, dtype=compute_dtype) * prev)
      curr, prev = numer / np.asarray(k + 1, dtype=compute_dtype), curr
    result = curr

  if output_dtype is not None:
    return result.astype(output_dtype)
  return result


def load_array(path, dtype):
  file_path = Path(path)
  suffix = file_path.suffix.lower()
  if suffix == ".npy":
    return np.asarray(np.load(file_path), dtype=dtype)
  if suffix == ".txt":
    return np.atleast_1d(np.loadtxt(file_path, dtype=dtype))
  if suffix == ".bin":
    return np.fromfile(file_path, dtype=dtype)
  raise ValueError(f"unsupported file format: {file_path}")


def compute_error_summary(truth, actual, eps=1.0e-12):
  truth_arr = np.asarray(truth, dtype=np.float64)
  actual_arr = np.asarray(actual, dtype=np.float64)
  if truth_arr.shape != actual_arr.shape:
    raise ValueError(f"shape mismatch: truth={truth_arr.shape}, actual={actual_arr.shape}")

  abs_err = np.abs(actual_arr - truth_arr)
  rel_err = abs_err / np.maximum(np.abs(truth_arr), eps)
  if abs_err.size == 0:
    return {
        "abs_err": abs_err,
        "rel_err": rel_err,
        "max_abs_err": 0.0,
        "max_abs_err_index": -1,
        "max_rel_err": 0.0,
        "max_rel_err_index": -1,
    }

  max_abs_idx = int(np.argmax(abs_err))
  max_rel_idx = int(np.argmax(rel_err))
  return {
      "abs_err": abs_err,
      "rel_err": rel_err,
      "max_abs_err": float(abs_err[max_abs_idx]),
      "max_abs_err_index": max_abs_idx,
      "max_rel_err": float(rel_err[max_rel_idx]),
      "max_rel_err_index": max_rel_idx,
  }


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
  array = np.asarray(value)
  return f"{name}={np.array2string(array, separator=', ')}"


def print_comparison(name, actual, truth):
  summary = compute_error_summary(truth, actual)
  print(format_array(name, actual))
  print(format_array(f"{name}_abs_err", summary["abs_err"]))
  print(format_array(f"{name}_rel_err", summary["rel_err"]))
  print(f"{name}_max_abs_err={summary['max_abs_err']}, index={summary['max_abs_err_index']}")
  print(f"{name}_max_rel_err={summary['max_rel_err']}, index={summary['max_rel_err_index']}")


def build_arg_parser():
  parser = argparse.ArgumentParser(description="Compare Laguerre polynomial L truth values.")
  parser.add_argument("--n", required=True, type=int)
  input_group = parser.add_mutually_exclusive_group(required=True)
  input_group.add_argument("--x", nargs="+", type=float)
  input_group.add_argument("--x-file")
  parser.add_argument("--dtype", default="float32", choices=tuple(DTYPE_MAP))
  parser.add_argument("--compute-dtype", default="float64", choices=tuple(DTYPE_MAP))
  parser.add_argument("--torch-file")
  parser.add_argument("--ascendc-file")
  parser.add_argument("--compare-torch", action="store_true")
  return parser


def main(argv=None):
  parser = build_arg_parser()
  args = parser.parse_args(argv)

  io_dtype = parse_dtype(args.dtype)
  compute_dtype = parse_dtype(args.compute_dtype)

  if args.x is not None:
    x = np.asarray(args.x, dtype=io_dtype)
  else:
    x = load_array(args.x_file, io_dtype)

  truth = laguerre_polynomial_l_numpy(x, args.n, compute_dtype=compute_dtype, output_dtype=compute_dtype)
  print(format_array("x", x))
  print(format_array("numpy_truth", truth))

  if args.compare_torch:
    print_comparison("torch", maybe_compute_torch(x, args.n, args.dtype), truth)
  if args.torch_file:
    print_comparison("torch_file", load_array(args.torch_file, io_dtype), truth)
  if args.ascendc_file:
    print_comparison("ascendc", load_array(args.ascendc_file, io_dtype), truth)

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
