#!/usr/bin/env python3
"""Build portable_add_custom kernel artifacts via Triton-Ascend compile flow."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _collect_artifacts(output_dir: Path) -> list[Path]:
    artifacts: list[Path] = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name == "kernel_artifacts.txt":
            continue
        artifacts.append(path)
    return artifacts


def _write_manifest(output_dir: Path, artifacts: list[Path]) -> Path:
    manifest = output_dir / "kernel_artifacts.txt"
    lines = [str(path.relative_to(output_dir)) for path in artifacts]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _compile_triton_add_kernel(output_dir: Path) -> None:
    # 延迟导入，便于给出更明确的依赖错误提示
    try:
        import triton
        import triton.language as tl
    except Exception as exc:
        raise RuntimeError(
            "Triton 依赖不可用，请确认已安装 triton-ascend / triton.language。"
        ) from exc

    try:
        import torch  # noqa: F401
        import torch_npu  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "Torch/NPU 依赖不可用，请确认已安装 torch 与 torch_npu。"
        ) from exc

    @triton.jit
    def add_kernel(
        x_ptr,
        y_ptr,
        output_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        output = x + y
        tl.store(output_ptr + offsets, output, mask=mask)

    source = triton.compiler.ASTSource(
        fn=add_kernel,
        signature={
            "x_ptr": "*fp32",
            "y_ptr": "*fp32",
            "output_ptr": "*fp32",
            "n_elements": "i32",
        },
        constants={"BLOCK_SIZE": 1024},
    )

    old_cwd = Path.cwd()
    try:
        os.chdir(output_dir)
        os.environ.setdefault("TRITON_CACHE_DIR", str(output_dir))
        triton.compile(source)
    finally:
        os.chdir(old_cwd)


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    output_dir = project_dir / "output" / "kernel"
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        _compile_triton_add_kernel(output_dir)
    except Exception as exc:
        print(f"[ERROR] Triton kernel compile failed: {exc}", file=sys.stderr)
        print("[HINT] 请先 source CANN 环境并确认 torch_npu/triton-ascend 可用。", file=sys.stderr)
        return 1

    artifacts = _collect_artifacts(output_dir)
    if not artifacts:
        print("[ERROR] Triton compile finished but no kernel artifact found in output/kernel.", file=sys.stderr)
        print("[HINT] 请检查 TRITON_CACHE_DIR 与 triton-ascend 编译输出配置。", file=sys.stderr)
        return 2

    manifest = _write_manifest(output_dir, artifacts)
    print("[INFO] Kernel artifacts:")
    for item in artifacts:
        print(f"  - {item.relative_to(output_dir)}")
    print(f"[INFO] Artifact manifest generated: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
