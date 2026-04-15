"""Spike-only bridge for validating whether Inductor can reuse TF PGO orchestration.
This file is intentionally temporary and should be deleted or absorbed by PGO Core in scheme A.
"""
# SPIKE_ONLY: Must be removed or absorbed into PGO Core when scheme A starts.

import os
from typing import Optional

from .asc_codegen_compile import (
    pgo_compile,
    pgo_program_exec,
    pgo_get_mspti_config,
)
from .compile_adapter import pgo_generate_config, get_pgo_topn
from asc_op_compile_base.common.platform.platform_info import get_soc_spec


SPIKE_REMOVE_POINTS = [
    "compile_adapter.get_inductor_pgo_spike_flag",
    "ascendc_compile.maybe_generate_spike_config",
    "inductor_pgo_spike.run_inductor_pgo_spike",
]


def spike_get_pgo_dir(temp_dir, graph_name):
    pgo_dir = os.path.join(temp_dir, "..", "..", "pgo")
    os.makedirs(pgo_dir, exist_ok=True)
    return os.path.abspath(pgo_dir)


def spike_build_pgo_exec_params(*, device_id, vector_core_num, ub_size, kernel_name):
    return {
        "device_id": str(device_id),
        "aiv_num": str(vector_core_num),
        "ub_size": str(ub_size),
        "kernel_name": kernel_name,
    }


def run_inductor_pgo_spike(*, temp_dir: str, argv, graph_name: str, kernel_name: str,
                           output_file: str) -> Optional[str]:
    """Spike only: bridge Inductor artifacts into TF-style PGO flow.

    Returns:
        config_file path on success, None on failure.
    """
    mspti_cfg = pgo_get_mspti_config()
    if mspti_cfg is None:
        return None
    mspti_dir, mspti_so_list, mspti_link_flags = mspti_cfg

    host_build_dir = os.path.join(temp_dir, "host")
    pgo_dir = spike_get_pgo_dir(temp_dir, graph_name)

    pgo_binary = pgo_compile(graph_name=graph_name, host_build_dir=host_build_dir,
                             mspti_dir=mspti_dir, mspti_link_flags=mspti_link_flags)
    if pgo_binary is None:
        return None

    exec_params = spike_build_pgo_exec_params(
        device_id=0,
        vector_core_num=int(get_soc_spec('vector_core_cnt')),
        ub_size=int(get_soc_spec('ub_size')),
        kernel_name=kernel_name,
    )
    ok = pgo_program_exec(temp_dir=temp_dir, exec_type=0, mspti_so_list=mspti_so_list,
                          pgo_exec_params=exec_params)
    if not ok:
        return None

    search_path = os.path.join(pgo_dir, f"{graph_name}_search.txt")
    config_path = os.path.join(pgo_dir, f"{graph_name}_config.txt")
    pgo_generate_config(search_path, config_path, get_pgo_topn())
    return config_path if os.path.exists(config_path) else None
