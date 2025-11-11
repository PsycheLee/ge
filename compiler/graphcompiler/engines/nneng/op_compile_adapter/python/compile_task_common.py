#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# Copyright 2019-2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
task base and utils
"""
# 'pylint: disable=too-many-lines,import-error, ungrouped-imports
import os
import sys
import stat
import json
import traceback
import importlib
import warnings
import inspect
from te_fusion import log_util as te_log
import tbe.common.utils.log as logger
from tbe.common.platform.platform_info import set_platform_info_res
from tbe.common.platform.platform_info import set_soc_spec
from tbe.common.platform.platform_info import set_core_num_by_core_type


class OpTask:
    """
    Base class of various parallel task
    """

    def __init__(self, timeout_ms=2000):
        self._timeout_ms = timeout_ms
        self._data_sync_count = {}
        self.l1size = -1
        self.res = []
        self.pidfrom = 0

    def check_need_sync(self, pidfrom=None):
        """
        check if need to sync data before do this op task
        :return:
        """
        if pidfrom is None:
            return self._data_sync_count

        return self._data_sync_count.get(pidfrom, 0)

    def set_data_sync_count(self, count):
        """
        set the exactly number of data need to sync
        :param count:
        :return:
        """
        self._data_sync_count = count

    def set_l1size(self, l1size):
        """
        set l1 size when compile op
        :param count:
        :return:
        """
        self.l1size = l1size

    def run(self):
        """
        should overide in sub class
        """


class FusionManager(object):
    """Manage computes which are registered
    Save and call compute function by their registered key
    """
    def __init__(self):
        """init"""
        self._build_cfg = "enable"
        self._current_op_pattern = "Opaque"
        self._pass_opt_list = "invalid"
        self._current_op_name = ""
        self._current_op_func_name = ""
        self._op_build_type = {}
        self.tik_build_config = {}
        self._op_args = {}
        self.fusion_build_config = {}
        self._op_kwds = {}

    def clear(self):
        """clear"""
        self.__init__()

    def register(self, register_name):
        """Register compute

        Parameters
        ----------
        register_name : string
            register_name to call compute.

        Returns
        -------
        """
        warnings.warn("te_fusion.single_op_compile.single_op_compile.register is deprecated,"
                      "please replace it with tbe.common.register.register_op_compute",
                      DeprecationWarning, stacklevel=2)
        import tbe.common.register
        return tbe.common.register.register_op_compute(register_name, op_mode="static", support_fusion=True)

    def get_op_compute_func(self, register_name):
        """get op compute function
        Parameters
        ----------
        register_name : string
            compute_name to call compute.
        Returns
        -------
            op compute function
        """
        warnings.warn("te_fusion.single_op_compile.single_op_compile.get_op_compute_func is deprecated,"
                      "please replace it with tbe.common.register.get_op_compute",
                      DeprecationWarning, stacklevel=2)
        import tbe.common.register
        op_compute = tbe.common.register.get_op_compute(register_name, op_mode="static")
        if op_compute is not None:
            return op_compute.get_func()
        return None

    def get_op_compute(self, register_name, *args, **kwds):
        """Get op compute

        Parameters
        ----------
        register_name : string
            register_name to call func.
        *args, **kwds
            op_params.

        Returns
        -------
        op_compute : compute
            compute corresponding to the compute_name.
        """
        return self._op_compute[register_name](*args, **kwds)

    def set_current_op_name(self, op_name):
        """Set current op_name

        Parameters
        ----------
        op_name : string
            update current op_name to save op_params.
        """
        self._current_op_name = op_name


    def set_op_params(self, *args, **kwds):
        """Set current op_name's op_params

        Parameters
        ----------
        *args, **kwds
            save current op_name's op_params.
        """
        self._op_args[self._current_op_name] = args
        self._op_kwds[self._current_op_name] = kwds


    def set_op_build_type(self, args_type):
        """Get current op_name's build type, it is singlebuild or prebuild

        Parameters
        ----------
        args_type : string
            singlebuild or prebuild
        """
        self._op_build_type[self._current_op_name] = args_type

    def get_op_build_type(self, register_name):
        """Get current op_name's build type

        Parameters
        ----------
        register_name : string
            key to get build type

        Returns
        -------
        args
            current op_name's build type.
        """
        if register_name in self._op_build_type:
            return self._op_build_type[register_name]
        return ""

    def set_op_res(self, res):
        """Get current op_name's build type, it is singlebuild or prebuild

        Parameters
        ----------
        args_type : string
            singlebuild or prebuild
        """
        import tbe.common.rl_bank.bank_manager as bank_manager
        bank_manager.set_op_res(res)
        warnings.warn("single_op_compile.set_op_res is expired, please replace it with bank_manager.set_op_res",
                      DeprecationWarning, stacklevel=2)

    def set_tensor_list(self, tensor_list):
        """save tensor_list

        Parameters
        ----------
        args_type : list
            tensor_list
        """
        import tbe.common.rl_bank.bank_manager as bank_manager
        bank_manager.set_tensor_list(tensor_list)
        warnings.warn("single_op_compile.set_tensor_list is expired, "
                      "please replace it with bank_manager.set_tensor_list", DeprecationWarning, stacklevel=2)

    def set_tik_tensor(self, input_tensor, output):
        """Save tik op input&output tensor

        Parameters
        ----------
        input_tensor : tik input tensor
        output : tik output tensor
        """
        import tbe.common.rl_bank.bank_manager as bank_manager
        bank_manager.set_tik_tensor(input_tensor, output)
        warnings.warn("single_op_compile.set_tik_tensor is expired, "
                      "please replace it with bank_manager.set_tik_tensor", DeprecationWarning, stacklevel=2)

    def set_cheque_list(self, cheque_list):
        """Save RL cheque_list

        Parameters
        ----------
        cheque_list : RL cheque_list
        """
        import tbe.common.rl_bank.bank_manager as bank_manager
        bank_manager.set_cheque_list(cheque_list)
        warnings.warn("single_op_compile.set_cheque_list is expired, "
                      "please replace it with bank_manager.set_cheque_list", DeprecationWarning, stacklevel=2)

    def clear_res_index(self):
        """clear RL res_index

        Parameters
        ----------
        """
        import tbe.common.rl_bank.bank_manager as bank_manager
        bank_manager.clear_res_index()
        warnings.warn("single_op_compile.clear_res_index is expired, "
                      "please replace it with bank_manager.clear_res_index", DeprecationWarning, stacklevel=2)

    def clear_cheque_list(self):
        """clear RL cheque_list

        Parameters
        ----------
        """
        import tbe.common.rl_bank.bank_manager as bank_manager
        bank_manager.clear_cheque_list()
        warnings.warn("single_op_compile.clear_cheque_list is expired,"
                      "please replace it with bank_manager.clear_cheque_list",
                      DeprecationWarning, stacklevel=2)

    def get_op_res(self, key):
        """Get current op_name's build type

        Parameters
        ----------
        register_name : string
            key to get build type

        Returns
        -------
        args
            current op_name's build type.
        """
        warnings.warn("single_op_compile.get_op_res is expired, please replace it with bank_manager.get_op_res",
                      DeprecationWarning, stacklevel=2)
        import tbe.common.rl_bank.bank_manager as bank_manager
        return bank_manager.get_op_res(key)

    def get_tik_tensor(self, key):
        """Get tik op input&output tensor

        Parameters
        ----------

        Returns
        -------
        args
            none
        """
        warnings.warn("single_op_compile.get_tik_tensor is expired, please replace it with bank_manager.get_tik_tensor",
                      DeprecationWarning, stacklevel=2)
        import tbe.common.rl_bank.bank_manager as bank_manager
        return bank_manager.get_tik_tensor(key)

    def get_cheque_list(self, res_index=None):
        """Get RL cheque_list

        Parameters
        ----------
        res_index:
        Returns
        -------
        args
            none
        """
        warnings.warn("single_op_compile.get_cheque_list is expired, "
                      "please replace it with bank_manager.get_cheque_list", DeprecationWarning, stacklevel=2)
        import tbe.common.rl_bank.bank_manager as bank_manager
        return bank_manager.get_cheque_list(res_index)

    def get_res_index(self):
        """Get RL res_index

        Parameters
        ----------
        Returns
        -------
        args
            none
        """
        warnings.warn("single_op_compile.get_res_index is expired, please replace it with bank_manager.get_res_index",
                      DeprecationWarning, stacklevel=2)
        import tbe.common.rl_bank.bank_manager as bank_manager
        return bank_manager.get_res_index()


    def get_op_args(self, op_name):
        """Get current op_name's op_args

        Parameters
        ----------
        op_name : string
            key to get op_args

        Returns
        -------
        args
            save current op_name's op_args.
        """
        return self._op_args[op_name]

    def init_current_op_pattern(self):
        """Init current op's pattern"""

        self._current_op_pattern = "Opaque"

    def set_current_op_pattern(self, op_pattern):
        """Set current op's pattern

        Parameters
        ----------
        op_pattern : string
            current single op's pattern.
        """
        self._current_op_pattern = op_pattern

    def get_current_op_pattern(self):
        """Get current single op's pattern

        Returns
        ----------
        op_pattern : string
            current single op's pattern.
        """
        return self._current_op_pattern

    def set_current_op_func_name(self, op_func_name):
        """Set current op's func name

        Parameters
        ----------
        op_func_name : string
            current single op's func name.
        """
        self._current_op_func_name = op_func_name

    def get_current_op_func_name(self):
        """Get current single op's func name

        Returns
        ----------
        op_func_name : string
            current single op's func name.
        """
        return self._current_op_func_name

    def get_fuse_info(self):
        """Check whether this op will be fused

        Returns
        ----------
        True : bool
            this op will be fused
        False : bool
            this op will not be fused
        """
        if self._current_op_name \
                and self._current_op_func_name:
            return True
        return False

    def set_lic_pass_opt_list(self, op_type, pass_opt_list):
        """
        :param op_type:
        :param pass_opt_list:
        :return:
        """
        if pass_opt_list == "invalid":
            logger.debug("set_lic_pass_opt_list, pass_opt_list is invalid, op_type:%s", op_type)
            return

        import tbe.common.register
        db_value = tbe.common.register.get_fusion_buildcfg(op_type)
        if db_value == pass_opt_list:
            logger.debug("set_lic_pass_opt_list, newer is same with old:%s, op_type:%s", pass_opt_list, op_type)
            return
        logger.info("set_lic_pass_opt_list key:%s, val:%s", op_type, pass_opt_list)
        tbe.common.register.set_fusion_buildcfg(op_type, {"lic_params":pass_opt_list})
        self._pass_opt_list = pass_opt_list

    def set_build_cfg(self, op_build_cfg):
        """Set current op's build switch

        Parameters
        ----------
        op_pattern : string
            current single op's switch.
        """
        from tbe.common.buildcfg import set_current_build_config
        if op_build_cfg == "enable":
            set_current_build_config("enable_op_prebuild", False)
        else:
            set_current_build_config("enable_op_prebuild", True)

    def get_build_cfg(self):
        """Get current single op's switch

        Returns
        ----------
        op_pattern : string
            current single op's switch.
        """
        warnings.warn("te_fusion.single_op_compile.get_build_cfg is deprecated,"
                      "please replace it with tbe.common.buildcfg.get_current_build_config",
                      DeprecationWarning, stacklevel=2)
        from tbe.common.buildcfg import get_current_build_config
        enable_op_prebuild = get_current_build_config("enable_op_prebuild")
        if enable_op_prebuild:
            return "disable"
        else:
            return "enable"


# 'pylint: disable=invalid-name
# Singleton for managing all registered compute
fusion_manager = FusionManager()


def init_platform_info(dict_ops):
    platform_info = {}
    info_key = ['cube_core_cnt', 'ai_core_cnt', 'vector_core_cnt', 'memory_size', 'l2_size', 'l0_a_size',
                'l0_b_size', 'l0_c_size', 'l1_size', 'ddr_rate', 'l2_rate']
    for key in info_key:
        value = dict_ops.get(key, None)
        if value is not None and value != "":
            platform_info[key] = value
    return platform_info


def set_soc_info_before_compile(options):
    """
    Set core type for this compilation process.
    There is a L1 fusion problem on lhisi platform when invoking
    set_current_compile_soc_info. So only do this operation for
    specific soc.
    :param options: soc info which will be passed to tbe compiler
    :return: void
    """
    soc_version = options["socVersion"]
    logger.info("start to set_soc_info_before_compile, socVersion is [%s]", soc_version)
    if soc_version in ('OPTG', 'TsnsC'):
        return
    core_type = options.get("coreType", "")

    if core_type == "":
        ori_core_type = get_soc_spec("AICORE_TYPE")
        core_type = ori_core_type
    set_soc_spec(str(core_type))
    device_id = options.get('device_id', None)
    # Since no device_id is provided for offline mode, here provide a default value for device_id.
    if device_id is None or device_id == "":
        device_id = '0'
    try:
        platform_info = init_platform_info(options)
        set_platform_info_res(int(device_id), platform_info)
    except Exception:
        logger.info("device id is not integer.")
    logger.info("set core num by core type[%s]", core_type)
    set_core_num_by_core_type(core_type)


def set_current_op_name(op_name):
    """Set current op_name, external interface for C call python

    Parameters
    ----------
    op_name : string
        update current op_name to save op_params.

    Returns
    -------
    succ_flag : boolean
        end of execution
    """
    fusion_manager.set_current_op_name(op_name)


def set_current_op_func_name(op_func_name):
    """Set current op's func name, external interface for C call python

    Parameters
    ----------
    op_func_name : string
        current single op's func name.

    Returns
    -------
    succ_flag : boolean
        end of execution
    """
    fusion_manager.set_current_op_func_name(op_func_name)


def set_op_params(*args, **kwds):
    """Set current name's op_params, external interface for C call python

    Parameters
    ----------
    *args, **kwds
        save current op_name's op_params.

    Returns
    -------
    succ_flag : boolean
        end of execution
    """
    fusion_manager.set_op_params(*args, **kwds)


def set_op_build_type(args_type):
    """Get current op_name's build type

    Parameters
    ----------
    args_type : string
        build type need to be set
    """
    fusion_manager.set_op_build_type(args_type)


def get_op_build_type(register_name):
    """Get current op_name's op_args

    Parameters
    ----------
    register_name : string
        key to get build type

    Returns
    -------
    args
        return current op_name's build type.
    """
    return fusion_manager.get_op_build_type(register_name)


def set_op_res(res_val):
    """Get current op_name's build type

    Parameters
    ----------
    args_type : string
        build type need to be set
    """
    import tbe.common.rl_bank.bank_manager as bank_manager
    bank_manager.set_op_res(res_val)
    warnings.warn("fusion_manager.set_op_res is expired, please replace it with bank_manager.set_op_res",
                  DeprecationWarning, stacklevel=2)


def set_tensor_list(tensor_list):
    """save tensor_list

    Parameters
    ----------
    args_type : list
        tensor_list need to save
    """
    import tbe.common.rl_bank.bank_manager as bank_manager
    bank_manager.set_tensor_list(tensor_list)
    warnings.warn("fusion_manager.set_tensor_list is expired, please replace it with bank_manager.set_tensor_list",
                  DeprecationWarning, stacklevel=2)


def set_tik_tensor(input_tensor, output):
    """save tik_tensor

    Parameters
    ----------
    input_tensor : tik input tensor
    output : tik output tensor
    """
    import tbe.common.rl_bank.bank_manager as bank_manager
    bank_manager.set_tik_tensor(input_tensor, output)
    warnings.warn("fusion_manager.set_tik_tensor is expired, please replace it with bank_manager.set_tik_tensor",
                  DeprecationWarning, stacklevel=2)


def set_cheque_list(cheque_list):
    """Save RL cheque_list

    Parameters
    ----------
    cheque_list : RL cheque_list
    """
    import tbe.common.rl_bank.bank_manager as bank_manager
    bank_manager.set_cheque_list(cheque_list)
    warnings.warn("fusion_manager.set_cheque_list is expired, please replace it with bank_manager.set_cheque_list",
                  DeprecationWarning, stacklevel=2)


def clear_cheque_list():
    """clear RL cheque_list

    Parameters
    ----------
    """
    import tbe.common.rl_bank.bank_manager as bank_manager
    bank_manager.clear_cheque_list()
    warnings.warn("fusion_manager.clear_cheque_list is expired, please replace it with bank_manager.clear_cheque_list",
                  DeprecationWarning, stacklevel=2)


def clear_res_index():
    """clear RL res_index

    Parameters
    ----------
    """
    import tbe.common.rl_bank.bank_manager as bank_manager
    bank_manager.clear_res_index()
    warnings.warn("fusion_manager.clear_res_index is expired, please replace it with bank_manager.clear_res_index",
                  DeprecationWarning, stacklevel=2)


def get_op_res(key):
    """Get current op_name's op_args

    Parameters
    ----------
    register_name : string
        key to get build type

    Returns
    -------
    args
        return current op_name's build type.
    """
    import tbe.common.rl_bank.bank_manager as bank_manager
    warnings.warn("fusion_manager.get_op_res is expired, please replace it with bank_manager.get_op_res",
                  DeprecationWarning, stacklevel=2)
    return bank_manager.get_op_res(key)


def get_tik_tensor(key):
    """Get tik op input&output tensor

    Parameters
    ----------

    Returns
    -------
    args
        none
    """
    import tbe.common.rl_bank.bank_manager as bank_manager
    warnings.warn("fusion_manager.get_tik_tensor is expired, please replace it with bank_manager.get_tik_tensor",
                  DeprecationWarning, stacklevel=2)
    return bank_manager.get_tik_tensor(key)


def get_cheque_list(res_index=None):
    """Get RL cheque_list

    Parameters
    ----------
    res_index:
    Returns
    -------
    args
        none
    """
    import tbe.common.rl_bank.bank_manager as bank_manager
    warnings.warn("fusion_manager.get_cheque_list is expired, please replace it with bank_manager.get_cheque_list",
                  DeprecationWarning, stacklevel=2)
    return bank_manager.get_cheque_list(res_index)


def get_res_index():
    """Get RL res_index

    Parameters
    ----------
    Returns
    -------
    args
        none
    """
    import tbe.common.rl_bank.bank_manager as bank_manager
    warnings.warn("fusion_manager.get_res_index is expired, please replace it with bank_manager.get_res_index",
                  DeprecationWarning, stacklevel=2)
    return bank_manager.get_res_index()


def op_build_cfg_en():
    """Set current name's op_params, enable  build .o

    Parameters
    ----------

    Returns
    -------
    succ_flag : boolean
        end of execution
    """
    fusion_manager.set_build_cfg("enable")


def op_build_cfg_dis():
    """Set current name's op_params, disable build .o

    Parameters
    ----------

    Returns
    -------
    succ_flag : boolean
        end of execution
    """
    fusion_manager.set_build_cfg("disable")


def set_lic_pass_opt_list(optype, pass_opt_list):
    return fusion_manager.set_lic_pass_opt_list(optype, pass_opt_list)


def get_build_cfg():
    """Get current name's op_params, build .o or not

    Parameters
    ----------

    Returns
    -------
    succ_flag : boolean
        end of execution
    """
    return fusion_manager.get_build_cfg()


def init_op_pattern():
    """init current name's pattern

    Parameters
    ----------

    Returns
    -------
    op pattern value
        end of execution
    """
    fusion_manager.init_current_op_pattern()


def get_op_pattern():
    """Get current name's pattern

    Parameters
    ----------

    Returns
    -------
    op pattern value
        end of execution
    """
    return fusion_manager.get_current_op_pattern()


def get_op_impl_mode_args(op_func, op_impl_mode):
    if op_impl_mode is not None and len(op_impl_mode) > 0:
        impl_mode_arg = inspect.signature(op_func).parameters.get('impl_mode', None)
        if impl_mode_arg is not None and \
                impl_mode_arg.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            return {'impl_mode': op_impl_mode}
    return {}


class OpImplPolicy:
    bank_path_kwargs = {}
    op_impl_mode_dict = {}


def add_context_param(context, param_dict):
    """
    add conetxt param
    """
    if context is None or param_dict is None:
        return
    for key in param_dict.keys():
        context.add_addition(key, param_dict[key])


def get_op_compute_func(register_name):
    """get op compute function
    Parameters
    ----------
    register_name : string
        compute_name to call compute.
    Returns
    -------
        op compute function
    """
    import tbe.common.register
    op_compute = tbe.common.register.get_op_compute(register_name, op_mode="static")
    if op_compute is not None:
        return op_compute.get_func()
    return None


def get_tbe_debug_level(op_debug_level):
    tbe_debug_level = 0
    if op_debug_level is None or op_debug_level == "":
        return tbe_debug_level
    tbe_debug_level = int(op_debug_level)
    if tbe_debug_level == 3 or tbe_debug_level == 4:
        return 0
    else:
        return tbe_debug_level


def import_dyn_op_module(op_node):
    """
    imort op py module if necessary.
    return op func
    """
    import tbe.common.register as tbe_register
    py_module_path = op_node.get('py_module_path', '')
    if py_module_path != '' and py_module_path not in sys.path:
        sys.path.append(py_module_path)

    module_name = None
    try:
        module_name = op_node.get('module_name', '')
        if module_name != '':
            dyn_op_module = module_name
            if 'dynamic' not in dyn_op_module:
                dyn_op_module = module_name.split('.')
                dyn_op_module[-1] = 'dynamic'
                dyn_op_module = '.'.join(dyn_op_module)
            importlib.import_module(dyn_op_module)
            op_type = op_node['type']
            return tbe_register.get_op_compute(op_type)
        return None
    except Exception:
        msg = traceback.format_exception_only(sys.exc_info()[0],
                                              sys.exc_info()[1])
        logger.warn("import_dyn_op_module module=%s failed, reason: %s", module_name, msg)
        return None


def import_op_module(op_node):
    """
    imort op py module if necessary.
    return op func
    """
    py_module_path = op_node.get('py_module_path', '')
    if py_module_path != '' and py_module_path not in sys.path:
        sys.path.append(py_module_path)

    module_name = None
    try:
        module_name = op_node.get('module_name', '')
        if module_name != '':
            opm = importlib.import_module(module_name)
            opfunc = getattr(opm, op_node["func_name"])
            return opfunc
        return None
    except Exception:
        msg = traceback.format_exception_only(sys.exc_info()[0],
                                              sys.exc_info()[1])
        logger.warn("import_op_module module=%s failed, reason: %s", module_name, msg)
        return None


def get_compute_func(op_node):
    import tbe.common.register as tbe_register
    is_dyn_impl = False
    if "is_dynamic_impl" in op_node.keys():
        is_dyn_impl = op_node["is_dynamic_impl"]
    if is_dyn_impl:
        op_type = op_node["type"]
        op_compute = tbe_register.get_op_compute(op_type)
        if op_compute is None:
            op_compute = import_dyn_op_module(op_node)
        if op_compute is None:
            return None
        else:
            return op_compute.get_func()
    else:
        func_name = op_node["func_name"]
        op_compute_func = get_op_compute_func(func_name)
        if op_compute_func is None:
            import_op_module(op_node)
            op_compute_func = get_op_compute_func(func_name)
        return op_compute_func


def is_no_need_trans_bool(op_type):
    from tbe.common.register import operation_func_mgr
    if operation_func_mgr is not None:
        return operation_func_mgr.is_no_need_trans_bool_to_s8(op_type)
    return False


def tensor_bool_to_int8(tensor_desc):
    if isinstance(tensor_desc, (list, tuple)):
        for desc in tensor_desc:
            if desc is None:
                continue
            dtype_str = desc.get("dtype")
            if dtype_str == "bool":
                desc["dtype"] = "int8"
    else:
        if tensor_desc is not None:
            dtype_str = tensor_desc.get("dtype")
            if dtype_str == "bool":
                tensor_desc["dtype"] = "int8"


def trans_bool_to_int8(op_type, inputs, outputs):
    if is_no_need_trans_bool(op_type):
        return
    import itertools
    for tensor_desc in itertools.chain(inputs, outputs):
        tensor_bool_to_int8(tensor_desc)


def trans_bool_to_int8_op_list(op_list):
    for op_node in op_list:
        if op_node["type"] == "Data":
            continue
        op_compute_func = get_compute_func(op_node)
        if op_compute_func is None:
            logger.warn("Node[%s, %s] has not register compute, default trans bool to int8." %
                        (op_node["name"], op_node["type"]))
        if is_no_need_trans_bool(op_node["type"]):
            continue
        trans_bool_to_int8(op_node["type"], op_node["input_desc"], op_node["output_desc"])


def compile_kernel_fusion(json_str):
    json_data = json.loads(json_str)
    task_info = json_data.get("task_info")

    from tbe.tvm.driver.cce_build_module import task_fusion
    import tbe.common.context.op_context as op_context
    with op_context.OpContext(""):
        te_log.tefusion_log_full(te_log.LogLevel.INFO, "Start to call task_fusion, task_info is %s", str(task_info))
        task_fusion(task_info)
        json_file_path = op_context.get_context().get_build_res("json_file_path")
        logger.info("End to call task_fusion, json_file_path is %s", json_file_path)
    build_res = {"json_file_path": json_file_path}
    return build_res


def set_kernel_meta_parent_dir(kwargs):
    """set kernel_meta parent dir

    """
    if not isinstance(kwargs, dict):
        return

    op_debug_dir_str = kwargs.get('op_debug_dir', '.')
    if op_debug_dir_str is (None or ""):
        return

    kernel_meta_dir = op_debug_dir_str
    if not os.path.exists(kernel_meta_dir):
        try:
            os.makedirs(kernel_meta_dir, stat.S_IRWXU + stat.S_IRGRP + stat.S_IXGRP)
        except FileExistsError:
            pass
    kwargs['op_debug_dir'] = kernel_meta_dir
    return


def check_valid_core_type(build_type, core_type):
    logger.debug("core type: %s, build_type: %s ", core_type, str(build_type))
    if core_type in ("AiCore", "VectorCore", "MIX_VECTOR_CORE", "MIX_AICORE", None):
        if core_type is None and build_type != 0:
            logger.error("Unsupported core type: %s, build_type: %s ", core_type, str(build_type))
            raise RuntimeError("core type can't be None")
    elif (core_type == "Default") and build_type == 0:
        logger.warn("prebuild core type: %s.", core_type)
    else:
        logger.error("Unsupported core type: %s", core_type)
        raise RuntimeError("Unsupported core type: %s" % core_type)


def check_and_get_l1_fusion(l1_fusion):
    # check l1_fusion
    if l1_fusion is None:
        l1_fusion = ""
    elif l1_fusion is True:
        l1_fusion = "true"
    elif l1_fusion is False:
        l1_fusion = "false"
    elif l1_fusion in ("True", "False", "TRUE", "FALSE", "true", "false", ""):
        l1_fusion = l1_fusion.lower()
    else:
        raise RuntimeError("Unsupported l1_fusion: %s" % l1_fusion)

    return l1_fusion


def set_vector_fp_ceiling(kwargs):
    """
    set set_vector_fp_ceiling:

    the op compile args : -cce-aicore-fp-ceiling {0, 1, 2}
    """
    if not isinstance(kwargs, dict):
        return
    vector_fp_ceiling_str = kwargs.get('vector_fp_ceiling', '2')
    if vector_fp_ceiling_str is (None or ""):
        return
    vector_fp_ceiling_strs = ('0', '1', '2')
    if vector_fp_ceiling_str not in vector_fp_ceiling_strs:
        raise RuntimeError("Unsupported vector_fp_ceiling, it must be "
                           "one of ('0', '1', '2') and the data type "
                           "must be string ")
    vector_fp_ceiling_int = int(vector_fp_ceiling_str)
    kwargs['vector_fp_ceiling'] = vector_fp_ceiling_int
    return


def set_l1_l2_fusion_enabled(l1_fusion, l2_fusion, kwargs):
    if not isinstance(kwargs, dict):
        return
    l1_fusion = check_and_get_l1_fusion(l1_fusion)
    if l1_fusion in ("true", True):
        kwargs['enable_L1_fusion'] = True
    else:
        kwargs['enable_L1_fusion'] = False
    l2_fusion = check_and_get_l1_fusion(l2_fusion)
    if l2_fusion in ("true", True):
        kwargs['enable_L2_fusion'] = True
    else:
        kwargs['enable_L2_fusion'] = False


def get_kwargs(soc_version, core_type="AiCore",
               aicore_num=None, l1_fusion=None,
               l2_mode="0", l2_fusion=None, kwargs=None):
    if not kwargs:
        kwargs = {}
    kwargs['l2_mode'] = int(l2_mode)
    set_vector_fp_ceiling(kwargs)
    set_l1_l2_fusion_enabled(l1_fusion, l2_fusion, kwargs)
    return kwargs


# 'pylint: disable=too-many-arguments
def gen_task_res(ttype, gid, tid, status_code, result, msg, **kwds):
    """
    gen_task_res
    :return: task result
    """
    res = {
        'type': ttype,
        'graph_id': gid,
        'task_id': tid,
        'status_code': status_code,
        'result': result,
        'info_msg': msg,
    }

    for key, value in kwds.items():
        res[key] = value
    return res


def get_extra_params(extra_params):
    extra_params_dict = {}
    try:
        extra_params_dict = json.loads(extra_params)
    except Exception:
        pass

    if isinstance(extra_params_dict, dict):
        return extra_params_dict
    return {}


def update_range_common(tensor_desc):
    if not isinstance(tensor_desc, dict):
        return
    shape = tensor_desc.get('shape', [])
    if not isinstance(shape, (list, tuple)):
        return
    shape_range = tensor_desc.get('range', [])
    if len(shape) != len(shape_range):
        tmp_range = []
        for dim in shape:
            dim1 = dim if dim > 0 else 1
            dim2 = dim if dim > 0 else None
            tmp_range.append([dim1, dim2])
        tensor_desc['range'] = tmp_range


def dump_compute_json(output_list, input_list, fusion_op_name):
    """
    dump compute json to kernel_meta directory
    """
    # to avoid circular referrence, copy output/input list to a new one
    output_list_new = copy.deepcopy(output_list)
    input_list_new = copy.deepcopy(input_list)
    output_list[0].op.attrs["output_list"] = output_list_new
    output_list[0].op.attrs["input_list"] = input_list_new
    json_str = tvm_save_json(output_list[0])

    # get json data
    from tbe.common.buildcfg import get_current_build_config
    dump_path = "{}/kernel_meta/".format(get_current_build_config('kernel_meta_parent_dir'))
    dump_path = create_dir(dump_path)
    if len(dump_path) == 0:
        return
    file_name = "{}_compute.json".format(fusion_op_name)
    file_path = os.path.join(dump_path, file_name)
    write_file_and_set_auth(file_path, json_str)


def create_dir(dir_path):
    dir_path = os.path.realpath(dir_path)
    try:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path, stat.S_IRWXU + stat.S_IRGRP + stat.S_IXGRP, exist_ok=True)
            logger.info("The dir %s has been created successfully.", dir_path)
    except OSError:
        logger.warn("Something went wrong when trying to create dir %s.", dir_path)
        return ""
    else:
        return dir_path


def write_file_and_set_auth(file_path, context_str):
    try:
        with open(file_path, "w") as jsonf:
            jsonf.write(context_str)
        os.chmod(file_path, stat.S_IWUSR + stat.S_IRUSR + stat.S_IRGRP + stat.S_IROTH)
        return ""
    except Exception:           # 'pylint: disable=broad-except
        msg = traceback.format_exception_only(sys.exc_info()[0],
                                              sys.exc_info()[1])
        logger.warn("dump compute json for %s failed, reason: %s", file_path, msg)
        return "".join(msg)


def mygetattr(obj, name):
    """
    get object attr recursively
    :param obj: python object
    :param name: attr name
    :return: attr
    """
    if not name:
        return obj
    name_list = name.split(".")
    while name_list:
        obj = getattr(obj, name_list[0])
        name_list = name_list[1:]
    return obj


def mysetattr(obj, name, value):
    """
    get object attr recursively
    :param obj:  python object
    :param name: attr name
    :param value: attr value
    :return: None
    """
    name_list = name.split(".")
    target_obj = mygetattr(obj, ".".join(name_list[:-1]))
    target_attr = name_list[-1]
    setattr(target_obj, target_attr, value)


def op_run_env_func(op_env_cfg, func_name):# 'pylint: disable=inconsistent-return-statements
    """
    run op environment setting function
    """
    if op_env_cfg is None:
        return
    prerun = op_env_cfg.get(func_name)
    if prerun is None:
        return
    try:
        args = []
        kwargs = {}
        if len(prerun) > 1:
            args = prerun[1]
        if len(prerun) > 2:
            kwargs = prerun[2]

        return prerun[0](*args, **kwargs)
    except Exception:   # 'pylint: disable=broad-except
        except_msg, _ = te_log.except_msg()
        logger.warn("%s", except_msg)
    return