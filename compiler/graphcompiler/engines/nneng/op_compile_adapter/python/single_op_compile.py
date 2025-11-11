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
# ============================================================================
"""
Compute Manager for fusion
"""
# 'pylint: disable=too-many-lines
import hashlib
import importlib
import itertools
import inspect
import json
import os
import warnings
import copy
import datetime
from te_fusion.compile_task_common import OpTask, gen_task_res, get_extra_params, update_range_common, get_op_pattern, \
                                          OpImplPolicy, add_context_param, get_op_impl_mode_args, trans_bool_to_int8, \
                                          set_current_op_func_name, init_op_pattern, op_build_cfg_dis, \
                                          dump_compute_json, set_current_op_name, set_op_build_type, set_op_params, \
                                          fusion_manager, set_soc_info_before_compile, set_lic_pass_opt_list, \
                                          op_build_cfg_en
from te_fusion import log_util as te_log
from tbe.common.platform.platform_info import get_soc_spec

# 'pylint: disable=useless-object-inheritance, too-many-instance-attributes, too-many-public-methods

_PARALLEL_SCH_OP = ("MatMul", "MatMulV2", "BatchMatMul", "BatchMatMulV2")
_PARALLEL_SCH_PROCESS = 8


class PrebuildTask(OpTask):
    """
    Task to prebuild tbe op
    """

    def __init__(self, graph_id, task_id, op_module, op_type, op_func, *op_args, inputs=None, outputs=None,
                 attrs=None, unknown_shape=False, int64_mode=False, options=None, is_dynamic_impl=False,
                 context_param=None, pass_opt_list=None, master_pid=None, op_name=None, extra_params=None,
                 op_impl_switch=None, op_impl_mode=None):
        """
        init
        :param graph_id:
        :param task_id:
        :param op_module:
        :param op_func:
        :param op_args:
        """
        super().__init__()
        self.graph_id = graph_id
        self._op_module = op_module
        self.task_id = task_id
        self._op_type = op_type
        self._op_type = op_type
        self._op_args = op_args
        self._op_func = op_func
        self._op_outputs = outputs
        self._op_inputs = inputs
        self.build_type = 0
        self._op_attrs = attrs
        self.options = options
        self._int64_mode = int64_mode
        self._unknown_shape = unknown_shape
        self._device_id = self.options.get("device_id") if self.options is not None else None
        self._is_dynamic_impl = is_dynamic_impl
        self._context_param = context_param
        self._master_pid = master_pid
        self._op_impl_mode = op_impl_mode
        self._pass_opt_list = pass_opt_list
        self._op_impl_switch = op_impl_switch
        self._op_name = op_name
        self._extra_params = extra_params

    def __str__(self):
        """
        string representation
        :return:
        """
        return "taskID[{}.{}]".format(self.graph_id, self.task_id)

    def run(self):
        """
        do prebuild
        :return:
        """
        self.check_core_type_before_prebuild()
        try:
            start = datetime.datetime.now(tz=timezone.utc)
            res = build_single_op(
                self._op_module, self._op_func,
                self._op_type, "prebuild",
                *self._op_args,
                inputs=self._op_inputs,
                outputs=self._op_outputs,
                attrs=self._op_attrs,
                options=self.options,
                unknown_shape=self._unknown_shape,
                int64_mode=self._int64_mode,
                is_dynamic_impl=self._is_dynamic_impl,
                device_id=self._device_id,
                context_param=self._context_param,
                pass_opt_list=self._pass_opt_list,
                master_pid=self._master_pid,
                op_name=self._op_name,
                extra_params=self._extra_params,
                op_impl_switch=self._op_impl_switch,
                op_impl_mode=self._op_impl_mode)
            end = datetime.datetime.now(tz=timezone.utc)
            if self._context_param is not None:
                for key in self._context_param.keys():
                    if key == "prebuild_targets":
                        if "coreType" not in self._context_param[key]:
                            res["core_type"] = "Default"

            # after build_single_op, get core_type from tbe_platform_info
            if res["core_type"] != "Default":
                res["core_type"] = get_soc_spec("AICORE_TYPE")
            infomsg = "prebuild success. core_type from compiler[{}] pattern[{}] module[{}] "\
                "func[{}], time:{}/{}".format(res["core_type"], res["pattern"], self._op_module,
                                              self._op_func, start, end-start)
            op_res_dict = {"pattern":res["pattern"], "core_type":res["core_type"], \
                "prebuilt_options":res["prebuilt_options"]}
            return gen_task_res(self.build_type, self.graph_id, self.task_id,
                                0, "success", infomsg, op_res=json.dumps(op_res_dict))
        except Exception:       # 'pylint: disable=broad-except
            except_msg, except_list_msg = te_log.except_msg()
            errmsg = "prebuild failed. module[{}] func[{}]"\
                .format(self._op_module, self._op_func)
            te_log.tefusion_log_full(te_log.LogLevel.ERROR, "%s. args: [%s].\n", errmsg, self._op_args)
            return gen_task_res(self.build_type, self.graph_id, self.task_id,
                                1, 'exception', errmsg,
                                err_args="args:{}, input:{}, outputs:{}, attrs:{}"
                                .format(self._op_args,
                                        self._op_inputs,
                                        self._op_outputs,
                                        self._op_attrs),
                                except_msg=except_msg,
                                except_tuple_msg=(except_list_msg,
                                                  self._op_func))

    def check_core_type_before_prebuild(self):
        import tbe.common.utils.log as logger
        core_type = self.options.get("coreType", "")
        if core_type == "Default":
            logger.warn("[%s]core_type is :%s", self._op_type, core_type)
            self.options["coreType"] = ""


    def desc(self):
        """
        task description in json format
        """
        op_desc = {
            "type:": "prebuild",
            "module": self._op_module,
            "args": self._op_args,
            "task_infos": "args:{}, input:{}, outputs:{}, attrs:{}"
            .format(self._op_args,
                    self._op_inputs,
                    self._op_outputs,
                    self._op_attrs)
        }
        return json.dumps(op_desc)


class SingleOpTask(OpTask):
    """
    Task to compile single tbe op
    """

    # 'pylint: disable=too-many-arguments, too-many-locals
    def __init__(self, graph_id, task_id, op_module, op_type, op_func, kernel_name, *op_args,
                 inputs=None, outputs=None, attrs=None, private_attrs=None, unknown_shape=False, int64_mode=False,
                 options=None, pre_task=None, post_task=None, is_dynamic_impl=False, op_pattern=None,
                 fuzz_build_info=None, reset_op_info=None, context_param=None, pass_opt_list=None,
                 tune_param=None, master_pid=None, op_name=None, extra_params=None, relation_param=None,
                 op_impl_switch=None, op_impl_mode=None, optional_input_mode=None, enable_superkernel_plus=None,
                 superkenel_sub_info="", dynamic_param_mode=None, binary_compile_mode=False):
        """
        init
        :param graph_id:
        :param task_id:
        :param op_module:
        :param op_func:
        :param kernel_name:
        :param op_args:
        """
        super().__init__()
        self.graph_id = graph_id
        self.task_id = task_id
        self._op_module = op_module
        self._op_type = op_type
        self._op_func = op_func
        self._op_type = op_type
        self._kernel_name = kernel_name
        self._op_args = op_args
        self._op_inputs = inputs
        self._op_outputs = outputs
        self._op_attrs = attrs
        self._op_private_attrs = private_attrs
        self.build_type = 1
        self._unknown_shape = unknown_shape
        self._int64mode = int64_mode
        self.options = options
        self.pre_task = pre_task
        self.post_task = post_task
        self._is_dynamic_impl = is_dynamic_impl
        self._op_pattern = op_pattern
        self._device_id = self.options.get("device_id") if self.options is not None else None
        self._fuzz_build_info = fuzz_build_info
        self._tune_param = tune_param
        self._reset_op_info = reset_op_info
        self._context_param = context_param
        self._pass_opt_list = pass_opt_list
        self._master_pid = master_pid
        self._op_name = op_name
        self._extra_params = extra_params
        self._relation_param = relation_param
        self._op_impl_switch = op_impl_switch
        self._op_impl_mode = op_impl_mode
        self._optional_input_mode = optional_input_mode
        self._enable_superkernel_plus = enable_superkernel_plus
        self._superkenel_sub_info = superkenel_sub_info
        self._dynamic_param_mode = dynamic_param_mode
        self._binary_compile_mode = binary_compile_mode

    def __str__(self):
        """
        string representation
        :return:
        """
        # 'pylint: disable=too-many-locals
        return "taskID[{}.{}]".format(self.graph_id, self.task_id)

    def get_kernel(self):
        """
        get task kernel name
        """
        return self._kernel_name

    def run(self):
        """
        do single op compilation
        :return:
        """
        try:
            set_soc_info_before_compile(self.options)
            start = datetime.datetime.now(tz=timezone.utc)
            build_res = build_single_op(self._op_module, self._op_func,
                                        self._op_type, "build",
                                        *self._op_args,
                                        inputs=self._op_inputs,
                                        outputs=self._op_outputs,
                                        attrs=self._op_attrs,
                                        private_attrs=self._op_private_attrs,
                                        options=self.options,
                                        unknown_shape=self._unknown_shape,
                                        int64_mode=self._int64mode,
                                        is_dynamic_impl=self._is_dynamic_impl,
                                        op_pattern=self._op_pattern,
                                        device_id=self._device_id,
                                        fuzz_build_info=self._fuzz_build_info,
                                        reset_op_info=self._reset_op_info,
                                        context_param=self._context_param,
                                        pass_opt_list=self._pass_opt_list,
                                        tune_param=self._tune_param,
                                        master_pid=self._master_pid,
                                        op_name=self._op_name,
                                        extra_params=self._extra_params,
                                        relation_param=self._relation_param,
                                        op_impl_switch=self._op_impl_switch,
                                        op_impl_mode=self._op_impl_mode,
                                        optional_input_mode=self._optional_input_mode,
                                        enable_superkernel_plus=self._enable_superkernel_plus,
                                        superkenel_sub_info=self._superkenel_sub_info,
                                        dynamic_param_mode=self._dynamic_param_mode,
                                        binary_compile_mode=self._binary_compile_mode)
            end = datetime.datetime.now(tz=timezone.utc)
            infomsg = "single op compile success. kernel[{}] "\
                "module[{}] func[{}], time:{}/{}"\
                .format(self._kernel_name, self._op_module,
                        self._op_func, start, end-start)

            if build_res is not None:
                op_res_dict = build_res
            else:
                op_res_dict = {}
            return gen_task_res(self.build_type, self.graph_id,
                                self.task_id, 0, "success", infomsg, op_res=json.dumps(op_res_dict))
        except Exception:       # 'pylint: disable=broad-except
            except_msg, except_list_msg = te_log.except_msg()
            errmsg = "do single op compile failed. kernel[{}] "\
                "module[{}] func[{}]"\
                .format(self._kernel_name, self._op_module,
                        self._op_func)
            te_log.tefusion_log_full(te_log.LogLevel.ERROR, "%s. args: [%s].\n", errmsg, self._op_args)
            return gen_task_res(self.build_type, self.graph_id, self.task_id,
                                1, "exception", errmsg,
                                err_args="args:{}, input:{}, outputs:{}, attrs:{}"
                                .format(self._op_args,
                                        self._op_inputs,
                                        self._op_outputs,
                                        self._op_attrs),
                                except_msg=except_msg,
                                except_tuple_msg=(except_list_msg,
                                                  self._op_func))

    def desc(self):
        """
        task description in json format
        """
        op_desc = {
            "type:": "single build",
            "module": self._op_module,
            "kernel_name": self._kernel_name,
            "args": self._op_args,
            "task_infos": "args:{}, input:{}, outputs:{}, attrs:{}"
            .format(self._op_args,
                    self._op_inputs,
                    self._op_outputs,
                    self._op_attrs)
        }
        return json.dumps(op_desc)


def get_func_of_op(op_module, op_func_name, soft_sync_op):
    """
    Get function from op module

    Parameters
    ----------
    op_module:op module
    op_func_name:function name

    Returns
    -------
    op function
        end of execution
    """
    import tbe.common.utils.log as logger
    op_func = None
    opm = None
    try:
        opm = importlib.import_module(op_module)
    except ImportError as exce:
        logger.warn("Unable to import %s, reason:%s.", op_module, exce)

    if hasattr(opm, op_func_name):
        op_func = getattr(opm, op_func_name)
    elif "dynamic" in op_module and soft_sync_op != "True":
        pos = op_module.find("dynamic")
        new_op_module = op_module[0:pos] + op_module[pos+8:]
        logger.info("Try to get function[%s] from static impl of op module[%s].", op_func_name, new_op_module)
        try:
            new_opm = importlib.import_module(new_op_module)
        except ImportError as exce:
            logger.warn("Unable to import %s, reason:%s.", op_module, exce)
        if hasattr(new_opm, op_func_name):
            op_func = getattr(new_opm, op_func_name)

    return op_func


def call_op_func(op_args, op_module, op_func_name, op_type=None, op_impl_mode=None,
                 soft_sync_op=None, context_param=None):
    """
    invoke function of op

    Parameters
    ----------
    op_args : list
    inputs, outputs, attrs
    op_module: string
    module name
    op_func_name: string
    function name which will be call

    Returns
    -------
    depend on op_func_name
    """
    op_func = get_func_of_op(op_module, op_func_name, soft_sync_op)
    if op_func is None:
        import tbe.common.utils.log as logger
        logger.warn("Op module[{}] does not have function[{}].".format(op_module, op_func_name))
        return None

    inputs, outputs, attrs = op_args

    import tbe.common.context.op_context as op_context
    import tbe.common.context.op_info as operator_info
    with op_context.OpContext():
        context = op_context.get_context()
        op_impl_mode_dict = {}
        new_attrs = attrs
        if op_type is not None:
            op_info = operator_info.OpInfo(op_func_name, op_type)
            if op_impl_mode is not None and len(op_impl_mode) > 0:
                op_info.precision_mode = op_impl_mode
            context_attrs = list(attrs)
            op_info, new_attrs, context_attrs = attrs_is_dict(op_info, attrs)
            op_info.attrs = context_attrs
            op_info.inputs = inputs
            op_info.outputs = outputs
            context.add_op_info(op_info)
            context.set_graph_op_info(op_info)
            op_impl_mode_dict[op_type] = op_impl_mode

        context.add_addition("op_impl_mode_dict", op_impl_mode_dict)
        if context_param is not None:
            context.add_addition("jit_compiler", context_param.get("jit_compiler", None))
            context.add_addition("virtual_type", context_param.get("virtual_type", None))
        return op_func(*inputs, *outputs, *new_attrs)


def generate_op_unique_keys(op_args, op_type, op_impl_mode, json_str):
    """
    generate op unique key by invoke api of template

    Parameters
    ----------
    op_type : string
    op_args : inputs, outputs, attrs
        inputs, outputs : list
        attrs : list<dict>
    Returns
    -------
    op unique key : string
    """
    inputs, outputs, attrs = op_args
    attrs = json.loads(json.dumps(attrs))
    json_data = json.loads(json_str)
    single_op = json_data["op_list"][0]
    extra_params = {}
    if op_impl_mode is not None and len(op_impl_mode) > 0:
        extra_params["impl_mode"] = op_impl_mode
    extra_params_str = single_op["extra_params"] if "extra_params" in single_op else None
    extra_params.update(get_extra_params(extra_params_str))
    for input_desc in single_op["input_desc"]:
        if "is_first_layer" in input_desc:
            del input_desc["is_first_layer"]
    for output_desc in single_op["output_desc"]:
        if "data_type" in output_desc:
            output_desc["dtype"] = output_desc.pop("data_type")
        if "sgt_slice_shape" in output_desc:
            del output_desc["sgt_slice_shape"]
        if "output_index" in output_desc:
            del output_desc["output_index"]

    from tbe.common.utils import get_op_compile_unique_key
    import tbe.common.utils.log as logger
    try:
        op_info_dict = get_op_compile_unique_key(op_type, single_op["input_desc"], single_op["output_desc"],
                                                attrs, extra_params, False)
        if not isinstance(op_info_dict, (str, list)):
            logger.error("[%s] get_op_compile_unique_key return type not in str or list.", op_type)
            return []
        if isinstance(op_info_dict, str):
            op_info_list = []
            op_info_list.append(op_info_dict)
            return op_info_list
        else:
            return op_info_dict
    except Exception as e:
        logger.error("[%s] get_op_compile_unique_key failed. Exception:(%s)", op_type, str(e))
        return []
    finally:
        pass


def range_padding(inputs, outputs):
    """
    pad range paramters if range and shape not match
    """
    inouts = []
    for ele in itertools.chain(inputs, outputs):
        if isinstance(ele, (list, tuple)):
            inouts.extend(ele)
        else:
            inouts.append(ele)

    for item in inouts:
        update_range_common(item)


# 'pylint: disable=too-many-arguments
def check_op_impl_mode(op_module, op_func_name):
    """
    check if op has impl_mode paramter
    """
    opm = importlib.import_module(op_module)
    opfunc = getattr(opm, op_func_name)

    impl_mode_arg = inspect.signature(opfunc).parameters.get('impl_mode', None)

    if impl_mode_arg is not None and \
       impl_mode_arg.kind in (inspect.Parameter.KEYWORD_ONLY,
                              inspect.Parameter.POSITIONAL_OR_KEYWORD):
        return True
    return False


def is_op_support_fusion(op_type, op_name, dyn_impl):
    import tbe.common.register as tbe_register
    if dyn_impl:
        op_comp = tbe_register.get_op_compute(op_type, "dynamic")
    else:
        op_comp = tbe_register.get_op_compute(op_name, "static")
    support = op_comp.if_support_fusion() if op_comp else False
    return support


def get_prebuild_op_pattern(compile_info):
    if compile_info.get("op_pattern") is not None:
        return compile_info.get("op_pattern")
    else:
        return get_op_pattern()


def set_outputs_atomic_compile_info(inputs, outputs, atomic_type):
    for input_desc in inputs:
        if input_desc is not None:
            atomic_type.append("")
    for output_desc in outputs:
        if isinstance(output_desc, tuple):
            for desc in output_desc:
                if desc is not None:
                    atomic_type.append(desc.get("atomic_type", ""))
        else:
            if output_desc is not None:
                atomic_type.append(output_desc.get("atomic_type", ""))


def get_single_caxis_value(inoroutputs):
    import tbe.common.utils.log as logger
    caxis_valus = []
    for inoroutputdesc in inoroutputs:
        if isinstance(inoroutputdesc, tuple):
            for desc in inoroutputdesc:
                if desc is not None:
                    caxis_value = desc.get("input_c_values", -1)
                    caxis_valus.append(caxis_value)
                    logger.info("get_single_caxis_value desc notnone input_c_values:%s", str(caxis_value))
        else:
            if inoroutputdesc is not None:
                caxis_value = inoroutputdesc.get("input_c_values", -1)
                caxis_valus.append(caxis_value)
                logger.info("get_single_caxis_value inoroutputdesc notnone input_c_values:%s", str(caxis_value))
    return caxis_valus


def set_single_op_stride_info(inputs, outputs):
    from tbe.tvm.buffer_manager import get_buffer_manager
    buffer_manager = get_buffer_manager()
    buffer_manager.clear_remapped_buffers()

    def _add_stride_info(stride_info, desc, index):
        buffer_scope = "global"
        addr_type = desc.get("addr_type", 0)
        if addr_type == 1:
            buffer_scope = "local.L1_Fusion"
        if addr_type == 3:
            buffer_scope = "local.UB_Fusion"
        input_shape = desc.get("total_shape", [])
        valid_shape = desc.get("valid_shape", [])
        l1AddrOffset = None
        if addr_type == 2:
            l1AddrOffset = desc.get("L1_addr_offset", None)
        stride_info.append((index, buffer_scope, tuple(input_shape),
                            tuple(valid_shape), l1AddrOffset))
    def _add_out_stride_info(stride_info, desc, index):
        buffer_scope = "global"
        addr_type = desc.get("addr_type", 0)
        if addr_type == 1:
            buffer_scope = "local.L1_Fusion"
        if addr_type == 3:
            buffer_scope = "local.UB_Fusion"
        output_shape = desc.get("total_shape", [])
        valid_shape = desc.get("shape", [])
        l1AddrOffset = None
        if addr_type == 2:
            l1AddrOffset = desc.get("L1_addr_offset", None)
        stride_info.append((index, buffer_scope, tuple(output_shape),
                            tuple(valid_shape), l1AddrOffset))
    stride_info = []
    all_valid_shape = []
    addr_types = []
    index = 0
    for input_desc in inputs:
        if isinstance(input_desc, tuple):
            for desc in input_desc:
                if desc is not None:
                    _add_stride_info(stride_info, desc, index)
                    tmp_valid_shape = desc.get("valid_shape", [])
                    all_valid_shape.append(tmp_valid_shape)
                    addr_types.append(desc.get("addr_type", 0))
                    index += 1
        else:
            if input_desc is not None:
                _add_stride_info(stride_info, input_desc, index)
                tmp_valid_shape = input_desc.get("valid_shape", [])
                all_valid_shape.append(tmp_valid_shape)
                addr_types.append(input_desc.get("addr_type", 0))
                index += 1

    l1_fusion_type = -1
    for output_desc in outputs:
        if isinstance(output_desc, tuple):
            for desc in output_desc:
                if desc is not None:
                    _add_out_stride_info(stride_info, desc, index)
                    tmp_valid_shape = desc.get("valid_shape", [])
                    all_valid_shape.append(tmp_valid_shape)
                    addr_types.append(desc.get("addr_type", 0))
                    l1_fusion_type = desc.get("L1_fusion_type", -1)
                    index += 1
        else:
            if output_desc is not None:
                _add_out_stride_info(stride_info, output_desc, index)
                tmp_valid_shape = output_desc.get("valid_shape", [])
                all_valid_shape.append(tmp_valid_shape)
                addr_types.append(output_desc.get("addr_type", 0))
                l1_fusion_type = output_desc.get("L1_fusion_type", -1)
                index += 1
    def _not_set_stride_info(lx_stride_info, lx_valid_shape, addr_types):
        for idx, item in enumerate(lx_stride_info):
            if item[1] in ("local.L1_Fusion", "local.UB_Fusion") or (addr_types[idx] == 2 and item[4] != 0):
                return False
        for item in lx_valid_shape:
            if any(item):
                return False
        return True

    # addr types has nano ub, set ub_fusion_type
    if 3 in addr_types:
        buffer_manager.set_ub_fusion_type(int(l1_fusion_type))
    else:
        buffer_manager.set_l1_fusion_type(int(l1_fusion_type))
    not_set_lx_info = _not_set_stride_info(stride_info, all_valid_shape,
                                           addr_types)
    if not_set_lx_info:
        return
    rbs = []
    from tbe.tvm.buffer_manager import RemappedBuffer
    for i in stride_info:
        rbs.append(RemappedBuffer(*i))
    buffer_manager.set_remapped_buffers(rbs)


def set_context_parameter(context, device_id=None, reset_op_info=None):
    if device_id is not None and len(device_id) > 0:
        context.add_addition("device_id", device_id)
    if reset_op_info is not None:
        context.add_addition("reset_op_info", reset_op_info)


def collect_ctx(ctx_queue, item_num):
    """Collect op context value from child op context

    Args:
        ctx_queue (multiprocessing.Queue): context queue used for IPC
        item_num (int): Number of child process.
    """
    import tbe.common.context.op_context as op_context
    op_ctx = op_context.get_context()
    compile_info_all = op_ctx.get_compile_info()
    for _ in range(item_num):
        ctx_info = ctx_queue.get()
        if isinstance(ctx_info, str):
            raise RuntimeError(ctx_info)
        pattern = ctx_info.get("pattern", None)
        compile_info = ctx_info.get("compile_info", None)
        if pattern:
            op_ctx.add_build_res("pattern", pattern)
        if compile_info:
            compile_info_all = merge_dict(compile_info_all, compile_info)
    op_ctx.set_compile_info(compile_info_all)


def merge_dict(origin, update):
    """Merge dict recurisvely, list value also merged

    Args:
        origin (Any): origin value
        update (Any): update value

    Returns:
        Any: merged dict. origin is updated inplace
    """
    if not isinstance(origin, dict) or not isinstance(update, dict):
        return update
    for k, v in update.items():
        if k in origin:
            origin[k] = merge_dict(origin[k], v)
        else:
            origin[k] = v
    return origin


def parallel_runner(op_func):
    """return a op_func wrapper which runs parallelly

    Args:
        op_func (Callable): op entry function

    Returns:
        Callable: op_func wrapper
    """
    import traceback
    import multiprocessing
    mp = multiprocessing.get_context('fork')
    from tbe.dsl.base import operation
    import tbe.common.context.op_context as op_context

    def context_handler(ctx_queue, op_func, *args, **kwds):
        try:
            op_func(*args, **kwds)
        except Exception:
            msg = traceback.format_exc()
            ctx_queue.put(msg)
        else:
            pattern = op_context.get_context().get_build_res("pattern")
            compile_info = op_context.get_context().get_compile_info()
            ctx_queue.put({"pattern": pattern,
                           "compile_info": compile_info})

    def _wrapper(*args, **kwds):
        context = operation.get_context()
        proc_num = _PARALLEL_SCH_PROCESS
        value_num = mp.Value('i', 0)
        build_list_ruls = mp.Queue()
        ctx_q = mp.Queue()
        process_list = []
        deamon_status = mp.current_process().daemon
        mp.current_process().daemon = False
        for idx in range(proc_num):
            op_compile_process_vars = {
                "idx":idx,
                "num":proc_num,
                "op_process_value":value_num,
                "build_list_ruls":build_list_ruls}
            context.set_op_compile_process_vars(op_compile_process_vars)
            p = mp.Process(target=context_handler, args=(ctx_q, op_func, *args), kwargs=kwds)
            process_list.append(p)
            p.start()
        mp.current_process().daemon = deamon_status
        exitcode_list = []
        collect_ctx(ctx_q, proc_num)
        for p in process_list:
            p.join()
            exitcode_list.append(p.exitcode)
        for exitcode in exitcode_list:
            if exitcode != 0:
                raise RuntimeError("compile process of Op [mat_mul] exited unexpectedly, exitcode: %d.", exitcode)
    return _wrapper


# 'pylint: disable=too-many-locals, too-many-statements
def get_op_func(op_module, op_func_name, op_type, is_dynamic_impl):
    opm = importlib.import_module(op_module)
    if is_dynamic_impl:
        import tbe.common.register as tbe_register
        operateor = tbe_register.get_operator(op_type)
        if operateor is not None:
            op_func = operateor.get_func()
            if op_type in _PARALLEL_SCH_OP:
                return op_func, parallel_runner(op_func)
            return op_func, op_func

    op_func = getattr(opm, op_func_name)
    return op_func, op_func


def set_single_op_sgt_slice_info(inputs, outputs):
    """
    Set single op sgt slice info
    -------

    Returns
    -------
    True: Success
    False: Fail
    """
    def _add_stride_info(stride_info, desc, index):
        buffer_scope = "global"
        input_shape = desc.get("total_shape", [])
        sgt_slice_shape = desc.get("sgt_slice_shape", [])
        stride_info.append((index, buffer_scope, tuple(input_shape), tuple(sgt_slice_shape)))

    def _add_out_stride_info(stride_info, desc, index):
        buffer_scope = "global"
        output_shape = desc.get("total_shape", [])
        sgt_slice_shape = desc.get("sgt_slice_shape", [])
        stride_info.append((index, buffer_scope, tuple(output_shape), tuple(sgt_slice_shape)))
    stride_info = []
    all_valid_shape = []
    index = 0
    for input_desc in inputs:
        if not isinstance(input_desc, tuple):
            if input_desc is not None:
                _add_stride_info(stride_info, input_desc, index)
                tmp_valid_shape = input_desc.get("sgt_slice_shape", [])
                all_valid_shape.append(tmp_valid_shape)
                index += 1
            continue
        for desc in input_desc:
            if desc is not None:
                _add_stride_info(stride_info, desc, index)
                tmp_valid_shape = desc.get("sgt_slice_shape", [])
                all_valid_shape.append(tmp_valid_shape)
                index += 1
    for output_desc in outputs:
        if not isinstance(output_desc, tuple):
            if output_desc is not None:
                _add_out_stride_info(stride_info, output_desc, index)
                tmp_valid_shape = output_desc.get("sgt_slice_shape", [])
                all_valid_shape.append(tmp_valid_shape)
                index += 1
            continue
        for desc in output_desc:
            if desc is not None:
                _add_out_stride_info(stride_info, desc, index)
                tmp_valid_shape = desc.get("sgt_slice_shape", [])
                all_valid_shape.append(tmp_valid_shape)
                index += 1

    def _not_set_stride_info(sgt_slice_shape):
        for item in sgt_slice_shape:
            if any(item):
                return False
        return True

    not_set_sgt_info = _not_set_stride_info(all_valid_shape)
    if not_set_sgt_info:
        return
    from tbe.tvm.buffer_manager import get_buffer_manager
    buffer_manager = get_buffer_manager()
    buffer_manager.clear_remapped_buffers()
    rbs = []
    from tbe.tvm.buffer_manager import RemappedBuffer
    for i in stride_info:
        rbs.append(RemappedBuffer(*i))
    buffer_manager.set_remapped_buffers(rbs)


def attrs_is_dict(op_info, attrs):
    context_attrs = list(attrs)
    new_attrs = []
    flag = True
    if not context_attrs:
        return op_info, new_attrs, context_attrs
    if not isinstance(context_attrs[0], dict):
        flag = False
    else:
        if 'name' not in context_attrs[0] or 'dtype' not in context_attrs[0] or 'value' not in context_attrs[0]:
            flag = False
    attrs_flag = context_attrs and flag
    if attrs_flag:
        for context_attr in context_attrs:
            if isinstance(context_attr, dict):
                new_attrs.append(context_attr.get('value'))
        if isinstance(context_attrs[-1], str):
            op_info.kernel_name = context_attrs.pop()
            new_attrs.append(op_info.kernel_name)
    else:
        if context_attrs:
            op_info.kernel_name = context_attrs.pop()
        new_attrs = list(attrs)
    return op_info, new_attrs, context_attrs


def no_need_do_prebuild(build_mode, need_precompile, is_support_fusion):
    if build_mode == "prebuild" and need_precompile == "false" and not is_support_fusion:
        return True
    return False


def set_single_op_context(op_info, fuzz_build_info_json, master_pid, op_name, status_check,
                          context_param, tune_param, device_id, reset_op_info, core_type,
                          optional_input_mode, caxis_valus, build_cfg, dynamic_param_mode,
                          superkenel_sub_info_dict):
    import tbe.common.context.op_context as op_context
    context = op_context.get_context()
    context.add_op_info(op_info)
    import tbe.common.context.op_info as operator_info
    op_info_bak = copy.deepcopy(op_info)
    graph_op_info = operator_info.OpInfo(op_name, op_info_bak.op_type)
    graph_op_info.inputs = op_info_bak.inputs
    graph_op_info.outputs = op_info_bak.outputs
    graph_op_info.attrs = op_info_bak.attrs
    context.set_graph_op_info(graph_op_info)
    context.set_build_type(fuzz_build_info_json.get('compile_type'))
    context.add_addition("missing_support_info", fuzz_build_info_json.get('miss_support_info'))
    context.add_addition("max_kernel_id", fuzz_build_info_json.get('max_kernel_id'))
    bank_path_dict = OpImplPolicy.bank_path_kwargs
    context.add_addition("op_bank_path", bank_path_dict.get("op_bank_path", None))
    context.add_addition("mdl_bank_path", bank_path_dict.get("mdl_bank_path", None))
    context.add_addition("master_pid", master_pid)
    context.add_addition("op_name", op_name)
    context.add_addition("status_check", status_check)
    context.add_addition("optional_input_mode", optional_input_mode)
    context.add_addition("dynamic_param_mode", dynamic_param_mode)
    context.add_addition("input_c_values", caxis_valus)
    context.add_addition("build_options", build_cfg)
    context.add_addition("super_kernel_sub_info", superkenel_sub_info_dict)
    add_context_param(context, context_param)
    context.add_compile_info("device_id", device_id)
    context.add_compile_info("_cube_vector_core_type", core_type)

    if tune_param:
        context.add_addition("tune_param", json.loads(tune_param))
    set_context_parameter(context, device_id, reset_op_info)


def update_compile_info(json_file_path, compile_info):
    """
    update compile info into json file if necessary
    """
    import tbe.common.utils.log as logger
    logger.debug("update compile info into json file path: %s.", json_file_path)

    if not json_file_path:
        return

    if not os.path.exists(json_file_path):
        logger.warn("[update_compile_info]: json_file_path does not exist!")
        return

    if not compile_info:
        logger.warn("[update_compile_info]: compile_info is empty!")
        return

    logger.debug("update compile info into json file path: %s.", json_file_path)

    json_content = {}
    with open(json_file_path) as fr:
        json_content = json.load(fr)

    # update compile info if necessary
    if "compileInfo" not in json_content:
        logger.warn("[update_compile_info]: update compile info into json file path: %s.", json_file_path)
        json_content["compileInfo"] = compile_info

        with open(json_file_path, "w") as fw:
            json.dump(json_content, fw, sort_keys=True,
                    indent=4, separators=(',', ':'))


def generate_ddr_base_prop(inputs, outputs):
    ddr_base_prop_vec = []
    for input_desc in inputs:
        if isinstance(input_desc, tuple):
            for desc in input_desc:
                if desc is not None and desc.get("ddr_base_prop") is not None:
                    ddr_base_prop_vec.append(desc.get("ddr_base_prop"))
                    desc.pop("ddr_base_prop")
        else:
            if input_desc is not None and input_desc.get("ddr_base_prop") is not None:
                ddr_base_prop_vec.append(input_desc.get("ddr_base_prop"))
                input_desc.pop("ddr_base_prop")

    for output_desc in outputs:
        if isinstance(output_desc, tuple):
            for desc in output_desc:
                if desc is not None and desc.get("ddr_base_prop") is not None:
                    ddr_base_prop_vec.append(desc.get("ddr_base_prop"))
                    desc.pop("ddr_base_prop")
        else:
            if output_desc is not None and output_desc.get("ddr_base_prop") is not None:
                ddr_base_prop_vec.append(output_desc.get("ddr_base_prop"))
                output_desc.pop("ddr_base_prop")
    return ddr_base_prop_vec


# 'pylint: disable=too-many-locals, too-many-statements
def build_single_op(op_module, op_func_name, op_type, build_mode, *op_args, inputs=None, outputs=None, attrs=None,
                    options=None, private_attrs=None, unknown_shape=False, int64_mode=False, is_dynamic_impl=False,
                    op_pattern=None, device_id=None, fuzz_build_info=None, reset_op_info=None, context_param=None,
                    pass_opt_list="", tune_param=None, master_pid=None, op_name=None, extra_params=None,
                    relation_param="", op_impl_switch="", op_impl_mode="", optional_input_mode=None,
                    enable_superkernel_plus="", superkenel_sub_info="", dynamic_param_mode=None,
                    binary_compile_mode=False):
    """Prebuild Op
    Parameters
    ----------
    op_module: op module name
    op_args: op args

    Returns
    -------
    op pattern value
        end of execution
    """
    dyn_flag = unknown_shape
    origin_opfunc, opfunc = get_op_func(op_module, op_func_name, op_type, is_dynamic_impl)

    res = dict()
    flag_enable = False

    kwargs = get_op_impl_mode_args(origin_opfunc, op_impl_mode)
    if not binary_compile_mode:
        trans_bool_to_int8(op_type, inputs, outputs)

    from tbe.common.buildcfg import build_config
    if build_mode == 'prebuild':
        set_current_op_func_name(op_func_name)  # for pattern
        init_op_pattern()                       # for init pattern to Opaque
        op_build_cfg_dis()                      # for cce build
        flag_enable = True
    else:
        op_build_cfg_en()
        flag_enable = False

    set_lic_pass_opt_list(op_type, pass_opt_list)

    incremental_link_dict = []
    fuzz_build_info_json = dict()
    if fuzz_build_info is not None:
        fuzz_build_info_json = json.loads(fuzz_build_info)
        if fuzz_build_info_json["incremental_link"]:
            incremental_link_dict.append(fuzz_build_info_json.get('incremental_link'))
    status_check = options.get("status_check", "").lower() != "false"
    jit_mode = options.get("jit_compile_mode", 0)
    dyn_impl = dyn_flag or is_dynamic_impl

    if no_need_do_prebuild(build_mode, options.get("need_precompile"),
                           is_op_support_fusion(op_type, op_func_name, dyn_impl)):
        res["pattern"] = "Opaque"
        res["core_type"] = "Default"
        res["prebuilt_options"] = ""
        return res

    relation_list = relation_param.split()
    relation_list = [int(i) for i in relation_list]
    atomic_type = []
    set_outputs_atomic_compile_info(inputs, outputs, atomic_type)

    deterministic = True if options.get('deterministic') == 'true' else False
    single_op_build_cfg = options.get("single_op_build_cfg")
    ddr_base_prop_vec = generate_ddr_base_prop(inputs, outputs)

    is_enable_superkernel_plus = enable_superkernel_plus == "true"
    is_enable_vector_core = True if options.get('enable_vector_core', "").lower() == 'true' else False
    core_type = "MIX_VECTOR_CORE" if is_enable_vector_core else options.get("coreType", "AiCore")
    superkenel_sub_info_dict = {}
    if superkenel_sub_info != "":
        superkenel_sub_info_dict = json.loads(superkenel_sub_info)
    is_enable_ascendc_superkernel = superkenel_sub_info_dict.get("enable_super_kernel", False)
    with build_config(enable_op_prebuild = flag_enable, incremental_link = incremental_link_dict,
                      compatible=True, lic_params=pass_opt_list, status_check=status_check,
                      inplace_output_tensor_index=relation_list, enable_auto_atomic=atomic_type,
                      enable_deterministic_mode=deterministic, jit_compile_mode=jit_mode,
                      ddr_base_property=ddr_base_prop_vec, enable_model_fusion=is_enable_superkernel_plus,
                      enable_vector_core=is_enable_vector_core,
                      enable_super_kernel=is_enable_ascendc_superkernel):
        from tbe.common.buildcfg import get_current_build_config
        print("Hglllllllll: ", op_module, op_type, get_current_build_config("enable_op_prebuild"), 
                get_current_build_config("enable_deterministic_mode"), flush=True)
        set_single_op_stride_info(inputs, outputs)
        set_single_op_sgt_slice_info(inputs, outputs)
        res["impl_mode"] = kwargs.get("impl_mode", "null")
        res["pattern"] = ""
        res["core_type"] = ""
        res["prebuilt_options"] = ""

        def build_dyn_op(op_info, new_attrs, caxis_valus):
            import tbe.common.context.op_context as op_context
            import tbe.common.utils.log as logger
            range_padding(inputs, outputs)
            op_info.inputs = inputs
            op_info.outputs = outputs

            build_res = None
            with op_context.OpContext("dynamic"):
                set_single_op_context(op_info, fuzz_build_info_json, master_pid, op_name,
                                      status_check, context_param, tune_param, device_id,
                                      reset_op_info, core_type, optional_input_mode, caxis_valus, single_op_build_cfg,
                                      dynamic_param_mode, superkenel_sub_info_dict)
                opfunc(*inputs, *outputs, *new_attrs, **kwargs)

                if build_mode == 'prebuild':
                    res["op_pattern"] = op_context.get_context().get_build_res("pattern")
                    res["prebuilt_options"] = op_context.get_context().get_build_res("prebuilt_options")
                    logger.debug("op_pattern = %s.", res["op_pattern"])
                else:
                    json_file_path = op_context.get_context().get_build_res("json_file_path")
                    logger.debug("json_file_path= %s.", json_file_path)

                    if not json_file_path:
                        from tbe.common.buildcfg import get_current_build_config
                        json_file_path = os.path.join(get_current_build_config("kernel_meta_parent_dir"),
                            "kernel_meta", op_info.kernel_name + ".json")
                        logger.warn("json_file_path=%s.", json_file_path)

                    if os.path.exists(json_file_path):
                        build_res = {"json_file_path": json_file_path}
                        update_compile_info(json_file_path, op_context.get_context().get_compile_info(None))
                    else:
                        build_res = {"json_file_path": json_file_path, \
                            "compile_info":op_context.get_context().get_compile_info(None)}

            return build_res

        def build_static_op(op_info, new_attrs, caxis_valus):
            import tbe.common.context.op_context as op_context
            import tbe.common.utils.log as logger
            range_padding(inputs, outputs)

            build_res = None
            with op_context.OpContext("static"):
                set_single_op_context(op_info, fuzz_build_info_json, master_pid, op_name,
                                        status_check, context_param, tune_param,
                                        device_id, reset_op_info, core_type, optional_input_mode,
                                        caxis_valus, single_op_build_cfg, dynamic_param_mode,
                                        superkenel_sub_info_dict)
                opfunc(*inputs, *outputs, *new_attrs, **kwargs)

                if build_mode == 'prebuild':
                    res["op_pattern"] = op_context.get_context().get_build_res("pattern")
                    res["prebuilt_options"] = op_context.get_context().get_build_res("prebuilt_options")
                    logger.debug("op_pattern=%s.", res["op_pattern"])
                else:
                    json_file_path = op_context.get_context().get_build_res("json_file_path")
                    logger.debug("json_file_path = %s.", json_file_path)
                    read_dump_tensor_list(options, op_context.get_context(), op_info)

                    if not json_file_path:
                        from tbe.common.buildcfg import get_current_build_config
                        json_file_path = os.path.join(get_current_build_config("kernel_meta_parent_dir"),
                            "kernel_meta", op_info.kernel_name + ".json")
                        logger.warn("json_file_path=%s.", json_file_path)

                    build_res = {"json_file_path": json_file_path}
            return build_res

        def build_pre_static_op(op_info, new_attrs, caxis_valus):
            import tbe.common.context.op_context as op_context
            import tbe.common.utils.log as logger
            with op_context.OpContext("pre-static"):
                set_single_op_context(op_info, fuzz_build_info_json, master_pid, op_name,
                                        status_check, context_param, tune_param,
                                        device_id, reset_op_info, core_type, optional_input_mode,
                                        caxis_valus, single_op_build_cfg, dynamic_param_mode,
                                        superkenel_sub_info_dict)
                opfunc(*inputs, *outputs, *new_attrs, **kwargs)

                build_res = None
                if build_mode == 'prebuild':
                    res["prebuilt_options"] = op_context.get_context().get_build_res("prebuilt_options")
                else:
                    json_file_path = op_context.get_context().get_build_res("json_file_path")
                    logger.debug("json_file_path = %s.", json_file_path)
                    read_dump_tensor_list(options, op_context.get_context(), op_info)

                    if not json_file_path:
                        from tbe.common.buildcfg import get_current_build_config
                        json_file_path = os.path.join(get_current_build_config("kernel_meta_parent_dir"),
                            "kernel_meta", op_info.kernel_name + ".json")
                        logger.warn("json_file_path=%s.", json_file_path)

                    build_res = {"json_file_path": json_file_path}

                return build_res

        def call_op():
            import tbe.common.context.op_info as operator_info
            import tbe.common.utils.log as logger
            op_info = operator_info.OpInfo(op_func_name, op_type)
            op_info.pattern = op_pattern
            op_info.inputs = inputs
            op_info.outputs = outputs
            context_attrs = list(attrs)
            op_info, new_attrs, context_attrs = attrs_is_dict(op_info, attrs)
            if private_attrs:
                context_attrs = context_attrs + list(private_attrs)
            logger.debug("op[%s] with attrs: %s, and private_attr: %s", str(op_type),
                         str(context_attrs), str(private_attrs))
            caxis_valus = get_single_caxis_value(inputs)
            op_info.attrs = context_attrs
            op_info.extra_params = dict(kwargs)
            op_info.precision_mode = op_impl_mode
            import te_fusion.fusion_op_compile as fusion_op_compile
            op_extra_params = fusion_op_compile.get_extra_params(extra_params)
            if op_impl_switch is not None and len(op_impl_switch) > 0:
                op_extra_params["op_impl_switch"] = op_impl_switch
            op_info.extra_params.update(op_extra_params)
            logger.debug("start build op_type: [%s], kernel_name = [%s].", op_type, op_info.kernel_name)

            build_res = None
            if dyn_flag:
                build_res = build_dyn_op(op_info, new_attrs, caxis_valus)
            else:
                if is_dynamic_impl:
                    build_res = build_static_op(op_info, new_attrs, caxis_valus)
                else:
                    build_res = build_pre_static_op(op_info, new_attrs, caxis_valus)

            logger.debug("build finished. op_type: [%s], kernel_name = [%s].", op_type, op_info.kernel_name)
            if build_mode == 'prebuild':
                res["prebuilt_options"] = "" if res["prebuilt_options"] is None else res["prebuilt_options"]
                return res
            else:
                return build_res

        is_compile_with_int64 = int64_mode and not dyn_flag
        from tbe.tvm._api_config import api_config as _api_config
        if is_compile_with_int64:
            with _api_config.bit_width_64():# 'pylint: disable=not-context-manager
                build_res = call_op()
        else:
            with _api_config.bit_width_32():# 'pylint: disable=not-context-manager
                build_res = call_op()

        if build_mode == 'prebuild':
            op_build_cfg_en()
            with build_config(enable_op_prebuild=False, compatible=True, lic_params=pass_opt_list):
                res["pattern"] = get_prebuild_op_pattern(res)
                return res
        else:
            return build_res


def read_dump_tensor_list(options, context, op_info):
    """
    read tensor_list and dump compute json

    Parameters
    ----------
    op_name: op name
    op_info: op info

    Returns
    -------
    """
    import tbe.common.utils.log as logger
    if options is not None and options.get('op_debug_level', '0') == '4':
        logger.debug("Real op debug level is 4")
        tensor_list = context.get_addition("tensor_list")
        if tensor_list:
            logger.debug("tensor_list is not null and tensor_list's length is %d.", len(tensor_list))
        else:
            logger.debug("tensor_list is null")
            return

        inputs_number = len(op_info.inputs)
        if tensor_list and len(tensor_list) > inputs_number:
            tensor_inputs = tensor_list[0: inputs_number]
            tensor_outputs = tensor_list[inputs_number:]
            dump_compute_json(tensor_outputs, tensor_inputs, op_info.kernel_name)
    else:
        logger.debug("Real op debug level is not 4")
        return


def save_op_params(op_name, op_build_type, op_args):
    """Save op params

    Parameters
    ----------
    op_name: op name
    op_func_name: op function name
    op_args: op args

    Returns
    -------
    """
    set_current_op_name(op_name)
    set_op_build_type(op_build_type)  # for fusion
    if isinstance(op_args, (list, tuple)):
        if len(op_args) == 2:
            outputs, _ = op_args
            set_op_params(*outputs)
        else:
            set_op_params(*op_args)
    else:
        set_op_params(op_args)


def op_params_to_json(op_name):
    """
    transform op params to json
    """
    args_json = {'list_args': []}
    try:
        args_json['list_args'].extend(fusion_manager.get_op_args(op_name))
    except Exception:       # 'pylint: disable=bare-except,broad-except
        import tbe.common.utils.log as logger
        logger.warn("Exception: Failed to get attrs from the option_node: %s", op_name)
    return json.dumps(args_json)


def get_fusion_build_cfg():
    """get build_config used by fusion manager

    Returns
    -------
    fusion_manger build_config:
    """
    warnings.warn("te_fusion.single_op_compile.get_fusion_build_cfg is deprecated,"
                  "please replace it with tbe.common.register.set_fusion_buildcfg",
                  DeprecationWarning, stacklevel=2)
    import tbe.common.register
    fusion_build_config = tbe.common.register.get_fusion_buildcfg()
    for key in fusion_build_config.keys():
        for k, v in fusion_build_config[key].items():
            if k in fusion_manager.fusion_build_config:
                if fusion_manager.fusion_build_config[k] != v:
                    logger.warn("Exception: fusion_build_config of %s is not same: %s and %s",
                                str(k), str(v), str(fusion_manager.fusion_build_config[k]))
            fusion_manager.fusion_build_config[k] = v
    return fusion_manager.fusion_build_config


def reset_fusion_build_cfg():
    """reset build_config used by fusion manager
    """
    fusion_manager.fusion_build_config = {}
    import tbe.common.register
    tbe.common.register.reset()


def clear_fusion_params():
    """
    clear fusion op params
    """
    fusion_manager.clear()


def get_str_sha256_hash_from_c(str_to_hash):
    """
    get sha256 hash string from tefsuion c side
    """
    sha256_hash = hashlib.sha256()
    sha256_hash.update(str_to_hash.encode('utf-8'))
    return sha256_hash.hexdigest()


def get_binfile_sha256_hash_from_c(str_bytes):
    """
    get sha256 hash string from tefsuion c side
    """
    sha256_hash = hashlib.sha256(str_bytes).hexdigest()
    return sha256_hash

def get_file_sha256_hash_from_c(file_path):
    """
    get .o file sha256 hash value from tefsuion c side
    """
    sha256_hash = ""
    try:
        with open(file_path, 'rb') as nwe_file:
            sha256_hash = hashlib.sha256(nwe_file.read()).hexdigest()
    except IOError as e:
        import tbe.common.utils.log as logger
        logger.warn("Open file[%s] failed, reason: %s", file_path, str(e))

    return sha256_hash


def get_tik_build_config():
    """
    get tbe build config for tik dsl op in RL, after the config
    is fetched, it will be reset to empty
    """
    res = fusion_manager.tik_build_config
    fusion_manager.tik_build_config = {}
    return res


def generalize_shape_and_range_from_c(op_args, op_type, op_module, op_impl_mode, generalize_config):
    """
    generalize shape and range by tbe for fuzz build

    Parameters
    ----------
    op_args : list
    inputs, outputs, attrs
    op_type: string
    op type
    generalize_config: string dict

    Returns
    -------
    shape and range generalize result
    """
    import tbe.common.utils.log as logger
    dyn_op_module = op_module.split(".")
    op_file_name = dyn_op_module[-1]
    dyn_op_module[-1] = "dynamic"
    dyn_op_module.append(op_file_name)
    dyn_op_module = ".".join(dyn_op_module)

    try:
        importlib.import_module(dyn_op_module)
    except ImportError as exce:
        logger.warn("Unable to import %s, reason:%s.", dyn_op_module, exce)
        return json.dumps("")
    finally:
        pass

    import tbe.common.register as tbe_register
    generalize_func = tbe_register.get_param_generalization(op_type)
    if generalize_func:
        inputs, outputs, attrs = op_args
        kwargs = get_op_impl_mode_args(generalize_func, op_impl_mode)
        kwargs["generalize_config"] = generalize_config

        generalize_res = generalize_func(*inputs, *outputs, *attrs, **kwargs)
        return json.dumps(generalize_res)
    logger.warn("generalize func of node[%s] not exist." % op_type)
    return json.dumps("")


def is_generalize_func_register_from_c(op_type, op_module):
    """
    check is op has registered generalize func

    Parameters
    ----------
    op_type: string
    op type

    Returns
    -------
    True or False
    """

    dyn_op_module = op_module.split(".")
    op_file_name = dyn_op_module[-1]
    if "dynamic" not in dyn_op_module:
        dyn_op_module[-1] = "dynamic"
        dyn_op_module.append(op_file_name)
    dyn_op_module = ".".join(dyn_op_module)

    try:
        importlib.import_module(dyn_op_module)
    except ImportError as exce:
        import tbe.common.utils.log as logger
        logger.warn("Unable to import %s, output:%s.", dyn_op_module, exce)
        return False
    finally:
        pass

    # 'pylint: disable=E0401,C0414,C0415
    from tbe.common import register as register
    generalize_func = register.get_param_generalization(op_type)
    return bool(generalize_func)


def is_func_in_opModule_from_c(func_name, op_module):
    """
    check is func in op module

    Parameters
    ----------
    func_name: string
    op_module

    Returns
    -------
    True or False
    """

    try:
        opm = importlib.import_module(op_module)
    except ImportError as exce:
        return False

    if hasattr(opm, func_name):
        return True
    return False


def get_op_register_pattern():
    """
    get_op_register_pattern
    """
    from tbe.common import register as register_api
    return register_api.get_op_register_pattern()


def get_op_no_trans_bool_to_s8():
    """
    get_op_no_trans_bool_to_s8
    """
    from tbe.common.register import operation_func_mgr
    return operation_func_mgr.get_op_no_trans_bool_to_s8()