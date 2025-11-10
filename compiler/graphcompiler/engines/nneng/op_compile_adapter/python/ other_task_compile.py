#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# Copyright 2025-2026 Huawei Technologies Co., Ltd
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
other task compile
"""
import importlib
import datetime
import traceback
import json
import sys
import zlib
import pickle
from te_fusion import log_util as te_log
from tbe.common.platform.platform_info import set_platform_info_res
from te_fusion.compile_task_common import OpTask, mysetattr, set_soc_info_before_compile, op_run_env_func, \
    compile_kernel_fusion, gen_task_res, mygetattr, init_platform_info, set_platform_info_res
from tbe.common.buildcfg import build_config
import tbe.common.utils.log as logger


class ObjSyncTask(OpTask):
    """
    Task to sync module objects from parent to child process.
    """

    def __init__(self, module_name, obj_name, obj_value):
        """
        init
        :param module_name:
        :param obj_name:
        :param obj_value:
        """
        super().__init__()
        self._module_name = module_name
        self._obj_name = obj_name
        self._obj_value = obj_value

    def run(self):
        """
        do the data sync
        :return:
        """
        pymodule = importlib.import_module(self._module_name)
        obj = pickle.loads(zlib.decompress(self._obj_value))
        mysetattr(pymodule, self._obj_name, obj)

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


class TaskFusionTask(OpTask):
    """
    Task to support task fusion tasks
    """

    def __init__(self, graph_id, task_id, json_str, options=None, soc_options=None):
        super().__init__(self)
        self.graph_id = graph_id
        self.task_id = task_id
        self._json_str = json_str
        self.build_type = 3
        self.options = options
        self._soc_options = soc_options
        self.op_env_cfg = None

    def __str__(self):
        """
        string representation
        :return:
        """
        return "taskID[{}.{}]".format(self.graph_id, self.task_id)

    def run(self):
        """
        do task fusion
        :return:
        """

        try:
            set_soc_info_before_compile(self.options)

            start = datetime.datetime.now(tz=timezone.utc)
            op_run_env_func(self.op_env_cfg, "prerun")
            build_res = compile_kernel_fusion(self._json_str)
            post_res = op_run_env_func(self.op_env_cfg, "postrun")
            end = datetime.datetime.now(tz=timezone.utc)
            infomsg = "run task fusion success. "\
                "task_id[{}], time:{}/{}"\
                .format(self.task_id, start, end-start)

            if build_res is not None:
                op_res_dict = build_res
            else:
                op_res_dict = {}
            return gen_task_res(self.build_type, self.graph_id, self.task_id,
                                0, "success", infomsg, op_res=json.dumps(op_res_dict),
                                post_res=post_res)

        except Exception:       # 'pylint: disable=broad-except
            except_msg, except_list_msg = te_log.except_msg()
            errmsg = "run task fusion fail. task_id:[{}], graph_id[{}]".format(self.task_id, self.graph_id)
            te_log.tefusion_log_full(te_log.LogLevel.WARN, "%s. json: [%s].\n", errmsg, self._json_str)
            op_run_env_func(self.op_env_cfg, "postrun")
            return gen_task_res(self.build_type, self.graph_id, self.task_id,
                                1, "", errmsg,
                                err_args="json_str:{}".format(self._json_str),
                                except_msg=except_msg,
                                except_tuple_msg=(except_list_msg, ""))


def compile_super_kernel(json_str):
    json_data = json.loads(json_str)
    kernel_name = json_data["kernel_name"]
    if 'ENABLE_SK_OPEN_SOURCE' in os.environ:
        ascendc_super_kernel_impl = "superkernel.super_kernel"
        opm = importlib.import_module(ascendc_super_kernel_impl)
        op_func = getattr(opm, "compile")
    else:
        ascendc_super_kernel_impl = "tbe.tikcpp.ascendc_super_kernel"
        opm = importlib.import_module(ascendc_super_kernel_impl)
        op_func = getattr(opm, "ascendc_super_kernel_plus")
    import tbe.common.context.op_context as op_context
    with op_context.OpContext("super_kernel"):
        op_func(json_data, kernel_name)
        json_file_path = op_context.get_context().get_build_res("json_file_path")
        if not json_file_path:
            from tbe.common.buildcfg import get_current_build_config
            json_file_path = os.path.join(get_current_build_config("kernel_meta_parent_dir"),
                "kernel_meta", json_data["kernel_name"] + ".json")
            logger.debug("json_file_path= %s.", json_file_path)
        build_res = {"json_file_path": json_file_path, \
                     "compile_info":op_context.get_context().get_compile_info(None)}
    return build_res


class SuperKernelTask(OpTask):
    """
    Task to support task fusion tasks
    """

    def __init__(self, graph_id, task_id, json_str, options=None):
        super().__init__(self)
        self.graph_id = graph_id
        self.task_id = task_id
        self._json_str = json_str
        self.build_type = 1
        self.op_env_cfg = None
        self.options = options

    def __str__(self):
        """
        string representation
        :return:
        """
        return "taskID[{}.{}]".format(self.graph_id, self.task_id)

    def run(self):
        """
        do task fusion
        :return:
        """

        try:
            start = datetime.datetime.now(tz=timezone.utc)
            op_run_env_func(self.op_env_cfg, "prerun")
            device_id = self.options.get('device_id', None)
            if device_id is not None and device_id != "":
                platform_info = init_platform_info(self.options)
                set_platform_info_res(int(device_id), platform_info)
            debug_dir = self.options.get("op_debug_dir")
            with build_config(kernel_meta_parent_dir=debug_dir, compatible=True):
                build_res = compile_super_kernel(self._json_str)
            post_res = op_run_env_func(self.op_env_cfg, "postrun")
            end = datetime.datetime.now(tz=timezone.utc)
            infomsg = "run super kernel success. "\
                "task_id[{}], time:{}/{}"\
                .format(self.task_id, start, end-start)

            if build_res is not None:
                op_res_dict = build_res
            else:
                op_res_dict = {}
            return gen_task_res(self.build_type, self.graph_id, self.task_id,
                                0, "success", infomsg, op_res=json.dumps(op_res_dict),
                                post_res=post_res)

        except Exception:       # 'pylint: disable=broad-except
            except_msg, except_list_msg = te_log.except_msg()
            errmsg = "run super kernel fail. task_id:[{}], graph_id[{}]".format(self.task_id, self.graph_id)
            te_log.tefusion_log_full(te_log.LogLevel.WARN, "%s. json: [%s].\n", errmsg, self._json_str)
            op_run_env_func(self.op_env_cfg, "postrun")
            return gen_task_res(self.build_type, self.graph_id, self.task_id,
                                1, "", errmsg,
                                err_args="json_str:{}".format(self._json_str),
                                except_msg=except_msg,
                                except_tuple_msg=(except_list_msg, ""))


    def desc(self):
        """
        task description in json format
        """
        op_desc = {
            "type:": "task fusion",
            "task id": self.task_id,
            "json_info": self._json_str
        }
        return json.dumps(op_desc)


class OpTuneSyncTask(OpTask):
    """
    Task to sync op tune params from parent to child process.
    """

    def __init__(self, module_name, func_name, func_params):
        """
        init
        :param module_name:
        :param func_name:
        :param func_params:
        """
        super().__init__()
        self._module_name = module_name
        self._func_name = func_name
        self._func_params = func_params

    def run(self):
        """
        do the data sync
        :return:
        """
        try:
            opm = importlib.import_module(self._module_name)
            opfunc = mygetattr(opm, self._func_name)
            if self._func_params is None:
                opfunc()
            else:
                params_list = self._func_params.split(",")
                opfunc(params_list)
            return
        except Exception:
            logger.warn("Executive function %s from %s failed, traceback message: %s",
                         self._func_name, self._module_name, traceback.format_exc())


class PySysPathTask(OpTask):
    """
    task to add directories to sys.path
    """

    def __init__(self, syspath):
        """
        init
        :param syspath: path needed to add to sys.path
        """
        super().__init__()
        self._syspath = syspath

    def run(self):
        """
        add directory to sys.path
        :return:
        """
        if self._syspath not in sys.path:
            sys.path.append(self._syspath)


class PyImportTask(OpTask):
    """
    task to import py modules
    """

    def __init__(self, module_list):
        """
        init
        :param module_list:
        """
        super().__init__()
        self._module_list = module_list.split(",")

    def run(self):
        """
        do python module import
        :return:
        """
        for mlist in self._module_list:
            if mlist:
                importlib.import_module(mlist)