#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#-------------------------------------------------------------------
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# content of test_sample.py
import os.path
import time
import unittest
from llm_datadist import Tensor, LLMEngine, LlmConfig, LLMRole, ModelConfig, LLMReq, LLMStatusCode, DataType, \
    LLMClusterInfo, LLMException, TensorDesc
import numpy as np


class LlmEngineSt(unittest.TestCase):
    def setUp(self) -> None:
        print("Begin ", self._testMethodName)

    def tearDown(self) -> None:
        print("End ", self._testMethodName)

    def test_is_flow_model(self):
        llm_config = LlmConfig()
        cluster_str = '{"cluster_id": 1,"logic_device_id":["0:0:0:0"],"listen_ip_info":[{"ip":"192.168.1.1", "port":26000}]}'
        hcom_str = '{"comm_group":[{"group_name":"prompt_group","group_rank_list":"[0]"}]}'
        llm_config.cluster_info = cluster_str
        self.assertEqual("16885952" in llm_config.cluster_info, True)
        llm_config.hcom_cluster_config = hcom_str
        llm_config.nn_execute_timeout = 12000
        llm_config.sync_kv_timeout = 12000
        llm_config.process_request_timeout = 12000
        llm_config.output_max_size = 100000
        llm_config.buf_pool_cfg = '{"buf_cfg":[{"total_size":2097152,"blk_size":256,"max_buf_size":8192]}'
        engine_options = llm_config.gen_options()
        llm_engine = LLMEngine(LLMRole.PROMPT, 1, "auto")

        model_config = ModelConfig()
        model_config.ge_options = {
            "ge.flowGraphMemMaxSize": "10000000"
        }
        model_config.input_batch_dim_index = "0";
        model_config.input_shapes = "1,8192";
        model_config.input_dtypes = [DataType.DT_STRING]
        model_config.output_nums = "1"
        model_config.ref_input_shapes = "1,8192;1,8192"
        model_config.ref_input_dtypes = [DataType.DT_STRING, DataType.DT_STRING]
        model_config.is_flow_model = True
        model_options = model_config.gen_options()
        llm_model = llm_engine.add_model([""], model_options)
        try:
            llm_engine.init(engine_options)
        except RuntimeError as e:
            self.assertEqual("LLM_PARAM_INVALID" in e.__str__(), True)

    def test_string_tensor(self):
        llm_config = LlmConfig()
        cluster_str = '{"cluster_id": 1,"logic_device_id":["0:0:0:0"],"listen_ip_info":[{"ip":1, "port":26000}]}'
        hcom_str = '{"comm_group":[{"group_name":"prompt_group","group_rank_list":"[0]"}]}'
        llm_config.cluster_info = cluster_str
        llm_config.hcom_cluster_config = hcom_str
        llm_config.nn_execute_timeout = 12000
        llm_config.sync_kv_timeout = 12000
        llm_config.process_request_timeout = 12000
        llm_config.output_max_size = 100000
        engine_options = llm_config.gen_options()
        llm_engine = LLMEngine(LLMRole.PROMPT, 1, "auto")

        model_config = ModelConfig()
        model_config.ge_options = {
            "ge.flowGraphMemMaxSize": "10000000"
        }
        model_config.input_batch_dim_index = "0";
        model_config.input_shapes = "1,8192";
        model_config.input_dtypes = [DataType.DT_STRING]
        model_config.output_nums = "1"
        model_config.ref_input_shapes = "1,8192;1,8192"
        model_config.ref_input_dtypes = [DataType.DT_STRING, DataType.DT_STRING]
        model_options = model_config.gen_options()
        llm_model = llm_engine.add_model([os.path.abspath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om")],
                                         model_options)
        self.assertEqual(llm_engine.init(engine_options), LLMStatusCode.LLM_SUCCESS)

        arr1 = np.array([["sss" for i in range(8192)]])
        src_type = arr1.dtype
        tensor = Tensor(arr1)
        self.assertEqual(tensor.numpy(True).dtype, src_type)

        req = LLMReq()
        req.req_id = 0
        req.prompt_cluster_id = 1
        outputs = llm_model.predict(req, [tensor])
        self.assertEqual(outputs[0].numpy().shape[1], 256)

    def test_decoder(self):
        llm_config = LlmConfig()
        cluster_str = '{"cluster_id": 1,"logic_device_id":["0:0:0:0"]}'
        hcom_str = '{"comm_group":[{"group_name":"prompt_group","group_rank_list":"[0]"}]}'
        llm_config.cluster_info = cluster_str
        llm_config.hcom_cluster_config = hcom_str
        llm_config.nn_execute_timeout = 12000
        llm_config.sync_kv_timeout = 12000
        llm_config.process_request_timeout = 12000
        llm_config.output_max_size = 100000
        engine_options = llm_config.gen_options()
        llm_engine = LLMEngine(LLMRole.DECODER, 1, "manual")

        model_paths = [os.path.abspath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om")]
        model_config = ModelConfig()
        model_config.ge_options = {
            "ge.flowGraphMemMaxSize": "10000000"
        }
        model_config.input_batch_dim_index = "0";
        model_config.input_shapes = "1,8192";
        model_config.input_dtypes = [DataType.DT_FLOAT]
        model_config.output_nums = "1"
        model_config.ref_input_shapes = "1,8192;1,8192"
        model_config.ref_input_dtypes = [DataType.DT_FLOAT, DataType.DT_FLOAT]
        model_options = model_config.gen_options()
        llm_model = llm_engine.add_model(model_paths, model_options)
        self.assertEqual(llm_engine.init(engine_options), LLMStatusCode.LLM_SUCCESS)

        cluster = LLMClusterInfo()
        cluster.remote_cluster_id = 1
        cluster.remote_role_type = LLMRole.PROMPT
        self.assertEqual(cluster.remote_role_type, LLMRole.PROMPT)
        self.assertEqual(cluster.remote_cluster_id, 1)
        cluster.append_local_ip_info("192.168.1.1", 26000)
        cluster.append_remote_ip_info(1, 26000)
        try:
            llm_engine.link_clusters([cluster], -1)
        except Exception as e:
            self.assertEqual("Param timeout" in e.__str__(), True)
        ret, rets = llm_engine.link_clusters([cluster])
        self.assertEqual(ret.is_ok(), True)
        self.assertEqual(ret.status_code, LLMStatusCode.LLM_SUCCESS)

        req = LLMReq()
        req.req_id = 0
        req.prompt_cluster_id = 1
        req.decoder_cluster_id = 1
        llm_model.pull_kv(req)
        llm_model.merge_kv(req, 0)

        arr1 = np.array([[1 for i in range(8192)]], np.float32)
        tensor = Tensor(arr1)
        print(tensor.numpy().shape)
        outputs = llm_model.predict([req], [tensor])
        self.assertEqual(outputs[0].numpy().shape[1], 256)
        model_status = llm_model.fetch_status()
        print("num_free_blocks:", model_status.num_free_blocks)

        engine_status = llm_engine.fetch_status()
        print("num_free_blocks:", engine_status.num_free_blocks)

        llm_engine.complete_request(req)
        ret, rets = llm_engine.unlink_clusters([cluster])
        self.assertEqual(ret.is_ok(), True)
        llm_engine.finalize()

        try:
            llm_engine.complete_request(req)
        except Exception as e:
            self.assertEqual("not initialized" in e.__str__(), True)

    def test_decoder_auto(self):
        llm_config = LlmConfig()
        cluster_str = '{"cluster_id": 1,"logic_device_id":["0:0:0:0"]}'
        hcom_str = '{"comm_group":[{"group_name":"prompt_group","group_rank_list":"[0]"}]}'
        llm_config.cluster_info = cluster_str
        llm_config.hcom_cluster_config = hcom_str
        llm_config.nn_execute_timeout = 12000
        llm_config.sync_kv_timeout = 12000
        llm_config.process_request_timeout = 12000
        llm_config.output_max_size = 100000
        engine_options = llm_config.gen_options()
        llm_engine = LLMEngine(LLMRole.DECODER, 1, "auto")

        model_paths = [os.path.abspath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om")]
        model_config = ModelConfig()
        model_config.ge_options = {
            "ge.flowGraphMemMaxSize": "10000000"
        }
        model_config.input_batch_dim_index = "0";
        model_config.input_shapes = "1,8192";
        model_config.input_dtypes = [DataType.DT_FLOAT]
        model_config.output_nums = "1"
        model_config.ref_input_shapes = "1,8192;1,8192"
        model_config.ref_input_dtypes = [DataType.DT_FLOAT, DataType.DT_FLOAT]
        model_options = model_config.gen_options()
        llm_model = llm_engine.add_model(model_paths, model_options)
        self.assertEqual(llm_engine.init(engine_options), LLMStatusCode.LLM_SUCCESS)

        cluster = LLMClusterInfo()
        cluster.remote_cluster_id = 1
        cluster.append_local_ip_info(1, 26000)
        cluster.append_remote_ip_info(1, 26000)
        ret, rets = llm_engine.link_clusters([cluster], 5000)
        self.assertEqual(ret.is_ok(), True)

        req = LLMReq()
        req.req_id = 0
        req.prompt_cluster_id = 1
        req.decoder_cluster_id = 1

        arr1 = np.array([[1 for i in range(8192)]], np.float32)
        tensor = Tensor(arr1)
        print(tensor.numpy().shape)
        outputs = llm_model.predict(req, [tensor])
        self.assertEqual(outputs[0].numpy().shape[1], 256)

        try:
            llm_engine.init(engine_options)
        except Exception as e:
            self.assertEqual("has been inited" in e.__str__(), True)

    def test_llm(self):
        llm_config = LlmConfig()
        cluster_str = '{"cluster_id": 1,"logic_device_id":["0:0:0:0"],"listen_ip_info":[{"ip":1, "port":26000}]}'
        hcom_str = '{"comm_group":[{"group_name":"prompt_group","group_rank_list":"[0]"}]}'
        llm_config.cluster_info = cluster_str
        llm_config.hcom_cluster_config = hcom_str
        llm_config.nn_execute_timeout = 12000
        llm_config.sync_kv_timeout = 12000
        llm_config.process_request_timeout = 12000
        llm_config.output_max_size = 100000
        engine_options = llm_config.gen_options()
        llm_engine = LLMEngine(LLMRole.PROMPT, 1, "auto")

        model_paths = [os.path.abspath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om")]
        model_config = ModelConfig()
        model_config.ge_options = {
            "ge.flowGraphMemMaxSize": "10000000"
        }
        model_config.input_batch_dim_index = "0";
        model_config.input_shapes = "1,8192";
        model_config.input_dtypes = [DataType.DT_FLOAT]
        model_config.output_nums = "1"
        model_config.ref_input_shapes = "1,8192;1,8192"
        model_config.ref_input_dtypes = [DataType.DT_FLOAT, DataType.DT_FLOAT]
        model_options = model_config.gen_options()
        llm_model = llm_engine.add_model(model_paths, model_options)
        self.assertEqual(llm_engine.init(engine_options), LLMStatusCode.LLM_SUCCESS)

        arr1 = np.array([[1 for i in range(8192)]], np.float32)
        tensor = Tensor(arr1)

        preload_req = LLMReq()
        preload_req.prefix_id = 0
        preload_req.prompt_cluster_id = 1
        llm_model.preload_prompt_prefix(preload_req, [tensor])

        req = LLMReq()
        req.req_id = 0
        req.prompt_cluster_id = 1
        outputs = llm_model.predict(req, [tensor])

        self.assertEqual(outputs[0].numpy().shape[1], 256)
        llm_model.release_prompt_prefix(preload_req)

        try:
            outputs = llm_model.predict([req], [tensor])
        except LLMException as exeception:
            print("predict failed.")
            self.assertEqual(exeception.status_code, LLMStatusCode.LLM_PARAM_INVALID)

        try:
            llm_model.pull_kv(req)
        except ValueError as e:
            self.assertEqual("role" in e.__str__(), True)

    def test_flow_model_fail(self):
        llm_config = LlmConfig()
        cluster_str = '{"cluster_id": 1,"logic_device_id":["0:0:0:0"],"listen_ip_info":[{"ip":1, "port":26000}]}'
        hcom_str = '{"comm_group":[{"group_name":"prompt_group","group_rank_list":"[0]"}]}'
        llm_config.cluster_info = cluster_str
        llm_config.hcom_cluster_config = hcom_str
        llm_config.nn_execute_timeout = 12000
        llm_config.sync_kv_timeout = 12000
        llm_config.process_request_timeout = 12000
        llm_config.output_max_size = 100000
        engine_options = llm_config.gen_options()
        llm_engine = LLMEngine(LLMRole.PROMPT, 1, "auto")

        model_config = ModelConfig()
        model_config.ge_options = {
            "ge.flowGraphMemMaxSize": "10000000"
        }
        model_config.input_batch_dim_index = "0";
        model_config.input_shapes = "1,8192";
        model_config.input_dtypes = [DataType.DT_FLOAT]
        model_config.output_nums = "1"
        model_config.ref_input_shapes = "1,8192;1,8192"
        model_config.ref_input_dtypes = [DataType.DT_FLOAT, DataType.DT_FLOAT]
        model_options = model_config.gen_options()
        llm_model = llm_engine.add_model([""], model_options)
        try:
            llm_engine.init(engine_options)
        except Exception as e:
            self.assertEqual("LLMStatusCode.LLM_PARAM_INVALID" in e.__str__(), True)

    def test_postprocess_fail(self):
        llm_config = LlmConfig()
        cluster_str = '{"cluster_id": 1,"logic_device_id":["0:0:0:0"],"listen_ip_info":[{"ip":1, "port":26000}]}'
        hcom_str = '{"comm_group":[{"group_name":"prompt_group","group_rank_list":"[0]"}]}'
        llm_config.cluster_info = cluster_str
        llm_config.hcom_cluster_config = hcom_str
        llm_config.nn_execute_timeout = 12000
        llm_config.sync_kv_timeout = 12000
        llm_config.process_request_timeout = 12000
        llm_config.output_max_size = 100000
        engine_options = llm_config.gen_options()
        llm_engine = LLMEngine(LLMRole.PROMPT, 1, "auto")

        model_config = ModelConfig()
        model_config.ge_options = {
            "ge.flowGraphMemMaxSize": "10000000"
        }
        model_config.input_batch_dim_index = "0";
        model_config.input_shapes = "1,8192";
        model_config.input_dtypes = [DataType.DT_FLOAT]
        model_config.output_nums = "1"
        model_config.ref_input_shapes = "1,8192;1,8192"
        model_config.ref_input_dtypes = [DataType.DT_FLOAT, DataType.DT_FLOAT]
        model_config.postprocess_input_shapes = "1,8192";
        model_config.postprocess_input_dtypes = [DataType.DT_FLOAT]
        model_config.postprocess_output_nums = "1"
        model_options = model_config.gen_options()
        llm_model = llm_engine.add_model([os.path.abspath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om")],
                                         model_options, "1.om")
        try:
            llm_engine.init(engine_options)
        except Exception as e:
            self.assertEqual("LLMStatusCode.LLM_FAILED" in e.__str__(), True)

    def test_page_attention(self):
        llm_config = LlmConfig()
        cluster_str = '{"cluster_id": 1,"logic_device_id":["0:0:0:0"],"listen_ip_info":[{"ip":1, "port":26000}]}'
        hcom_str = '{"comm_group":[{"group_name":"prompt_group","group_rank_list":"[0]"}]}'
        llm_config.cluster_info = cluster_str
        llm_config.hcom_cluster_config = hcom_str
        llm_config.nn_execute_timeout = 12000
        llm_config.sync_kv_timeout = 12000
        llm_config.process_request_timeout = 12000
        llm_config.output_max_size = 100000
        engine_options = llm_config.gen_options()
        llm_engine = LLMEngine(LLMRole.PROMPT, 1, "auto")

        model_config = ModelConfig()
        model_config.ge_options = {
            "ge.flowGraphMemMaxSize": "10000000"
        }
        model_config.input_batch_dim_index = "0"
        model_config.input_shapes = "1,8192"
        model_config.input_dtypes = [DataType.DT_FLOAT]
        model_config.output_nums = "1"
        model_config.ref_input_shapes = "1,8192;1,8192"
        model_config.ref_input_dtypes = [DataType.DT_FLOAT, DataType.DT_FLOAT]
        model_config.enable_page_attention = True
        model_config.page_attention_block_num = 1024
        model_config.page_attention_max_prompt_len = 1024
        model_config.page_attention_max_seq_num = 1024
        model_config.page_attention_max_seq_len = 1024
        model_config.page_attention_single_block_size = 1024
        model_options = model_config.gen_options()
        llm_model = llm_engine.add_model([os.path.abspath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om")],
                                         model_options)
        self.assertEqual(llm_engine.init(engine_options), LLMStatusCode.LLM_SUCCESS)

    def test_pipiline_model(self):
        llm_config = LlmConfig()
        cluster_str = '{"cluster_id": 1,"logic_device_id":["0:0:0:0", "0:0:0:1"],"listen_ip_info":[{"ip":1, "port":26000},{"ip":2, "port":26000}]}'
        hcom_str = '{"comm_group":[{"group_name":"prompt_group","group_rank_list":"[0,1]"}]}'
        llm_config.cluster_info = cluster_str
        llm_config.hcom_cluster_config = hcom_str
        llm_config.nn_execute_timeout = 12000
        llm_config.sync_kv_timeout = 12000
        llm_config.process_request_timeout = 12000
        llm_config.output_max_size = 100000
        engine_options = llm_config.gen_options()
        llm_engine = LLMEngine(LLMRole.PROMPT, 1, "auto")

        model_config = ModelConfig()
        model_config.ge_options = {
            "ge.flowGraphMemMaxSize": "10000000"
        }
        model_config.input_batch_dim_index = "0"
        model_config.input_shapes = "1,8192"
        model_config.input_dtypes = [DataType.DT_FLOAT]
        model_config.output_nums = "1"
        model_config.ref_input_shapes = "1,8192;1,8192"
        model_config.ref_input_dtypes = [DataType.DT_FLOAT, DataType.DT_FLOAT]
        model_config.kv_cache_counts = "1;1"
        model_config.pipeline_input_indices = "0;0"
        model_config.pipeline_execution = False
        model_config.output_mapping = "mapping"
        model_options = model_config.gen_options()
        llm_model = llm_engine.add_model([os.path.abspath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om"),
                                          os.path.abspath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om")],
                                         model_options)
        self.assertEqual(llm_engine.init(engine_options), LLMStatusCode.LLM_SUCCESS)

    def test_tensor_invalid(self):
        arr1 = np.random.rand(2, 3)
        arr1 = np.array(arr1, np.float32)
        tensor_desc = TensorDesc(DataType.DT_INT32, (2, 4))
        try:
            tensor = Tensor(arr1, tensor_desc)
        except Exception as e:
            print(e)
            self.assertEqual("shape of data" in e.__str__(), True)
        tensor_desc = TensorDesc(DataType.DT_INT32, (2, 3))
        try:
            tensor = Tensor(arr1, tensor_desc)
        except Exception as e:
            print(e)
            self.assertEqual("dtype of data" in e.__str__(), True)
        arr1 = np.array([], np.void)
        try:
            tensor = Tensor(arr1)
        except Exception as e:
            print(e)
            self.assertEqual("only support" in e.__str__(), True)


