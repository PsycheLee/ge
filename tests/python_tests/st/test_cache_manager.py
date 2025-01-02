#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

import os.path
import time
import unittest
import ctypes

from llm_datadist import *
from llm_datadist.v2.llm_types import RegisterMemStatus, Cache
from llm_datadist.utils.utils import (check_uint64, check_int64,check_int32,
                                      check_uint32, check_list_int32, check_uint16)

_INVALID_ID = 2 ** 64 - 1


class LlmCacheManagerSt(unittest.TestCase):
    llm_datadist = None
    cache = None
    blocks_cache = None

    @classmethod
    def setUpClass(cls):
        "Hook method for setting up class fixture before running tests in the class."
        cls.llm_datadist = LLMDataDist(LLMRole.PROMPT, 1)
        cls.llm_datadist.init(cls._engine_options())

    @classmethod
    def tearDownClass(cls):
        "Hook method for deconstructing the class fixture after running all tests in the class."
        cls.llm_datadist.finalize()

    def setUp(self) -> None:
        os.environ['ASCEND_GLOBAL_LOG_LEVEL'] = '1'
        print("Begin ", self._testMethodName)

    def tearDown(self) -> None:
        print("End ", self._testMethodName)

    @staticmethod
    def _engine_options():
        engine_options = {"llm.EnableCacheManager": "1", "llm.MemPoolConfig": "{\"memory_size\": 102428800}"}
        engine_options['ge.exec.deviceId'] = "0"
        return engine_options

    # method name test_#num_xxx make sure test order
    def test_1_register_cache(self):
        cache_mgr = self.llm_datadist.cache_manager
        with self.assertRaises(ValueError):
            cache_desc = CacheDesc(-1, [2, 4], DataType.DT_INT8, Placement.DEVICE)
        with self.assertRaises(ValueError):
            cache_desc = CacheDesc(-1, [2, 4], DataType.DT_INT8, Placement.DEVICE, \
                                  seq_len_dim_index = ctypes.c_uint64(2**64 - 1).value)
        cache_desc = CacheDesc(1, [2, 4], DataType.DT_INT8, Placement.DEVICE)
        cache = cache_mgr.register_cache(cache_desc, [1])
        print(cache.cache_desc)
        print(cache.tensor_addrs)
        self.assertEqual(cache.cache_id, 1)

    # method name test_#num_xxx make sure test order
    def test_2_register_blocks_cache(self):
        cache_mgr = self.llm_datadist.cache_manager
        cache_desc = CacheDesc(1, [2, 4], DataType.DT_INT8, Placement.DEVICE)
        blocks_cache_key = BlocksCacheKey(1, 100)
        blocks_cache = cache_mgr.register_blocks_cache(cache_desc, [1], blocks_cache_key)
        self.assertEqual(blocks_cache.cache_id, 2)

    # method name test_#num_xxx make sure test ordercomm_id = self.llm_datadist.link("",{1: 0, 2: 1}, '{"server_list":[{"device":[{}]}]}')
    def test_3_link_suc(self):
        comm_id = self.llm_datadist.link("link", {1: 0, 2: 1}, '{"server_list":[{"device":[{}]}]}')
        print("comm_id:", comm_id)
        self.assertEqual(comm_id, 1)
        time.sleep(1)
        ret = self.llm_datadist.query_register_mem_status(comm_id)
        print("test_3_link_suc check ret:", ret)
        self.assertEqual(ret, RegisterMemStatus.OK)

    def test_4_allocate_blocks_cache(self):
        cache_mgr = self.llm_datadist.cache_manager
        cache_desc = CacheDesc(1, [2, 4], DataType.DT_INT8, Placement.DEVICE)
        blocks_cache_key = BlocksCacheKey(2, 0)
        blocks_cache = cache_mgr.allocate_blocks_cache(cache_desc, blocks_cache_key)
        print(blocks_cache.cache_id)
        LlmCacheManagerSt.blocks_cache = blocks_cache

    def test_5_allocate_cache(self):
        cache_mgr = self.llm_datadist.cache_manager
        cache_desc = CacheDesc(1, [2, 4], DataType.DT_INT8, Placement.DEVICE)
        cache_keys = [CacheKey(2, 0, 0), CacheKey(2, 1, 0)]
        LlmCacheManagerSt.cache = cache_mgr.allocate_cache(cache_desc, cache_keys)

    def test_6_copy_blocks(self):
        cache_mgr = self.llm_datadist.cache_manager
        cache_mgr.copy_blocks(LlmCacheManagerSt.blocks_cache, {0: [1]})

    def test_6_copy_cache(self):
        cache_mgr = self.llm_datadist.cache_manager
        cache_desc = CacheDesc(1, [2, 4], DataType.DT_INT8, Placement.DEVICE)
        dst_cache = cache_mgr.allocate_cache(cache_desc)
        cache_mgr.copy_cache(dst_cache, LlmCacheManagerSt.cache)
        cache_mgr.deallocate_cache(dst_cache)

    def test_7_pull_blocks(self):
        cache_mgr = self.llm_datadist.cache_manager
        cache_desc = CacheDesc(1, [2, 4], DataType.DT_INT8, Placement.DEVICE)
        dst_blocks_cache = cache_mgr.allocate_blocks_cache(cache_desc)
        src_blocks_cache_key = BlocksCacheKey(2, 0)
        cache_mgr.pull_blocks(src_blocks_cache_key, dst_blocks_cache, [0], [0])
        cache_mgr.deallocate_blocks_cache(dst_blocks_cache)

    def test_7_pull_blocks_2(self):
        cache_mgr = self.llm_datadist.cache_manager
        cache_desc = CacheDesc(1, [2, 4], DataType.DT_INT8, Placement.DEVICE)
        dst_blocks_cache = cache_mgr.allocate_blocks_cache(cache_desc)
        cache_key = CacheKey(2, 0, 0)
        cache_mgr.pull_blocks(cache_key, dst_blocks_cache, [], [0])
        cache_mgr.deallocate_blocks_cache(dst_blocks_cache)

    def test_7_pull_cache(self):
        cache_mgr = self.llm_datadist.cache_manager
        cache_desc = CacheDesc(1, [2, 4], DataType.DT_INT8, Placement.DEVICE)
        dst_cache = cache_mgr.allocate_cache(cache_desc)
        cache_key = CacheKey(2, 1, 0)
        with self.assertRaises(LLMException) as ex:
            cache_mgr.pull_cache(cache_key, dst_cache, 0, 4, src_layer_range=range(1), dst_layer_range=range(1))
        self.assertEqual(ex.exception.status_code, LLMStatusCode.LLM_PARAM_INVALID)
        cache_mgr.pull_cache(cache_key, dst_cache, 0, 4)
        cache_mgr.deallocate_cache(dst_cache)

    def test_8_deallocate_blocks_cache(self):
        cache_mgr = self.llm_datadist.cache_manager
        cache_mgr.deallocate_blocks_cache(LlmCacheManagerSt.blocks_cache)

    def test_8_deallocate_cache(self):
        cache_mgr = self.llm_datadist.cache_manager
        cache_mgr.deallocate_cache(LlmCacheManagerSt.cache)

    def test_9_0_remove_cache_key(self):
        cache_mgr = self.llm_datadist.cache_manager
        cache_mgr.remove_cache_key(CacheKey(2, 0, 0))
        cache_mgr.remove_cache_key(CacheKey(2, 1, 0))

    @staticmethod
    def _allocate_npu_cache(kv_cache_manager, block_size, num_block, num_tensors):
        npu_cache_desc = CacheDesc(num_tensors=num_tensors, shape=[num_block, block_size],
                                   data_type=DataType.DT_FLOAT16)
        npu_cache_key = BlocksCacheKey(0, 0)
        cache = kv_cache_manager.allocate_blocks_cache(npu_cache_desc, npu_cache_key)
        return cache, npu_cache_key

    @staticmethod
    def _allocate_cpu_cache(kv_cache_manager, block_size, num_block, num_tensors):
        # DT没有友好的方式创建cpu tensor，用npu接口模拟
        cpu_cache_desc = CacheDesc(num_tensors=num_tensors, shape=[num_block, block_size],
                                   data_type=DataType.DT_FLOAT16)
        cpu_cache_key = BlocksCacheKey(1, 1)
        cache = kv_cache_manager.allocate_blocks_cache(cpu_cache_desc, cpu_cache_key)
        cpu_cache_desc = CacheDesc(num_tensors=num_tensors, shape=[num_block, block_size],
                                   data_type=DataType.DT_FLOAT16, placement=Placement.HOST)
        return Cache.create_cpu_cache(cpu_cache_desc, cache.tensor_addrs), cache

    def test_9_0_swap_blocks(self):
        cache_manager = self.llm_datadist.cache_manager
        # allocate npu cache
        npu_cache, npu_cache_key = self._allocate_npu_cache(cache_manager, 64 * 1024, 10, 10)
        cpu_cache, tmp_cache = self._allocate_cpu_cache(cache_manager, 64 * 1024, 20, 10)
        src_to_dst = {3: 4, 0: 0, 1: 1, 2: 2, 5: 6, 6: 7, 7: 8, 9: 9}
        cache_manager.swap_blocks(npu_cache, cpu_cache, src_to_dst)
        cache_manager.swap_blocks(cpu_cache, npu_cache, src_to_dst)
        cache_manager.deallocate_blocks_cache(npu_cache)
        cache_manager.deallocate_blocks_cache(cpu_cache)

    def test_9_1_check_capacity(self):
        self.llm_datadist.switch_role(LLMRole.DECODER)

    def test_9_2_cache_key(self):
        with self.assertRaisesRegex(LLMException, "cluster_id is required"):
            CacheKey(req_id=1, model_id=1, prefix_id=1)

        with self.assertRaisesRegex(LLMException, "req_id is required"):
            CacheKey(cluster_id=1, model_id=1, prefix_id=1)

        with self.assertRaisesRegex(LLMException, "Unsupported"):
            CacheKey(cluster_id=1, req_id=1, prefix_id1=1)

        cache_key = CacheKey(1, 1, 1, 1)
        self.assertEqual(cache_key.cluster_id, 1)
        self.assertEqual(cache_key.req_id, 1)
        self.assertEqual(cache_key.model_id, 1)
        self.assertEqual(cache_key.prefix_id, 1)

        cache_key = CacheKey(cluster_id=1, req_id=1, model_id=1, prefix_id=1)
        self.assertEqual(cache_key.cluster_id, 1)
        self.assertEqual(cache_key.req_id, 1)
        self.assertEqual(cache_key.model_id, 1)
        self.assertEqual(cache_key.prefix_id, 1)

        with self.assertRaises(ValueError):
            cache_key = CacheKey(cluster_id=-1, req_id=1, model_id=1, prefix_id=1)

        cache_key = CacheKey(prompt_cluster_id=1, req_id=1, model_id=1, prefix_id=1)
        self.assertEqual(cache_key.cluster_id, 1)
        self.assertEqual(cache_key.req_id, 1)
        self.assertEqual(cache_key.model_id, 1)
        self.assertEqual(cache_key.prefix_id, 1)

        with self.assertRaisesRegex(TypeError, "only support"):
            BlocksCacheKey("aa")

        with self.assertRaisesRegex(LLMException, "cluster_id is required"):
            BlocksCacheKey(model_id=1)

        cache_key = BlocksCacheKey(1, 1)
        self.assertEqual(cache_key.cluster_id, 1)
        self.assertEqual(cache_key.model_id, 1)

        cache_key = BlocksCacheKey(prompt_cluster_id=1, model_id=1)
        self.assertEqual(cache_key.cluster_id, 1)
        self.assertEqual(cache_key.model_id, 1)

    # keep last
    def test_9_9_unlink_suc(self):
        self.llm_datadist.unlink(1)

    def test_transfer_cache(self):
        cache_mgr = self.llm_datadist.cache_manager
        cache_desc = CacheDesc(8, [2, 8], DataType.DT_INT8, Placement.DEVICE)
        kv_cache = cache_mgr.allocate_cache(cache_desc)

        dst_addrs_1 = [10000000, 20000000, 30000000, 40000000, 50000000, 60000000]
        transfer_config_1 = TransferConfig(1, dst_addrs_1, range(0, 3))
        dst_addrs_2 = [10000000, 20000000, 30000000, 40000000]
        transfer_config_2 = TransferConfig(2, dst_addrs_2, range(2, 4))
        transfer_configs = [transfer_config_1, transfer_config_2]
        with self.assertRaises(TypeError):
            _ = cache_mgr.transfer_cache_async(None, None, transfer_configs)
        with self.assertRaises(TypeError):
            _ = cache_mgr.transfer_cache_async("cache", None, transfer_configs)
        with self.assertRaises(TypeError):
            _ = cache_mgr.transfer_cache_async(kv_cache, None, transfer_configs)
        cache_mgr.deallocate_cache(kv_cache)

    def test_remote_cache_accessible_config(self):
        config = LlmConfig()
        config.device_id = 0
        config.enable_cache_manager = True
        self.assertEqual(config.gen_options().get('llm.EnableRemoteCacheAccessible'), None)
        config.enable_remote_cache_accessible = False
        self.assertEqual(config.gen_options().get('llm.EnableRemoteCacheAccessible'), None)
        config.enable_remote_cache_accessible = True
        self.assertEqual(config.gen_options().get('llm.EnableRemoteCacheAccessible'), "1")