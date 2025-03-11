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
from llm_datadist.utils.utils import (check_uint64, check_int64, check_int32,
                                      check_uint32, check_list_int32, check_uint16)

_INVALID_ID = 2 ** 64 - 1


class LlmCacheManagerSt(unittest.TestCase):

    def setUp(self) -> None:
        print("Begin ", self._testMethodName)
        config = LlmConfig()
        config.device_id = 0
        config.enable_cache_manager = True
        config.enable_remote_cache_accessible = True
        config.mem_pool_cfg = "{\"memory_size\": 102428800}"
        config.device_id = 0
        engine_options = config.generate_options()
        self.llm_datadist = LLMDataDist(LLMRole.PROMPT, 1)
        self.llm_datadist.init(engine_options)
        self.has_exception = False

    def tearDown(self) -> None:
        print("End ", self._testMethodName)
        self.llm_datadist.finalize()

    def create_link(self):
        comm_id = self.llm_datadist.link("link", {1: 0, 2: 1}, '{"server_list":[{"device":[{}]}]}')
        self.assertEqual(comm_id, 1)
        time.sleep(0.01)
        ret = self.llm_datadist.query_register_mem_status(comm_id)
        self.assertEqual(ret, RegisterMemStatus.OK)

    def test_remote_cache_accessible_config(self):
        config = LlmConfig()
        config.device_id = 0
        config.enable_cache_manager = True
        self.assertEqual(config.gen_options().get('llm.EnableRemoteCacheAccessible'), None)
        config.enable_remote_cache_accessible = False
        self.assertEqual(config.gen_options().get('llm.EnableRemoteCacheAccessible'), None)
        config.enable_remote_cache_accessible = True
        self.assertEqual(config.gen_options().get('llm.EnableRemoteCacheAccessible'), "1")

    def test_unlink(self):
        self.create_link()
        comm_id = self.llm_datadist.link("link2", {1: 0, 2: 1}, '{"server_list":[{"device":[{}]}]}')
        self.assertEqual(comm_id, 2)
        time.sleep(0.01)
        ret = self.llm_datadist.query_register_mem_status(comm_id)
        self.assertEqual(ret, RegisterMemStatus.OK)
        try:
            self.llm_datadist.unlink(1)
        except:
            self.has_exception = True
        self.assertEqual(self.has_exception, False)
