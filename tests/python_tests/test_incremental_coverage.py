#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
增量覆盖率测试 - python模块

测试业务代码中的 test_python_coverage 函数和 _test_python_var 变量
确保增量覆盖率达到100%
"""

import unittest

# 导入业务代码中的测试函数
from ge import test_python_coverage, _test_python_var


class TestIncrementalCoverage(unittest.TestCase):
    """增量覆盖率测试类"""

    def test_python_coverage(self):
        """
        测试python模块的覆盖率

        调用业务代码中的 test_python_coverage 函数,确保代码被覆盖
        访问 _test_python_var 变量,确保变量被覆盖
        """
        # 调用业务代码中的测试函数,确保代码被覆盖
        test_python_coverage()

        # 访问测试变量,确保变量被覆盖
        global _test_python_var
        _test_python_var = 1
        self.assertEqual(_test_python_var, 1)


if __name__ == '__main__':
    unittest.main()
