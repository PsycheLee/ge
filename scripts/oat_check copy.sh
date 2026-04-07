#!/bin/sh
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# OAT Pre-commit Check Script (for pre-commit framework)
# This script is called by pre-commit framework automatically
#

# --- Self-healing: strip Windows CRLF line endings ---
# When this script is edited on Windows, Git may introduce \r\n line endings
# which cause "command not found" or syntax errors on Linux/macOS.
# Solution: detect and strip \r in-place, then re-exec with a clean copy.
# This block intentionally runs before 'set -e'.

set -e
