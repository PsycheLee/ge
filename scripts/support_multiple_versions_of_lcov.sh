#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

get_lcov_major_version() {
    local major_version
    if ! major_version=$(set -o pipefail; lcov --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)*' | head -1 | cut -d. -f1); then
        echo "Error: Failed to parse LCOV major version number, please check 'lcov --version'." >&2
        exit 1
    fi
    echo "$major_version"
}

get_lcov_minor_version() {
    local minor_version
    if ! minor_version=$(set -o pipefail; lcov --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)*' | head -1 | cut -d. -f2); then
        echo "Error: Failed to parse LCOV minor version number, please check 'lcov --version'." >&2
        exit 1
    fi
    echo "$minor_version"
}

check_lcov_version_ge() {
    local expected_major="$1"
    local expected_minor="$2"
    local current_major=$(get_lcov_major_version)
    local current_minor=$(get_lcov_minor_version)
    
    if [ "$current_major" -gt "$expected_major" ] 2>/dev/null; then
        return 0
    elif [ "$current_major" -eq "$expected_major" ] 2>/dev/null; then
        if [ "$current_minor" -ge "$expected_minor" ] 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

add_lcov_ops_by_major_version() {
    local expected_major_version="$1"
    local ops_to_be_added="$2"
    if [ "$(get_lcov_major_version)" -ge $expected_major_version ] 2>/dev/null; then
        echo "$ops_to_be_added"
    fi
}

get_lcov_parallel_params() {
    local thread_count="$1"
    if [ -z "$thread_count" ]; then
        thread_count=4
    fi
    
    if check_lcov_version_ge 2 3; then
        # lcov 2.3 使用 --parallel N 格式
        # lcov 2.4+ 使用 --parallel --thread-count N 格式
        local minor=$(get_lcov_minor_version)
        if [ "$minor" -ge 4 ] 2>/dev/null; then
            echo "--parallel --thread-count ${thread_count}"
        else
            echo "--parallel ${thread_count}"
        fi
    fi
}

# Detect lcov version and set appropriate ignore-errors flag for compatibility
# lcov 1.x doesn't support --ignore-errors, but lcov 2.x requires it
# Sets global variables: LCOV_VERSION, LCOV_IGNORE_ERRORS
detect_lcov_ignore_errors() {
  LCOV_VERSION=$(lcov --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+' | head -1)
  LCOV_IGNORE_ERRORS=""

  if [ -n "$LCOV_VERSION" ]; then
    # Extract major version number
    LCOV_MAJOR="${LCOV_VERSION%%.*}"
    # lcov 2.0+ requires --ignore-errors for compatibility
    if [ "$LCOV_MAJOR" -ge 2 ] 2>/dev/null; then
      LCOV_IGNORE_ERRORS="mismatch,unused,negative"
      echo "Detected lcov version: $LCOV_VERSION, using --ignore-errors ${LCOV_IGNORE_ERRORS}"
    else
      echo "Detected lcov version: $LCOV_VERSION, not using --ignore-errors"
    fi
  else
    echo "Warning: Unable to detect lcov version, assuming version < 2.0"
  fi
}

get_lcov_parallel_ignore_errors() {
    local major=$(get_lcov_major_version)
    local minor=$(get_lcov_minor_version)
    
    # child 错误类型只在 lcov >= 2.3 的并行模式下有效
    # 其他版本不支持 child 参数，会导致 "unknown argument" 错误
    if [ "$major" -ge 2 ] 2>/dev/null; then
        if [ "$minor" -ge 3 ] 2>/dev/null; then
            # lcov 2.3+ 并行模式：包含 child
            echo "--ignore-errors child,inconsistent,negative,mismatch"
        else
            # lcov 2.0-2.2：不含 child（不支持）
            echo "--ignore-errors inconsistent,negative,mismatch"
        fi
    fi
}

get_lcov_base_ignore_errors() {
    local major=$(get_lcov_major_version)
    
    # 基础错误处理（用于非并行模式）
    if [ "$major" -ge 2 ] 2>/dev/null; then
        echo "--ignore-errors inconsistent,negative,mismatch"
    fi
}

get_lcov_unexecuted_blocks_param() {
    local major=$(get_lcov_major_version)
    
    if [ "$major" -ge 2 ] 2>/dev/null; then
        echo "--rc geninfo_unexecuted_blocks=1"
    fi
}
