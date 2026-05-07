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

get_lcov_version() {
    local version
    if ! version=$(set -o pipefail; lcov --version | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)*' | head -1); then
        echo "Error: Failed to parse LCOV version number, please check 'lcov --version'." >&2
        exit 1
    fi
    echo "$version"
}

get_lcov_major_version() {
    local version=$(get_lcov_version)
    local major_version=$(echo "$version" | cut -d. -f1)
    echo "$major_version"
}

get_lcov_minor_version() {
    local version=$(get_lcov_version)
    local minor_version=$(echo "$version" | cut -d. -f2)
    echo "$minor_version"
}

check_lcov_version_ge() {
    local expected_major="$1"
    local expected_minor="$2"
    local current_major=$(get_lcov_major_version)
    local current_minor=$(get_lcov_minor_version)
    
    if [ "$current_major" -ge "$expected_major" ]; then
        if [ "$current_major" -gt "$expected_major" ] || [ "$current_minor" -ge "$expected_minor" ]; then
            return 0
        fi
    fi
    return 1
}

add_lcov_ops_by_major_version() {
    local expected_major_version="$1"
    local ops_to_be_added="$2"
    if [ "$(get_lcov_major_version)" -ge $expected_major_version ]; then
        echo "$ops_to_be_added"
    fi   
}

get_lcov_parallel_params() {
    local thread_count="$1"
    if [ -z "$thread_count" ]; then
        thread_count=4
    fi
    
    if check_lcov_version_ge 2 3; then
        echo "--parallel --thread-count ${thread_count}"
    fi
}
