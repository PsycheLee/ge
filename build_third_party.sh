#!/bin/bash
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

set -e
export BASEPATH=$(cd "$(dirname $0)"; pwd)
export METADEF_DIR="base/ascgen-dev/base/metadef"
export THIRD_PARTY_CMAKE_DIR="$METADEF_DIR/cmake/third_party"
if [ ! -f "$BASEPATH/$METADEF_DIR/build_third_party.sh" ]; then
  echo "ERROR: script '$METADEF_DIR/build_third_party.sh' does not exist."
  echo "Please run command 'git submodule init && git submodule update' to update submodule"
  exit 1
fi

bash $BASEPATH/$METADEF_DIR/build_third_party.sh "$@"
