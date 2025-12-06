/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "session_v2/ge_session_impl.h"

namespace ge {

  GeSession::Impl::Impl() {
  }

  GeSession::Impl::~Impl() {
  }

  void GeSession::Impl::SetSessionId(uint64_t session_id) {
    session_id_ = session_id;
  }

  uint64_t GeSession::Impl::GetSessionId() const {
    return session_id_;
  }
}  // namespace ge