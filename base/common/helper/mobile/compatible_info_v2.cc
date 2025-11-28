/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "compatible_info_v2.h"

#include <iostream>
#include "securec.h"
#include "common/checker.h"
#include "ge_context.h"

namespace {

uint32_t GetPlatform()
{
    const std::map<std::string, uint32_t> soc_version_to_platform_map = {
        {"KirinX90", 10},
    };
    std::string soc_version;
    (void)ge::GetContext().GetOption(ge::SOC_VERSION, soc_version);
    auto it = soc_version_to_platform_map.find(soc_version);
    if (it != soc_version_to_platform_map.end()) {
        return it->second;
    }
    return 0;
}

} // namespace

namespace ge {

constexpr uint32_t MAGIC_NUM = 0x5B5B5B5B;

struct CompatibleSerialV2 {
    uint32_t magic_num;
    uint32_t reserved;
    uint32_t platform;
    uint32_t ids_num;
    uint32_t ids[0];
};

CompatibleInfoV2::CompatibleInfoV2()
    : model_buffer_(static_cast<void*>(nullptr), 0)
{
}

ge::Status CompatibleInfoV2::Init(ge::BaseBuffer& buffer)
{
    model_buffer_.SetData(buffer.GetData());
    model_buffer_.SetSize(buffer.GetSize());
    return ge::SUCCESS;
}

std::size_t CompatibleInfoV2::GetSize()
{
    return sizeof(CompatibleSerialV2) + model_buffer_.GetSize();
}

ge::Status CompatibleInfoV2::GetCompatibleInfo(ge::BaseBuffer& buffer)
{
    size_t size = sizeof(CompatibleSerialV2) + model_buffer_.GetSize();
    GE_ASSERT_TRUE(buffer.GetSize() >= size,
        "[Mobile] buffer length = %zu, is not need = %zu", buffer.GetSize(), size);
    GE_ASSERT_NOTNULL(buffer.GetData(), "[Mobile] buffer is null.");

    CompatibleSerialV2* head = reinterpret_cast<CompatibleSerialV2*>(buffer.GetData());
    head->magic_num = MAGIC_NUM;
    head->reserved = 0;
    head->platform = static_cast<uint32_t>(GetPlatform());
    head->ids_num = model_buffer_.GetSize() / sizeof(uint32_t);
    if (head->ids_num == 0) {
        GELOGI("[Mobile] ids num is 0");
        return ge::SUCCESS;
    }
    void* ids = reinterpret_cast<void*>(buffer.GetData() + sizeof(CompatibleSerialV2));
    size_t leftLen = buffer.GetSize() - sizeof(CompatibleSerialV2);
    auto ret = memcpy_s(ids, leftLen, reinterpret_cast<void *>(model_buffer_.GetData()), model_buffer_.GetSize());
    GE_ASSERT_TRUE(ret == EOK, "[Mobile] memcpy_s failed");
    return ge::SUCCESS;
}

} // namespace ge
