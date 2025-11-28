/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "kernelbin_info.h"
#include "common/checker.h"

namespace {

const uint32_t MEM_ALIGN_SIZE = 256;

struct Tlv {
    uint32_t type;
    uint32_t len;
};

} // namespace

namespace ge {
namespace mobile {

void KernelBinManager::AddKernelBin(KernelBin kernelbin)
{
    kernelbin_list_.push_back(kernelbin);
}

uint32_t KernelBinManager::GetBinSectionSize()
{
    uint32_t size = 0;
    uint32_t kernel_binary_total_size = 0;
    for (auto kernelbin: kernelbin_list_) {
        uint32_t charLen = kernelbin.stub_name.size() + 1;
        size += sizeof(Tlv) + sizeof(KernelInfo) + charLen;
        kernel_binary_total_size += ((kernelbin.kernel_info.kernel_size - 1) / MEM_ALIGN_SIZE + 1) * MEM_ALIGN_SIZE;
    }
    size = size + sizeof(Tlv) + kernel_binary_total_size;
    return size;
}

uint32_t KernelBinManager::GetKernelInfoTlvSize()
{
    uint32_t size = 0;
    for (auto kernelbin: kernelbin_list_) {
        uint32_t char_len = kernelbin.stub_name.size() + 1;
        size += sizeof(Tlv) + sizeof(KernelInfo) + char_len;
    }
    return size;
}

ge::Status KernelBinManager::SerializeKernelInfo(uint8_t* start_addr)
{
    uint32_t accumulated_len = 0;
    GE_ASSERT_NOTNULL(start_addr, "[Mobile] start_addr is empty.");
    for (auto kernelbin: kernelbin_list_) {
        Tlv* tlv = reinterpret_cast<Tlv*>(start_addr + accumulated_len);
        uint32_t charLen = kernelbin.stub_name.size() + 1;
        uint32_t len = sizeof(Tlv) + sizeof(KernelInfo) + charLen;
        tlv->type = BIN_SECTION_TYPE_KERNEL_INFO;
        tlv->len = len;
        KernelInfo* kernel_info = reinterpret_cast<KernelInfo*>(start_addr + accumulated_len + sizeof(Tlv));
        kernel_info->func_mode = kernelbin.kernel_info.func_mode;
        kernel_info->magic = kernelbin.kernel_info.magic;
        kernel_info->kernel_size = ((kernelbin.kernel_info.kernel_size - 1) / MEM_ALIGN_SIZE + 1) * MEM_ALIGN_SIZE;
        kernel_info->kernel_offset = kernelbin.kernel_info.kernel_offset;
        void* stub_name = reinterpret_cast<void*>(start_addr + accumulated_len + sizeof(Tlv) + sizeof(KernelInfo));
        auto ret = memcpy_s(stub_name, kernelbin.stub_name.size(), kernelbin.stub_name.c_str(),
            kernelbin.stub_name.size());
        GE_ASSERT_TRUE(ret == EOK, "[Mobile] memcpy_s failed.");
        accumulated_len += len;
        start_addr[accumulated_len - 1] = '\0';
    }
    return ge::SUCCESS;
}

ge::Status KernelBinManager::SerializeBinary(uint8_t* start_addr)
{
    uint32_t accumulated_len = 0;
    Tlv* tlv = reinterpret_cast<Tlv*>(start_addr);
    tlv->type = BIN_SECTION_TYPE_BINARY;
    accumulated_len += sizeof(Tlv);
    for (auto kernelbin: kernelbin_list_) {
        GE_ASSERT_NOTNULL(kernelbin.stub_func, "[Mobile] kernel bin stub func is null.");
        void* binary = reinterpret_cast<void*>(start_addr + accumulated_len);
        size_t size = kernelbin.kernel_info.kernel_size;
        auto ret = memmove_s(binary, size, kernelbin.stub_func, size);
        GE_ASSERT_TRUE(ret == EOK, "[Mobile] memcpy_s failed.");
        accumulated_len += ((kernelbin.kernel_info.kernel_size - 1) / MEM_ALIGN_SIZE + 1) * MEM_ALIGN_SIZE;
    }
    tlv->len = accumulated_len;
    return ge::SUCCESS;
}

ge::Status KernelBinManager::SaveKernelBinToBuffer(ge::BaseBuffer& buffer)
{
    GE_ASSERT_NOTNULL(buffer.GetData(), "[Mobile] buffer is nullptr.");
    uint32_t size = GetBinSectionSize();
    GE_ASSERT_TRUE(buffer.GetSize() >= size,
        "[Mobile] buffer length = %zu, not enough for size = %u", buffer.GetSize(), size);
    std::uint8_t* data = buffer.GetData();
    auto ret = SerializeKernelInfo(data);
    GE_ASSERT_TRUE(ret == ge::SUCCESS, "[Mobile] SerializeKernelInfo failed.");
    ret = SerializeBinary(data + GetKernelInfoTlvSize());
    GE_ASSERT_TRUE(ret == ge::SUCCESS, "[Mobile] SerializeBinary failed.");
    return ge::SUCCESS;
}

} // namespace mobile
} // namespace ge
