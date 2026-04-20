/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
<<<<<<< HEAD
<<<<<<< HEAD
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
=======
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of 
=======
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
>>>>>>> 4915f5b4 (纠正编译错误和语法错误)
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
<<<<<<< HEAD

#include "ascendc_ir.h"
>>>>>>> 87da0ee6 (【Enhancement】为ArgmaxWithValue添加tmpbuffer分配函数)
=======
>>>>>>> 4915f5b4 (纠正编译错误和语法错误)
#include "defalut_reg_func.h"

namespace ge {
namespace ascir {
<<<<<<< HEAD
<<<<<<< HEAD
std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcArgmaxWithValueTmpSize(const ge::AscNode &node)
{
    return CalcDefaultTmpSize(node);
}
=======

constexpr int32_t ARGMAX_WITH_VALUE_TMP_SIZE = 2048;

/**
 * @brief 计算ArgmaxWithValue的临时buffer大小
 * @param node 算子节点
 * @return 临时buffer描述向量
 * 
 * @note 统一返回2048字节的临时buffer大小，满足所有场景需求
 */
std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcArgmaxWithValueTmpSize(const ge::AscNode &node) {
    std::vector<std::unique_ptr<ge::TmpBufDesc>> tmp_buf_desc;
    
    if (node.inputs.Size() == 0) {
        return tmp_buf_desc;
    }

    ge::TmpBufDesc desc = {ge::Symbol(ARGMAX_WITH_VALUE_TMP_SIZE), -1};
    tmp_buf_desc.emplace_back(std::make_unique<ge::TmpBufDesc>(desc));
    
    return tmp_buf_desc;
}

>>>>>>> 87da0ee6 (【Enhancement】为ArgmaxWithValue添加tmpbuffer分配函数)
=======
std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcArgmaxWithValueTmpSize(const ge::AscNode &node)
{
    return CalcDefaultTmpSize(node);
}
>>>>>>> 4915f5b4 (纠正编译错误和语法错误)
}  // namespace ascir
}  // namespace ge