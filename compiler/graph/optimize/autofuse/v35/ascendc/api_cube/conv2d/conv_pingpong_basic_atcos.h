/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CONV_PINGPONG_BASIC_ATCOS_H
#define CONV_PINGPONG_BASIC_ATCOS_H

#include "include/conv/block/block_scheduler.h"
#include "include/conv/block/block_conv_builder.h"
#include "include/conv/prologue/block_prologue.h"

#ifdef CV_UB_FUSION
#include "include/conv/kernel/kernel_conv_forward_mix.h"
#include "include/conv/epilogue/block_epilogue_cv.h"
#else
#include "include/conv/kernel/kernel_conv_forward.h"
#include "include/conv/epilogue/block_epilogue_empty.h"
#endif

namespace Conv2DV2Advanced {

using namespace Atcos;
using namespace Atcos::Conv;

template<class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT, class BIAS_LAYOUT, uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void ConvActKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, 
#ifdef CV_UB_FUSION
    GM_ADDR cGM, GM_ADDR workspaceGM, const Conv2DTilingData& tilingData, AutoFusionVector::Params *param
#else
    GM_ADDR cGM, GM_ADDR workspaceGM, const Conv2DTilingData& tilingData
#endif
)
{
    using L1TileShape = AscendC::Shape<_256, _32, _16, _16>;
    using L0TileShape = AscendC::Shape<_256, _32, _16>;
    using TileAttr = AscendC::Shape<_2, _2, _1, _0>;
    using TileCopyParam = void;

    using AType = A_TYPE;
    using BType = B_TYPE;
    using CType = C_TYPE;
    using BiasType = BIAS_TYPE;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using LayoutBias = BIAS_LAYOUT;

    using BlockScheduler = Block::IterateMFirst;

    using OutputOrder = order::OutputMMode;
    using BlockPrologue = Block::BlockPrologueEmpty;

    using BlockConvPolicy = Block::Img2ColConvMModePolicy;
    using BlockConvBuilder = Block::BlockConvBuilder<ConvShape, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutBias, L1TileShape, L0TileShape, TileAttr, BlockConvPolicy, TileCopyParam>;

    ConvShape shape;
    TilingData2ConvShape(tilingData, shape);
    ConvDim dimArgs;
    TilingData2ConvDim(tilingData, dimArgs);

#ifdef CV_UB_FUSION
    using FusionOp = AutoFusionVector;

    using BlockEpilogue = Block::BlockEpilogueCV<ConvShape, L0TileShape, CType, CType, FusionOp>;

    using ConvKernel = Kernel::KernelConv<ConvShape, BlockConvBuilder, BlockPrologue, BlockEpilogue, BlockScheduler, OutputOrder>;

    typename BlockConvBuilder::BlockConvArguments convArgs = {
        aGM, bGM, cGM, biasGM
    };

    typename BlockEpilogue::Arguments epilogueParams;
    epilogueParams.fusionParams = *param;

    typename ConvKernel::Parmas params = {
        shape,
        dimArgs,
        convArgs,
        {},
        epilogueParams
    };

    ConvKernel conv;
    conv(params);
#else
    using BlockEpilogue = Block::BlockEpilogueEmpty;

    using ConvKernel = Kernel::KernelConv<ConvShape, BlockConvBuilder, BlockPrologue, BlockEpilogue, BlockScheduler, OutputOrder>;

    typename BlockConvBuilder::BlockConvArguments convArgs = {
        aGM, bGM, cGM, biasGM
    };

    typename ConvKernel::Parmas parmas = {
        shape,
        dimArgs,
        convArgs,
        {},
        {}
    };

    ConvKernel conv;
    conv(parmas);
#endif
}

}
#endif
