/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "macro_utils/dt_public_scope.h"
#include "graph/node.h"
#include "faker/kernel_run_context_facker.h"
#include "register/kernel_registry.h"
#include "register/ffts_node_calculater_registry.h"
#include "common/plugin/ge_util.h"
#include <kernel/memory/mem_block.h>
#include "kernel/memory/ffts_mem_allocator.h"
#include "kernel/memory/caching_mem_allocator.h"
#include "graph_builder/bg_memory.h"
#include "engine/aicore/kernel/aicore_update_kernel.h"
#include "kernel/common_kernel_impl/sink_node_bin.h"
#include "stub/gert_runtime_stub.h"
#include "exe_graph/runtime/tensor.h"
#include "engine/aicore/kernel/rt_ffts_plus_launch_args.h"
#include "engine/ffts_plus/converter/ffts_plus_proto_transfer.h"
#include "common/dump/exception_dumper.h"
#include "subscriber/dumper/executor_dumper.h"
#include "subscriber/profiler/cann_profiler_v2.h"
#include "macro_utils/dt_public_unscope.h"
namespace gert {
namespace kernel {
}
using namespace kernel;
using namespace ge;

class FFTSAICoreKernelTestUT : public testing::Test {
 public:
  KernelRegistryImpl &registry = KernelRegistryImpl::GetInstance();
};

TEST_F(FFTSAICoreKernelTestUT, test_ffts_args_memory_success) {
  NodeMemPara node_para;
  RtFFTSKernelLaunchArgs::ComputeNodeDesc node_desc;
  node_desc.max_tiling_data = 63;
  node_desc.max_tail_tiling_data = 63;
  node_desc.addr_num = 1;
  node_desc.input_num = 2;
  node_desc.output_num = 1;
  node_desc.workspace_cap = 8;
  node_desc.thread_num_max = 16;
  size_t total_size = 0;
  ge::NodePtr tmp_node = std::make_shared<ge::Node>();
  auto rt_arg = RtFFTSKernelLaunchArgs::Create(tmp_node, node_desc, total_size);
  node_para.host_addr = rt_arg.get();
  auto run_context1 = BuildKernelRunContext(1, static_cast<size_t>(AllocFFTSArgOutputs::kNum));
  run_context1.value_holder[0].Set(&node_para, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("RedirectLaunchArgs")->run_func(run_context1),
      ge::GRAPH_SUCCESS);
  //ASSERT_EQ(run_context1.value_holder[4].GetValue<size_t>(), 3264);
}

TEST_F(FFTSAICoreKernelTestUT, test_ffts_update_args) {
  // update args
  auto work_space = ContinuousVector::Create<memory::FftsMemBlock *>(0);
  auto work_space_vector = reinterpret_cast<ContinuousVector *>(work_space.get());
  work_space_vector->SetSize(0);

  AICoreThreadParam thread_param{0};
  thread_param.input_num = 1;
  thread_param.input_output_num = 2;
  uint32_t thread_dim = 2;
  uint32_t window_size = 2;
  gert::GertTensorData data;
  AICoreSinkRet sink_ret;

  auto run_context = BuildKernelRunContext(static_cast<size_t>(ArgsInKey::kNUM) + 3, static_cast<size_t>(kernel::ArgsOutKey::kNUM));
  run_context.value_holder[static_cast<size_t>(ArgsInKey::WORKSPACE)].Set(work_space_vector, nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::THREAD_PARAM)].Set(&thread_param, nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::THREAD_DIM)].Set(reinterpret_cast<void *>(thread_dim), nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::WINDOW_SIZE)].Set(reinterpret_cast<void *>(window_size), nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::SINK_RET)].Set(&sink_ret, nullptr);

  auto device_data1 = std::vector<int8_t>{10};
  GertTensorData in_data = {(uint8_t *)device_data1.data(), 0U, kTensorPlacementEnd, -1};
  GertTensorData out_data = {(uint8_t *)device_data1.data(), 0U, kTensorPlacementEnd, -1};
  in_data.SetSize(device_data1.size());
  out_data.SetSize(device_data1.size());
  run_context.value_holder[static_cast<size_t>(ArgsInKey::IO_START)].Set(&in_data, nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::IO_START) + 1].Set(&out_data, nullptr);

  auto out_type = ContinuousVector::Create<uint32_t>(1);
  auto out_type_vec = reinterpret_cast<ContinuousVector *>(out_type.get());
  out_type_vec->SetSize(1);
  auto out_type_ptr = reinterpret_cast<uint32_t*>(out_type_vec->MutableData());
  out_type_ptr[0] = 0;
  run_context.value_holder[static_cast<size_t>(ArgsInKey::IN_MEM_TYPE)].Set(out_type_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::OUT_MEM_TYPE)].Set(out_type_vec, nullptr);
  uint32_t need_mode_addr = 1;
  run_context.value_holder[static_cast<size_t>(ArgsInKey::NEED_MODE_ADDR)].Set(reinterpret_cast<void *>(need_mode_addr), nullptr);

  NodeMemPara node_para;
  RtFFTSKernelLaunchArgs::ComputeNodeDesc node_desc;
  node_desc.max_tiling_data = 63;
  node_desc.max_tail_tiling_data = 63;
  node_desc.addr_num = 1;
  node_desc.input_num = 1;
  node_desc.output_num = 1;
  node_desc.workspace_cap = 8;
  node_desc.thread_num_max = 16;
  size_t total_size = 0;
  ge::NodePtr tmp_node = std::make_shared<ge::Node>();
  auto rt_arg = RtFFTSKernelLaunchArgs::Create(tmp_node, node_desc, total_size);
  node_para.host_addr = rt_arg.get();
  std::unique_ptr<char[]> mem_2(new (std::nothrow) char[total_size]());
  // char *mem_2 = new char[total_size];
  ASSERT_NE(mem_2, nullptr);
  node_para.dev_addr = mem_2.get();
  AICoreSubTaskFlush flush_data;
  run_context.value_holder[static_cast<size_t>(ArgsInKey::IO_START) + 2].Set(&flush_data, nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::ARGS_PARA)].Set(&node_para, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->outputs_creator(nullptr, run_context),
    ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->run_func(run_context),
    ge::GRAPH_SUCCESS);
  EXPECT_FALSE(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->trace_printer(run_context).empty());

  uint32_t over_thread_dim = 128;
  run_context.value_holder[static_cast<size_t>(ArgsInKey::THREAD_DIM)].Set(reinterpret_cast<void *>(over_thread_dim), nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->outputs_creator(nullptr, run_context),
  ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->run_func(run_context),
    ge::GRAPH_SUCCESS);
  // delete[] mem_2;
}

TEST_F(FFTSAICoreKernelTestUT, test_ffts_update_args_fftsmem) {
  auto level_1_allocator = memory::CachingMemAllocator::GetAllocator();
  ASSERT_NE(level_1_allocator, nullptr);
  auto level_2_allocator = memory::FftsMemAllocator::GetAllocator(*level_1_allocator, 2U);
  ASSERT_NE(level_2_allocator, nullptr);

  auto work_space = ContinuousVector::Create<memory::FftsMemBlock *>(3);
  auto work_space_vector = reinterpret_cast<ContinuousVector *>(work_space.get());
  work_space_vector->SetSize(3);
  auto work_space_ptr = reinterpret_cast<memory::FftsMemBlock **>(work_space_vector->MutableData());
  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    work_space_ptr[i] = level_2_allocator->Malloc(2);
  }

  AICoreThreadParam thread_param{0};
  thread_param.input_num = 1;
  thread_param.input_output_num = 2;
  uint32_t thread_dim = 2;
  uint32_t window_size = 2;
  gert::GertTensorData data;
  AICoreSinkRet sink_ret;

  auto run_context = BuildKernelRunContext(static_cast<size_t>(ArgsInKey::kNUM) + 3, static_cast<size_t>(kernel::ArgsOutKey::kNUM));
  run_context.value_holder[static_cast<size_t>(ArgsInKey::WORKSPACE)].Set(work_space_vector, nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::THREAD_PARAM)].Set(&thread_param, nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::THREAD_DIM)].Set(reinterpret_cast<void *>(thread_dim), nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::WINDOW_SIZE)].Set(reinterpret_cast<void *>(window_size), nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::SINK_RET)].Set(&sink_ret, nullptr);

  auto device_data1 = std::vector<int8_t>{10};
  GertTensorData in_data = {(uint8_t *)device_data1.data(), device_data1.size(), kTensorPlacementEnd, -1};
  auto out_data = level_2_allocator->Malloc(2);

  run_context.value_holder[static_cast<size_t>(ArgsInKey::IO_START)].Set(&in_data, nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::IO_START) + 1].Set(out_data, nullptr);

  auto in_type = ContinuousVector::Create<uint32_t>(1);
  auto in_type_vec = reinterpret_cast<ContinuousVector *>(in_type.get());
  in_type_vec->SetSize(1);
  auto in_type_ptr = reinterpret_cast<uint32_t*>(in_type_vec->MutableData());
  in_type_ptr[0] = 0;

  auto out_type = ContinuousVector::Create<uint32_t>(1);
  auto out_type_vec = reinterpret_cast<ContinuousVector *>(out_type.get());
  out_type_vec->SetSize(1);
  auto out_type_ptr = reinterpret_cast<uint32_t*>(out_type_vec->MutableData());
  out_type_ptr[0] = 1;
  run_context.value_holder[static_cast<size_t>(ArgsInKey::IN_MEM_TYPE)].Set(in_type_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::OUT_MEM_TYPE)].Set(out_type_vec, nullptr);

  NodeMemPara node_para;
  RtFFTSKernelLaunchArgs::ComputeNodeDesc node_desc;
  node_desc.max_tiling_data = 63;
  node_desc.max_tail_tiling_data = 63;
  node_desc.addr_num = 1;
  node_desc.input_num = 1;
  node_desc.output_num = 1;
  node_desc.workspace_cap = 8;
  node_desc.thread_num_max = 16;
  size_t total_size = 0;
  ge::NodePtr tmp_node = std::make_shared<ge::Node>();
  auto rt_arg = RtFFTSKernelLaunchArgs::Create(tmp_node, node_desc, total_size);
  node_para.host_addr = rt_arg.get();
  char *mem_2 = new char[total_size];
  node_para.dev_addr = (void*)mem_2;
  AICoreSubTaskFlush flush_data;
  run_context.value_holder[static_cast<size_t>(ArgsInKey::IO_START) + 2].Set(&flush_data, nullptr);
  run_context.value_holder[static_cast<size_t>(ArgsInKey::ARGS_PARA)].Set(&node_para, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->outputs_creator(nullptr, run_context),
  ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->run_func(run_context),
      ge::GRAPH_SUCCESS);
  EXPECT_FALSE(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->trace_printer(run_context).empty());

  uint32_t over_thread_dim = 128;
  run_context.value_holder[static_cast<size_t>(ArgsInKey::THREAD_DIM)].Set(reinterpret_cast<void *>(over_thread_dim), nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->outputs_creator(nullptr, run_context),
  ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->run_func(run_context),
    ge::GRAPH_SUCCESS);

  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    level_2_allocator->Free(work_space_ptr[i]);
  }
  level_2_allocator->Free(out_data);
  level_2_allocator->Recycle();
  level_1_allocator->Finalize();
  delete[] mem_2;
}

TEST_F(FFTSAICoreKernelTestUT, test_calculate_workspace) {
  auto work_space = ContinuousVector::Create<size_t>(3);
  auto work_space_vector = reinterpret_cast<ContinuousVector *>(work_space.get());
  work_space_vector->SetSize(3);
  auto work_space_ptr = reinterpret_cast<size_t *>(work_space_vector->MutableData());
  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    work_space_ptr[i] = i + 10;
  }
  auto work_space1 = ContinuousVector::Create<size_t>(3);
  auto work_space_vector1 = reinterpret_cast<ContinuousVector *>(work_space1.get());
  work_space_vector1->SetSize(3);
  for (size_t i = 0; i < work_space_vector1->GetSize(); i++) {
    work_space_ptr[i] = i + 5;
  }
  uint32_t thread_dim = 2;
  auto run_context = BuildKernelRunContext(3, 1);
  run_context.value_holder[0].Set(reinterpret_cast<void *>(thread_dim), nullptr);
  run_context.value_holder[1].Set(work_space_vector, nullptr);
  run_context.value_holder[2].Set(work_space_vector1, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSCalculateWorkSpace")->outputs_creator(nullptr, run_context),
  ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSCalculateWorkSpace")->run_func(run_context),
      ge::GRAPH_SUCCESS);
}

TEST_F(FFTSAICoreKernelTestUT, test_calculate_workspace_offset) {
  auto work_space = ContinuousVector::Create<size_t>(3);
  auto work_space_vector = reinterpret_cast<ContinuousVector *>(work_space.get());
  work_space_vector->SetSize(3);
  auto work_space_ptr = reinterpret_cast<size_t *>(work_space_vector->MutableData());
  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    work_space_ptr[i] = i + 10;
  }
  auto work_space1 = ContinuousVector::Create<size_t>(3);
  auto work_space_vector1 = reinterpret_cast<ContinuousVector *>(work_space1.get());
  work_space_vector1->SetSize(3);
  for (size_t i = 0; i < work_space_vector1->GetSize(); i++) {
    work_space_ptr[i] = i + 5;
  }
  auto run_context = BuildKernelRunContext(2, 1);
  run_context.value_holder[0].Set(work_space_vector, nullptr);
  run_context.value_holder[1].Set(work_space_vector1, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSCalculateFftsMemory")->outputs_creator(nullptr, run_context),
            ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSCalculateFftsMemory")->run_func(run_context),
            ge::GRAPH_SUCCESS);
}

TEST_F(FFTSAICoreKernelTestUT, test_calculate_output_offset) {
  Shape shape({3, 12, 16});
  auto output_offset = ContinuousVector::Create<Shape>(1);
  auto output_offset_vector = reinterpret_cast<ContinuousVector *>(output_offset.get());
  output_offset_vector->SetSize(1);
  auto output_offset_ptr = reinterpret_cast<Shape *>(output_offset_vector->MutableData());
  for (size_t i = 0; i < output_offset_vector->GetSize(); i++) {
    output_offset_ptr[i] = shape;
  }

  auto output_offset1 = ContinuousVector::Create<Shape>(1);
  auto output_offset_vector1 = reinterpret_cast<ContinuousVector *>(output_offset1.get());
  output_offset_vector1->SetSize(1);
  auto output_offset_ptr1 = reinterpret_cast<Shape *>(output_offset_vector1->MutableData());

  for (size_t i = 0; i < output_offset_vector1->GetSize(); i++) {
    output_offset_ptr1[i] = shape;
  }

  size_t output_index = 0;
  auto run_context = BuildKernelRunContext(3, 1);

  run_context.value_holder[0].Set(output_offset_vector, nullptr);
  run_context.value_holder[1].Set(output_offset_vector1, nullptr);
  run_context.value_holder[2].Set((void*)output_index, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSCalculateOutputFftsMemory")->outputs_creator(nullptr, run_context),
            ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSCalculateOutputFftsMemory")->run_func(run_context),
            ge::GRAPH_SUCCESS);
}

TEST_F(FFTSAICoreKernelTestUT, ffts_calculate_ffts_memory_reuse) {
  auto run_context = BuildKernelRunContext(11, 1);

  auto level_1_allocator = memory::CachingMemAllocator::GetAllocator();
  ASSERT_NE(level_1_allocator, nullptr);
  auto level_2_allocator = memory::FftsMemAllocator::GetAllocator(*level_1_allocator, 2U);
  ASSERT_NE(level_2_allocator, nullptr);

  auto work_space = ContinuousVector::Create<memory::FftsMemBlock *>(3);
  auto work_space_vector = reinterpret_cast<ContinuousVector *>(work_space.get());
  work_space_vector->SetSize(3);
  auto work_space_ptr = reinterpret_cast<memory::FftsMemBlock **>(work_space_vector->MutableData());
  BlockAddr save_addr[3];
  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    work_space_ptr[i] = level_2_allocator->Malloc(2);
    save_addr[i] = work_space_ptr[i]->GetBlockAddr();
  }

  run_context.value_holder[0].Set(work_space_vector, nullptr);
  size_t output_size = 2;
  run_context.value_holder[1].Set((void *)output_size, nullptr);

  auto output_addr_ptr_1 = level_2_allocator->Malloc(2);
  auto save_output_addr_ptr_1 = output_addr_ptr_1->GetBlockAddr();
  run_context.value_holder[2].Set(output_addr_ptr_1, nullptr);

  auto output_addr_ptr_2 = level_2_allocator->Malloc(2);
  auto save_output_addr_ptr_2 = output_addr_ptr_2->GetBlockAddr();
  run_context.value_holder[3].Set(output_addr_ptr_2, nullptr);

  auto ctx_ids = ContinuousVector::Create<int64_t>(4);
  auto ctx_ids_vector = reinterpret_cast<ContinuousVector *>(ctx_ids.get());
  ctx_ids_vector->SetSize(4);
  auto ctx_ids_ptr = reinterpret_cast<int64_t*>(ctx_ids_vector->MutableData());
  for (size_t i = 0; i < ctx_ids_vector->GetSize(); i++) {
    ctx_ids_ptr[i] = i;
  }
  size_t old_output_size = 6;
  run_context.value_holder[4].Set((void *)old_output_size, nullptr);

  auto old_output_addr_ptr_1 = level_2_allocator->Malloc(2);
  auto save_old_output_addr_ptr_1 = old_output_addr_ptr_1->GetBlockAddr();
  old_output_addr_ptr_1->SetAddr(save_addr[1]);
  run_context.value_holder[5].Set(old_output_addr_ptr_1, nullptr);
  run_context.value_holder[6].Set(ctx_ids_vector, nullptr);

  auto old_output_addr_ptr_2 = level_2_allocator->Malloc(2);
  auto save_old_output_addr_ptr_2 = old_output_addr_ptr_2->GetBlockAddr();
  old_output_addr_ptr_2->SetAddr(save_output_addr_ptr_2);
  run_context.value_holder[7].Set(old_output_addr_ptr_2, nullptr);
  run_context.value_holder[8].Set(ctx_ids_vector, nullptr);

  auto old_output_addr_ptr_3 = level_2_allocator->Malloc(2);
  auto save_old_output_addr_ptr_3 = old_output_addr_ptr_3->GetBlockAddr();
  run_context.value_holder[9].Set(old_output_addr_ptr_3, nullptr);
  run_context.value_holder[10].Set(ctx_ids_vector, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSCalculateFftsMemoryReuse")->outputs_creator(nullptr, run_context),
            ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSCalculateFftsMemoryReuse")->run_func(run_context),
            ge::GRAPH_SUCCESS);
  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    work_space_ptr[i]->SetAddr(save_addr[i]);
    level_2_allocator->Free(work_space_ptr[i]);
  }
  output_addr_ptr_1->SetAddr(save_output_addr_ptr_1);
  level_2_allocator->Free(output_addr_ptr_1);
  output_addr_ptr_2->SetAddr(save_output_addr_ptr_2);
  level_2_allocator->Free(output_addr_ptr_2);
  old_output_addr_ptr_1->SetAddr(save_old_output_addr_ptr_1);
  level_2_allocator->Free(old_output_addr_ptr_1);
  old_output_addr_ptr_2->SetAddr(save_old_output_addr_ptr_2);
  level_2_allocator->Free(old_output_addr_ptr_2);
  old_output_addr_ptr_3->SetAddr(save_old_output_addr_ptr_3);
  level_2_allocator->Free(old_output_addr_ptr_3);

  level_2_allocator->Recycle();
  level_1_allocator->Finalize();
}

TEST_F(FFTSAICoreKernelTestUT, ffts_calculate_ffts_memory_reuse_work_space) {
  auto run_context = BuildKernelRunContext(11, 1);

  auto level_1_allocator = memory::CachingMemAllocator::GetAllocator();
  ASSERT_NE(level_1_allocator, nullptr);
  auto level_2_allocator = memory::FftsMemAllocator::GetAllocator(*level_1_allocator, 2U);
  ASSERT_NE(level_2_allocator, nullptr);

  auto work_space = ContinuousVector::Create<memory::FftsMemBlock *>(3);
  auto work_space_vector = reinterpret_cast<ContinuousVector *>(work_space.get());
  work_space_vector->SetSize(3);
  auto work_space_ptr = reinterpret_cast<memory::FftsMemBlock **>(work_space_vector->MutableData());
  BlockAddr save_addr[3];
  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    work_space_ptr[i] = level_2_allocator->Malloc(2);
    save_addr[i] = work_space_ptr[i]->GetBlockAddr();
  }

  run_context.value_holder[0].Set(work_space_vector, nullptr);
  size_t output_size = 2;
  run_context.value_holder[1].Set((void *)output_size, nullptr);

  auto output_addr_ptr_1 = level_2_allocator->Malloc(2);
  auto save_output_addr_ptr_1 = output_addr_ptr_1->GetBlockAddr();
  run_context.value_holder[2].Set(output_addr_ptr_1, nullptr);

  auto output_addr_ptr_2 = level_2_allocator->Malloc(2);
  auto save_output_addr_ptr_2 = output_addr_ptr_2->GetBlockAddr();
  run_context.value_holder[3].Set(output_addr_ptr_2, nullptr);

  auto ctx_ids = ContinuousVector::Create<int64_t>(4);
  auto ctx_ids_vector = reinterpret_cast<ContinuousVector *>(ctx_ids.get());
  ctx_ids_vector->SetSize(4);
  auto ctx_ids_ptr = reinterpret_cast<int64_t*>(ctx_ids_vector->MutableData());
  for (size_t i = 0; i < ctx_ids_vector->GetSize(); i++) {
    ctx_ids_ptr[i] = i;
  }
  size_t old_output_size = 6;
  run_context.value_holder[4].Set((void *)old_output_size, nullptr);

  auto old_output_addr_ptr_1 = level_2_allocator->Malloc(2);
  auto save_old_output_addr_ptr_1 = old_output_addr_ptr_1->GetBlockAddr();
  old_output_addr_ptr_1->SetAddr(save_addr[1]);
  run_context.value_holder[5].Set(old_output_addr_ptr_1, nullptr);
  run_context.value_holder[6].Set(ctx_ids_vector, nullptr);

  auto old_output_addr_ptr_2 = level_2_allocator->Malloc(2);
  auto save_old_output_addr_ptr_2 = old_output_addr_ptr_2->GetBlockAddr();
  old_output_addr_ptr_2->SetAddr(save_output_addr_ptr_2);
  run_context.value_holder[7].Set(old_output_addr_ptr_2, nullptr);
  run_context.value_holder[8].Set(ctx_ids_vector, nullptr);

  auto old_output_addr_ptr_3 = work_space_ptr[0U];
  run_context.value_holder[9].Set(old_output_addr_ptr_3, nullptr);
  run_context.value_holder[10].Set(ctx_ids_vector, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSCalculateFftsMemoryReuse")->outputs_creator(nullptr, run_context),
            ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSCalculateFftsMemoryReuse")->run_func(run_context),
            ge::GRAPH_SUCCESS);
  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    work_space_ptr[i]->SetAddr(save_addr[i]);
    level_2_allocator->Free(work_space_ptr[i]);
  }
  output_addr_ptr_1->SetAddr(save_output_addr_ptr_1);
  level_2_allocator->Free(output_addr_ptr_1);
  output_addr_ptr_2->SetAddr(save_output_addr_ptr_2);
  level_2_allocator->Free(output_addr_ptr_2);
  old_output_addr_ptr_1->SetAddr(save_old_output_addr_ptr_1);
  level_2_allocator->Free(old_output_addr_ptr_1);
  old_output_addr_ptr_2->SetAddr(save_old_output_addr_ptr_2);
  level_2_allocator->Free(old_output_addr_ptr_2);

  level_2_allocator->Recycle();
  level_1_allocator->Finalize();
}

TEST_F(FFTSAICoreKernelTestUT, test_check_tiling_shape_equal) {
  auto in_shape = ContinuousVector::Create<Shape>(3);
  auto in_shape_vector = reinterpret_cast<ContinuousVector *>(in_shape.get());
  in_shape_vector->SetSize(3);
  Shape shape({1, 2, 3});
  auto in_shape_ptr = reinterpret_cast<Shape *>(in_shape_vector->MutableData());
  for (size_t i = 0; i < in_shape_vector->GetSize(); i++) {
    in_shape_ptr[i] = shape;
  }
  auto run_context = BuildKernelRunContext(8, 1);
  for (size_t i = 0; i < 8; ++i) {
    run_context.value_holder[i].Set(in_shape_vector, nullptr);
  }
  ASSERT_EQ(registry.FindKernelFuncs("FFTSCheckTilingShapeEqual")->run_func(run_context),
      ge::GRAPH_SUCCESS);
  ASSERT_EQ(run_context.value_holder[8].GetValue<uint32_t>(), 0);
}

TEST_F(FFTSAICoreKernelTestUT, test_check_tiling_shape_equal_fail) {
  auto in_shape = ContinuousVector::Create<Shape>(3);
  auto in_shape_vector = reinterpret_cast<ContinuousVector *>(in_shape.get());
  in_shape_vector->SetSize(3);
  Shape shape({1, 2, 3});
  auto in_shape_ptr = reinterpret_cast<Shape *>(in_shape_vector->MutableData());
  for (size_t i = 0; i < in_shape_vector->GetSize(); i++) {
  in_shape_ptr[i] = shape;
  }
  auto run_context = BuildKernelRunContext(7, 1);
  for (size_t i = 0; i < 7; ++i) {
  run_context.value_holder[i].Set(in_shape_vector, nullptr);
  }
  ASSERT_NE(registry.FindKernelFuncs("FFTSCheckTilingShapeEqual")->run_func(run_context),
      ge::GRAPH_SUCCESS);
}

TEST_F(FFTSAICoreKernelTestUT, test_check_tiling_shape_no_equal) {
  auto in_shape = ContinuousVector::Create<Shape>(3);
  auto in_shape1 = ContinuousVector::Create<Shape>(3);
  auto in_shape_vector = reinterpret_cast<ContinuousVector *>(in_shape.get());
  auto in_shape_vector1 = reinterpret_cast<ContinuousVector *>(in_shape1.get());
  in_shape_vector->SetSize(3);
  in_shape_vector1->SetSize(3);
  Shape shape({1, 2, 3});
  auto in_shape_ptr = reinterpret_cast<Shape *>(in_shape_vector->MutableData());
  for (size_t i = 0; i < in_shape_vector->GetSize(); i++) {
    in_shape_ptr[i] = shape;
  }
  Shape shape1({2, 2, 3});
  auto in_shape_ptr1 = reinterpret_cast<Shape *>(in_shape_vector1->MutableData());
  for (size_t i = 0; i < in_shape_vector1->GetSize(); i++) {
    in_shape_ptr1[i] = shape1;
  }

  auto run_context = BuildKernelRunContext(8, 1);
  for (size_t i = 0; i < 7; ++i) {
    run_context.value_holder[i].Set(in_shape_vector, nullptr);
  }
  run_context.value_holder[7].Set(in_shape_vector1, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSCheckTilingShapeEqual")->run_func(run_context),
      ge::GRAPH_SUCCESS);
  ASSERT_EQ(run_context.value_holder[8].GetValue<uint32_t>(), 1);
}

TEST_F(FFTSAICoreKernelTestUT, test_update_ffts_tiling_shape) {
  auto out_dep = ContinuousVector::Create<size_t>(3);
  auto out_dep_vector = reinterpret_cast<ContinuousVector *>(out_dep.get());
  out_dep_vector->SetSize(3);
  auto out_dep_ptr = reinterpret_cast<size_t *>(out_dep_vector->MutableData());
  out_dep_ptr[0] = 0;
  out_dep_ptr[1] = 0;
  out_dep_ptr[2] = 0;

  auto in_shape = ContinuousVector::Create<Shape>(3);
  auto in_shape_vector = reinterpret_cast<ContinuousVector *>(in_shape.get());
  in_shape_vector->SetSize(3);
  Shape shape({1, 2, 3});
  auto in_shape_ptr = reinterpret_cast<Shape *>(in_shape_vector->MutableData());
  for (size_t i = 0; i < in_shape_vector->GetSize(); i++) {
    in_shape_ptr[i] = shape;
  }
  auto ori_in_shape = ContinuousVector::Create<Shape>(3);
  auto ori_in_shape_vec = reinterpret_cast<ContinuousVector *>(ori_in_shape.get());
  ori_in_shape_vec->SetSize(3);
  auto ori_in_shape_ptr = reinterpret_cast<Shape *>(ori_in_shape_vec->MutableData());
  for (size_t i = 0; i < ori_in_shape_vec->GetSize(); i++) {
    ori_in_shape_ptr[i] = shape;
  }
  auto run_context = BuildKernelRunContext(3, 3);
  run_context.value_holder[0].Set(out_dep_vector, nullptr);
  run_context.value_holder[1].Set(in_shape_vector, nullptr);
  run_context.value_holder[2].Set(ori_in_shape_vec, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("UpdateFFTSTilingShape")->outputs_creator(nullptr, run_context),
      ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("UpdateFFTSTilingShape")->run_func(run_context),
      ge::GRAPH_SUCCESS);
 (void)registry.FindKernelFuncs("UpdateFFTSTilingShape")->trace_printer(run_context);

  out_dep_vector->SetSize(2);
  auto run_context1 = BuildKernelRunContext(3, 2);
  run_context1.value_holder[0].Set(out_dep_vector, nullptr);
  run_context1.value_holder[1].Set(in_shape_vector, nullptr);
  run_context1.value_holder[2].Set(ori_in_shape_vec, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("UpdateFFTSTilingShape")->outputs_creator(nullptr, run_context1),
      ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("UpdateFFTSTilingShape")->run_func(run_context1),
      ge::GRAPH_SUCCESS);
}
TEST_F(FFTSAICoreKernelTestUT, test_update_ffts_tiling_shape_with_data_depend) {
  auto in_shape = ContinuousVector::Create<Shape>(3);
  auto in_shape_vector = reinterpret_cast<ContinuousVector *>(in_shape.get());
  in_shape_vector->SetSize(3);
  Shape shape({1, 2, 3});
  auto in_tensor_ptr = reinterpret_cast<Shape *>(in_shape_vector->MutableData());
  for (size_t i = 0; i < in_shape_vector->GetSize(); i++) {
  in_tensor_ptr[i] = shape;
  }
  auto in_dep = ContinuousVector::Create<size_t>(3);
  auto in_dep_vector = reinterpret_cast<ContinuousVector *>(in_dep.get());
  in_dep_vector->SetSize(3);
  auto in_dep_ptr = reinterpret_cast<size_t *>(in_dep_vector->MutableData());
  in_dep_ptr[0] = 0;
  in_dep_ptr[1] = 1;
  in_dep_ptr[2] = 0;

  auto ori_in_shape = ContinuousVector::Create<Shape>(3);
  auto ori_in_shape_vec = reinterpret_cast<ContinuousVector *>(ori_in_shape.get());
  ori_in_shape_vec->SetSize(3);
  auto ori_in_shape_ptr = reinterpret_cast<Shape *>(ori_in_shape_vec->MutableData());
  for (size_t i = 0; i < ori_in_shape_vec->GetSize(); i++) {
  ori_in_shape_ptr[i] = shape;
  }
  Tensor in_tensor;
  in_tensor.SetDataType(static_cast<ge::DataType>(4));
  auto run_context = BuildKernelRunContext(6, 3);
  auto context = run_context.GetContext<KernelContext>();
  run_context.value_holder[0].Set(in_dep_vector, nullptr);
  run_context.value_holder[1].Set(in_shape_vector, nullptr);
  run_context.value_holder[2].Set(ori_in_shape_vec, nullptr);
  run_context.value_holder[3].Set(&in_tensor, nullptr);
  run_context.value_holder[4].Set(&in_tensor, nullptr);
  run_context.value_holder[5].Set(&in_tensor, nullptr);
  run_context.value_holder[7].Set(&in_tensor, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("UpdateFFTSTilingShape")->outputs_creator(nullptr, run_context),
  ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("UpdateFFTSTilingShape")->run_func(run_context),
          ge::GRAPH_SUCCESS);
  auto tensor_ptr = context->GetOutputPointer<Tensor>(1);
  ASSERT_EQ(tensor_ptr->GetDataType(), 4);
}
TEST_F(FFTSAICoreKernelTestUT, test_update_common_context) {
  auto run_context = BuildKernelRunContext(4, 0);
  run_context.value_holder[0].Set(nullptr, nullptr);
  ASSERT_NE(registry.FindKernelFuncs("FftsUpdateCommonCtx")->run_func(run_context), ge::GRAPH_SUCCESS);

  auto ctx_ids = ContinuousVector::Create<int32_t>(3);
  auto ctx_ids_vec = reinterpret_cast<ContinuousVector *>(ctx_ids.get());
  ctx_ids_vec->SetSize(3);
  auto ctx_ids_ptr = reinterpret_cast<int32_t *>(ctx_ids_vec->MutableData());
  for (size_t i = 0; i < ctx_ids_vec->GetSize(); i++) {
  ctx_ids_ptr[i] = i;
  }
  uint32_t thread_dim = 2;
  uint32_t window_size = 2;
  size_t descBufLen = sizeof(rtFftsPlusComCtx_t) * static_cast<size_t>(3);
  size_t total_size = sizeof(TransTaskInfo) + descBufLen + sizeof(rtFftsPlusSqe_t) + sizeof(rtFftsPlusComCtx_t);
  auto holder = ge::MakeUnique<uint8_t[]>(total_size);
  TransTaskInfo *pre_data_ptr = reinterpret_cast<TransTaskInfo*>(holder.get());
  auto *const ffts_plus_sqe = ge::PtrToPtr<uint8_t, rtFftsPlusSqe_t>(pre_data_ptr->args);
  pre_data_ptr->rt_task_info.fftsPlusSqe = ffts_plus_sqe;
  auto sqe_head = const_cast<rtFftsPlusSqe_t*>(pre_data_ptr->rt_task_info.fftsPlusSqe);
  sqe_head->totalContextNum = 3;
  size_t buf_offset = sizeof(rtFftsPlusSqe_t);
  pre_data_ptr->offsets[static_cast<size_t>(InfoStType::kDescBuf)] = buf_offset;
  pre_data_ptr->rt_task_info.descBufLen = descBufLen;
  auto *buff_ptr = &pre_data_ptr->args[buf_offset];
  auto in_label = reinterpret_cast<rtFftsPlusLabelCtx_t*>(buff_ptr);
  in_label->contextType = RT_CTX_TYPE_LABEL;
  buff_ptr += sizeof(rtFftsPlusComCtx_t);
  auto at_start = reinterpret_cast<rtFftsPlusAtStartCtx_t*>(buff_ptr);
  at_start->contextType = RT_CTX_TYPE_AT_START;
  buff_ptr += sizeof(rtFftsPlusComCtx_t);
  auto out_label = reinterpret_cast<rtFftsPlusLabelCtx_t*>(buff_ptr);
  out_label->contextType = RT_CTX_TYPE_LABEL;

  auto head_holder = ge::MakeUnique<uint8_t[]>(total_size);
  TransTaskInfo *task_info_ptr = reinterpret_cast<TransTaskInfo*>(head_holder.get());
  NodeMemPara node_para;
  node_para.host_addr = task_info_ptr;
  node_para.size = total_size;
  auto run_context0 = BuildKernelRunContext(2, 1);
  run_context0.value_holder[0].Set(pre_data_ptr, nullptr);
  run_context0.value_holder[1].Set(&node_para, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FftsTaskInfoPreProc")->run_func(run_context0), ge::GRAPH_SUCCESS);

  auto run_context1 = BuildKernelRunContext(4, 0);
  run_context1.value_holder[0].Set(ctx_ids_vec, nullptr);
  run_context1.value_holder[1].Set(reinterpret_cast<void *>(thread_dim), nullptr);
  run_context1.value_holder[2].Set(reinterpret_cast<void *>(window_size), nullptr);
  run_context1.value_holder[3].Set(&task_info_ptr->rt_task_info, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FftsUpdateCommonCtx")->run_func(run_context1), ge::GRAPH_SUCCESS);
}

TEST_F(FFTSAICoreKernelTestUT, test_aicore_thread_offset_context) {
  auto run_context = BuildKernelRunContext(8, 1);
  run_context.value_holder[0].Set(nullptr, nullptr);
  ASSERT_NE(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->run_func(run_context), ge::GRAPH_SUCCESS);

  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->outputs_creator(nullptr, run_context),
  ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->run_func(run_context), ge::GRAPH_SUCCESS);

  run_context.value_holder[0].Set(nullptr, nullptr);
  uint32_t thread_dim = 2;

  Shape shape({4, 2, 3});

  auto ctx_ids = ContinuousVector::Create<size_t>(130);
  auto ctx_ids_vec = reinterpret_cast<ContinuousVector *>(ctx_ids.get());
  ctx_ids_vec->SetSize(3);
  auto ctx_ids_ptr = reinterpret_cast<size_t *>(ctx_ids_vec->MutableData());
  for (size_t i = 0; i < ctx_ids_vec->GetSize(); i++) {
    ctx_ids_ptr[i] = i + 10;
  }

  auto in_index = ContinuousVector::Create<uint32_t>(3);
  auto in_index_vec = reinterpret_cast<ContinuousVector *>(in_index.get());
  in_index_vec->SetSize(2);
  auto in_index_ptr = reinterpret_cast<uint32_t *>(in_index_vec->MutableData());
  for (size_t i = 0; i < in_index_vec->GetSize(); i++) {
    in_index_ptr[i] = i;
  }

  auto in_slice = ContinuousVector::Create<Shape>(65);
  auto in_slice_vec = reinterpret_cast<ContinuousVector *>(in_slice.get());
  in_slice_vec->SetSize(2);
  auto in_slice_ptr = reinterpret_cast<Shape *>(in_slice_vec->MutableData());
  for (size_t i = 0; i < in_slice_vec->GetSize(); i++) {
    in_slice_ptr[i] = shape;
  }

  auto out_index = ContinuousVector::Create<uint32_t>(3);
  auto out_index_vec = reinterpret_cast<ContinuousVector *>(out_index.get());
  out_index_vec->SetSize(2);
  auto out_index_ptr = reinterpret_cast<uint32_t *>(out_index_vec->MutableData());
  for (size_t i = 0; i < out_index_vec->GetSize(); i++) {
    out_index_ptr[i] = i;
  }

  auto out_slice = ContinuousVector::Create<Shape>(65);
  auto out_slice_vec = reinterpret_cast<ContinuousVector *>(out_slice.get());
  out_slice_vec->SetSize(2);
  auto out_slice_ptr = reinterpret_cast<Shape *>(out_slice_vec->MutableData());
  for (size_t i = 0; i < out_slice_vec->GetSize(); i++) {
    out_slice_ptr[i] = shape;
  }

  uint32_t blk = 4;
  uint32_t tail_blk = 8;

  auto run_context1 = KernelRunContextFaker().KernelIONum(8, 1).NodeIoNum(2,2).IrInputNum(2)
      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .Build();
  run_context1.value_holder[0].Set(reinterpret_cast<void *>(thread_dim), nullptr);
  run_context1.value_holder[1].Set(ctx_ids_vec, nullptr);
  run_context1.value_holder[2].Set(in_index_vec, nullptr);
  run_context1.value_holder[3].Set(in_slice_vec, nullptr);
  run_context1.value_holder[4].Set(out_index_vec, nullptr);
  run_context1.value_holder[5].Set(out_slice_vec, nullptr);
  run_context1.value_holder[6].Set(reinterpret_cast<void *>(blk), nullptr);
  run_context1.value_holder[7].Set(reinterpret_cast<void *>(tail_blk), nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->outputs_creator(nullptr, run_context1),
  ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->run_func(run_context1), ge::GRAPH_SUCCESS);

  // data type error
  auto context = run_context1.GetContext<KernelContext>();
  auto extend_context = reinterpret_cast<ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  auto tensor = const_cast<CompileTimeTensorDesc*>(compute_node_info->GetInputTdInfo(1));
  tensor->SetDataType(static_cast<ge::DataType>(5));
  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->outputs_creator(nullptr, run_context1),
  ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->run_func(run_context1), ge::GRAPH_SUCCESS);
  tensor->SetDataType(static_cast<ge::DataType>(1));

  auto out_tensor = const_cast<CompileTimeTensorDesc*>(compute_node_info->GetOutputTdInfo(0));
  out_tensor->SetDataType(static_cast<ge::DataType>(5));
  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->outputs_creator(nullptr, run_context1),
  ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->run_func(run_context1), ge::GRAPH_SUCCESS);
  out_tensor->SetDataType(static_cast<ge::DataType>(1));

  // index over flow
  in_index_ptr[1] = 10;
  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->outputs_creator(nullptr, run_context1),
  ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->run_func(run_context1), ge::GRAPH_SUCCESS);
  in_index_ptr[1] = 1;

  out_index_ptr[1] = 10;
  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->outputs_creator(nullptr, run_context1),
  ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->run_func(run_context1), ge::GRAPH_SUCCESS);
  out_index_ptr[1] = 1;

  // thread dim 1
  uint32_t thread_dim1 = 1;
  run_context1.value_holder[0].Set(reinterpret_cast<void *>(thread_dim1), nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->outputs_creator(nullptr, run_context1),
  ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->run_func(run_context1), ge::GRAPH_SUCCESS);
  run_context1.value_holder[0].Set(reinterpret_cast<void *>(thread_dim), nullptr);

  // workspace over size
  ctx_ids_vec->SetSize(129);
  run_context1.value_holder[1].Set(ctx_ids_vec, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->outputs_creator(nullptr, run_context1),
  ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->run_func(run_context1), ge::GRAPH_SUCCESS);

  for (size_t i = 2; i < 6; ++i) {
    run_context1.value_holder[i].Set(nullptr, nullptr);
    ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->outputs_creator(nullptr, run_context1),
    ge::GRAPH_SUCCESS);
    ASSERT_NE(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->run_func(run_context1), ge::GRAPH_SUCCESS);
  }

  in_slice_vec->SetSize(10);
  run_context1.value_holder[3].Set(in_slice_vec, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->outputs_creator(nullptr, run_context1),
  ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->run_func(run_context1), ge::GRAPH_SUCCESS);

  out_slice_vec->SetSize(10);
  run_context1.value_holder[3].Set(out_slice_vec, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->outputs_creator(nullptr, run_context1),
  ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->run_func(run_context1), ge::GRAPH_SUCCESS);

  // profiling
  ProfNodeAdditionInfo info;
  CannProfilingInfoWrapper prof_info(&info);
  ASSERT_EQ(registry.FindKernelFuncs("AICoreGetAutoThreadParam")->profiling_info_filler(run_context1, prof_info),
            ge::GRAPH_SUCCESS);
  ASSERT_EQ(prof_info.add_infos_[0]->node_basic_info.data.nodeBasicInfo.blockDim, 4);
}

TEST_F(FFTSAICoreKernelTestUT, test_aicore_update_context) {
  AICoreSubTaskFlush flush_data;
  flush_data.input_addr_vv[0][0] = 0x1000;
  flush_data.input_addr_vv[0][1] = 0x1001;
  flush_data.output_addr_vv[0][0] = 0x2000;
  flush_data.output_addr_vv[0][1] = 0x2001;
  flush_data.thread_dim = 2;
  flush_data.window_size = 2;

  // context id: 0~3
  auto ctx_ids = ContinuousVector::Create<int32_t>(4);
  auto ctx_ids_vec = reinterpret_cast<ContinuousVector *>(ctx_ids.get());
  ctx_ids_vec->SetSize(4);
  auto ctx_ids_ptr = reinterpret_cast<int32_t *>(ctx_ids_vec->MutableData());
  for (size_t i = 0; i < ctx_ids_vec->GetSize(); i++) {
    ctx_ids_ptr[i] = i;
  }

  Shape shape({800, 800, 1000});
  auto in_slice = ContinuousVector::Create<Shape>(12);
  auto in_slice_vec = reinterpret_cast<ContinuousVector *>(in_slice.get());
  in_slice_vec->SetSize(4);
  auto in_slice_ptr = reinterpret_cast<Shape *>(in_slice_vec->MutableData());
  for (size_t i = 0; i < in_slice_vec->GetSize(); i++) {
    in_slice_ptr[i] = shape;
  }

  auto out_slice = ContinuousVector::Create<Shape>(12);
  auto out_slice_vec = reinterpret_cast<ContinuousVector *>(out_slice.get());
  out_slice_vec->SetSize(4);
  auto out_slice_ptr = reinterpret_cast<Shape *>(out_slice_vec->MutableData());
  for (size_t i = 0; i < out_slice_vec->GetSize(); i++) {
    out_slice_ptr[i] = shape;
  }

  auto prefetch_idx = ContinuousVector::Create<uint32_t>(2);
  auto prefetch_idx_vec = reinterpret_cast<ContinuousVector *>(prefetch_idx.get());
  prefetch_idx_vec->SetSize(1);
  auto prefetch_idx_ptr = reinterpret_cast<uint32_t *>(prefetch_idx_vec->MutableData());
  for (size_t i = 0; i < prefetch_idx_vec->GetSize(); i++) {
    prefetch_idx_ptr[i] = 0;
  }

  // prefetch context id: 4~7
  auto prefetch_ctx = ContinuousVector::Create<uint32_t>(4);
  auto prefetch_ctx_vec = reinterpret_cast<ContinuousVector *>(prefetch_ctx.get());
  prefetch_ctx_vec->SetSize(4);
  auto prefetch_ctx_ptr = reinterpret_cast<uint32_t *>(prefetch_ctx_vec->MutableData());
  for (size_t i = 0; i < prefetch_ctx_vec->GetSize(); i++) {
    prefetch_ctx_ptr[i] = i + 4;
  }
  // writeback context id: 8~11
  auto writ_ctx = ContinuousVector::Create<uint32_t>(4);
  auto writ_ctx_vec = reinterpret_cast<ContinuousVector *>(writ_ctx.get());
  writ_ctx_vec->SetSize(4);
  auto writ_ctx_ptr = reinterpret_cast<uint32_t *>(writ_ctx_vec->MutableData());
  for (size_t i = 0; i < writ_ctx_vec->GetSize(); i++) {
    writ_ctx_ptr[i] = i + 8;
  }

  // invalid context id: 12~15
  auto invalid_ctx = ContinuousVector::Create<uint32_t>(4);
  auto invalid_ctx_vec = reinterpret_cast<ContinuousVector *>(invalid_ctx.get());
  invalid_ctx_vec->SetSize(4);
  auto invalid_ctx_ptr = reinterpret_cast<uint32_t *>(invalid_ctx_vec->MutableData());
  for (size_t i = 0; i < invalid_ctx_vec->GetSize(); i++) {
    invalid_ctx_ptr[i] = i + 12;
  }

  uint32_t ori_window = 4;

  auto data_param = ContinuousVector::Create<DataContextParam>(64);
  auto data_param_vec = reinterpret_cast<ContinuousVector *>(data_param.get());
  data_param_vec->SetSize(64);
  auto run_context = KernelRunContextFaker().KernelIONum(static_cast<size_t>(UpdateKey::RESERVED), 1).
      NodeIoNum(2,2).IrInputNum(2)
      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .Build();
  run_context.value_holder[static_cast<size_t>(UpdateKey::FLUSH_DATA)].Set(&flush_data, nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::AICORE_CTX)].Set(ctx_ids_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::FIRST_IN_SLICE)].Set(in_slice_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::LAST_IN_SLICE)].Set(in_slice_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::FIRST_OUT_SLICE)].Set(out_slice_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::LAST_OUT_SLICE)].Set(out_slice_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::PREFETCH_IDX)].Set(prefetch_idx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::WRITEBACK_IDX)].Set(prefetch_idx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::INVALID_IDX)].Set(prefetch_idx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::PREFETCH_CTX)].Set(prefetch_ctx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::WRITEBACK_CTX)].Set(writ_ctx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::INVALID_CTX)].Set(invalid_ctx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::ORI_WINDOW_SIZE)].Set(reinterpret_cast<void *>(ori_window), nullptr);
  run_context.value_holder[static_cast<size_t>(UpdateKey::DATA_PARAMS)].Set(data_param_vec, nullptr);

  size_t descBufLen = sizeof(rtFftsPlusComCtx_t) * static_cast<size_t>(16);
  size_t total_size = sizeof(TransTaskInfo) + descBufLen + sizeof(rtFftsPlusSqe_t) ;
  auto holder = ge::MakeUnique<uint8_t[]>(total_size);
  TransTaskInfo *task_info_ptr = reinterpret_cast<TransTaskInfo*>(holder.get());
  size_t buf_offset = sizeof(rtFftsPlusSqe_t);
  task_info_ptr->rt_task_info.descBufLen = descBufLen;
  auto *buff_ptr = &task_info_ptr->args[buf_offset];
  for (int i = 0; i < 4; ++i) {
    auto context = reinterpret_cast<rtFftsPlusAicAivCtx_t*>(buff_ptr);
    if (i > 1) {
      context->contextType = RT_CTX_TYPE_MIX_AIC;
    } else {
      context->contextType = RT_CTX_TYPE_AICORE;
    }
    buff_ptr += sizeof(rtFftsPlusComCtx_t);
  }
  for (int i = 0; i < 4; ++i) {
    auto context = reinterpret_cast<rtFftsPlusDataCtx_t*>(buff_ptr);
    context->contextType = RT_CTX_TYPE_FLUSH_DATA;
    buff_ptr += sizeof(rtFftsPlusComCtx_t);
  }
  for (int i = 0; i < 4; ++i) {
    auto context = reinterpret_cast<rtFftsPlusDataCtx_t*>(buff_ptr);
    context->contextType = RT_CTX_TYPE_INVALIDATE_DATA;
    buff_ptr += sizeof(rtFftsPlusComCtx_t);
  }
  for (int i = 0; i < 4; ++i) {
    auto context = reinterpret_cast<rtFftsPlusDataCtx_t*>(buff_ptr);
    context->contextType = RT_CTX_TYPE_WRITEBACK_DATA;
    buff_ptr += sizeof(rtFftsPlusComCtx_t);
  }
  rtFftsPlusTaskInfo_t task_inf;
  auto *const ffts_plus_sqe = ge::PtrToPtr<uint8_t, rtFftsPlusSqe_t>(task_info_ptr->args);
  task_inf.fftsPlusSqe = ffts_plus_sqe;
  task_inf.descBuf = &task_info_ptr->args[buf_offset];
  ffts_plus_sqe->totalContextNum = 16;
  run_context.value_holder[static_cast<size_t>(UpdateKey::TASK_INFO)].Set(&task_inf, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("AICoreUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);

  run_context.value_holder[static_cast<size_t>(UpdateKey::FIRST_IN_SLICE)].Set(nullptr, nullptr);
  ASSERT_NE(registry.FindKernelFuncs("AICoreUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);
  run_context.value_holder[static_cast<size_t>(UpdateKey::FIRST_IN_SLICE)].Set(in_slice_vec, nullptr);

  run_context.value_holder[static_cast<size_t>(UpdateKey::LAST_IN_SLICE)].Set(nullptr, nullptr);
  ASSERT_NE(registry.FindKernelFuncs("AICoreUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);
  run_context.value_holder[static_cast<size_t>(UpdateKey::LAST_IN_SLICE)].Set(in_slice_vec, nullptr);

  run_context.value_holder[static_cast<size_t>(UpdateKey::FIRST_OUT_SLICE)].Set(nullptr, nullptr);
  ASSERT_NE(registry.FindKernelFuncs("AICoreUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);
  run_context.value_holder[static_cast<size_t>(UpdateKey::FIRST_OUT_SLICE)].Set(out_slice_vec, nullptr);

  run_context.value_holder[static_cast<size_t>(UpdateKey::LAST_OUT_SLICE)].Set(nullptr, nullptr);
  ASSERT_NE(registry.FindKernelFuncs("AICoreUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);
  run_context.value_holder[static_cast<size_t>(UpdateKey::LAST_OUT_SLICE)].Set(out_slice_vec, nullptr);

  prefetch_idx_vec->SetSize(0);
  run_context.value_holder[static_cast<size_t>(UpdateKey::PREFETCH_IDX)].Set(prefetch_idx_vec, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("AICoreUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);
  prefetch_idx_vec->SetSize(1);
  run_context.value_holder[static_cast<size_t>(UpdateKey::PREFETCH_IDX)].Set(prefetch_idx_vec, nullptr);

  prefetch_idx_ptr[0] = 100;
  ASSERT_NE(registry.FindKernelFuncs("AICoreUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);
  prefetch_idx_ptr[0] = 0;

  Shape empty_shape({});
  in_slice_ptr[0] = empty_shape;
  ASSERT_NE(registry.FindKernelFuncs("AICoreUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);
  in_slice_ptr[0] = shape;

  ffts_plus_sqe->totalContextNum = 1;
  ASSERT_NE(registry.FindKernelFuncs("AICoreUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);
  ffts_plus_sqe->totalContextNum = 16;
}

TEST_F(FFTSAICoreKernelTestUT, test_ffts_update_auto_args) {
  // update args
  auto level_1_allocator = memory::CachingMemAllocator::GetAllocator();
  ASSERT_NE(level_1_allocator, nullptr);
  auto level_2_allocator = memory::FftsMemAllocator::GetAllocator(*level_1_allocator, 2U);
  ASSERT_NE(level_2_allocator, nullptr);
  auto work_space = ContinuousVector::Create<memory::FftsMemBlock *>(3);
  auto work_space_vector = reinterpret_cast<ContinuousVector *>(work_space.get());
  work_space_vector->SetSize(3);
  auto work_space_ptr = reinterpret_cast<memory::FftsMemBlock **>(work_space_vector->MutableData());
  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    work_space_ptr[i] = level_2_allocator->Malloc(2);
  }

  uint32_t thread_dim = 2;
  uint32_t window_size = 2;
  gert::GertTensorData data;
  AICoreSinkRet sink_ret;

  auto run_context = BuildKernelRunContext(static_cast<size_t>(AutoArgsInKey::kNUM) + 3, static_cast<size_t>(kernel::ArgsOutKey::kNUM));
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::WORKSPACE)].Set(work_space_vector, nullptr);
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::SINK_RET)].Set(&sink_ret, nullptr);
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::THREAD_DIM)].Set(reinterpret_cast<void *>(thread_dim), nullptr);
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::WINDOW_SIZE)].Set(reinterpret_cast<void *>(window_size), nullptr);

  auto offset = ContinuousVector::Create<uint64_t>(6);
  auto offset_vector = reinterpret_cast<ContinuousVector *>(offset.get());
  offset_vector->SetSize(5);
  auto offset_vector_ptr = reinterpret_cast<uint64_t*>(offset_vector->MutableData());
  for (size_t i = 0; i < offset_vector->GetSize(); i++) {
    offset_vector_ptr[i] = i;
  }
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::THREAD_OFFSET)].Set((void*)offset_vector, nullptr);
  size_t io_num = 1;
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::IN_NUM)].Set((void*)io_num, nullptr);
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::OUT_NUM)].Set((void*)io_num, nullptr);
  auto device_data = std::vector<int8_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  GertTensorData tensor_data = {(uint8_t *)device_data.data(), 0U, kTensorPlacementEnd, -1};
  GertTensorData out_data = {(uint8_t *)device_data.data(), 0U, kTensorPlacementEnd, -1};
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::IO_START)].Set(&tensor_data, nullptr);
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::IO_START) + 1].Set(&out_data, nullptr);

  NodeMemPara node_para;
  RtFFTSKernelLaunchArgs::ComputeNodeDesc node_desc;
  node_desc.max_tiling_data = 63;
  node_desc.max_tail_tiling_data = 63;
  node_desc.addr_num = 1;
  node_desc.input_num = 1;
  node_desc.output_num = 1;
  node_desc.workspace_cap = 8;
  node_desc.thread_num_max = 16;
  size_t total_size = 0;
  ge::NodePtr tmp_node = std::make_shared<ge::Node>();
  auto rt_arg = RtFFTSKernelLaunchArgs::Create(tmp_node, node_desc, total_size);
  node_para.host_addr = rt_arg.get();
  char *mem_2 = new char[total_size];
  node_para.dev_addr = (void*)mem_2;
  AICoreSubTaskFlush flush_data;
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::IO_START) + 2].Set(&flush_data, nullptr);
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::ARGS_PARA)].Set(&node_para, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSUpdateAutoAICoreArgs")->outputs_creator(nullptr, run_context),
  ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSUpdateAutoAICoreArgs")->run_func(run_context),
      ge::GRAPH_SUCCESS);
  EXPECT_FALSE(registry.FindKernelFuncs("FFTSUpdateAutoAICoreArgs")->trace_printer(run_context).empty());

  // io index over size
  uint32_t over_index = 128;
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::IN_NUM)].Set(reinterpret_cast<void *>(over_index), nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->outputs_creator(nullptr, run_context),
  ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->run_func(run_context),
      ge::GRAPH_SUCCESS);

  // io index over offset size
  over_index = 3;
  run_context.value_holder[static_cast<size_t>(AutoArgsInKey::IN_NUM)].Set(reinterpret_cast<void *>(over_index), nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->outputs_creator(nullptr, run_context),
  ge::GRAPH_SUCCESS);
  ASSERT_NE(registry.FindKernelFuncs("FFTSUpdateAICoreArgs")->run_func(run_context),
    ge::GRAPH_SUCCESS);
  delete[] mem_2;
  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    level_2_allocator->Free(work_space_ptr[i]);
  }
  level_2_allocator->Recycle();
  level_1_allocator->Finalize();
}

TEST_F(FFTSAICoreKernelTestUT, test_auto_aicore_update_context) {
  AICoreSubTaskFlush flush_data;
  flush_data.input_addr_vv[0][0] = 0x1000;
  flush_data.input_addr_vv[0][1] = 0x1001;
  flush_data.output_addr_vv[0][0] = 0x2000;
  flush_data.output_addr_vv[0][1] = 0x2001;
  flush_data.thread_dim = 2;
  flush_data.window_size = 2;

  auto prefetch_idx = ContinuousVector::Create<uint32_t>(2);
  auto prefetch_idx_vec = reinterpret_cast<ContinuousVector *>(prefetch_idx.get());
  prefetch_idx_vec->SetSize(1);
  auto prefetch_idx_ptr = reinterpret_cast<uint32_t *>(prefetch_idx_vec->MutableData());
  for (size_t i = 0; i < prefetch_idx_vec->GetSize(); i++) {
    prefetch_idx_ptr[i] = 0;
  }
  auto empty_idx = ContinuousVector::Create<uint32_t>(2);
  auto empty_idx_vec = reinterpret_cast<ContinuousVector *>(empty_idx.get());
  empty_idx_vec->SetSize(0);

  // context id: 0~3
  auto ctx_ids = ContinuousVector::Create<int32_t>(4);
  auto ctx_ids_vec = reinterpret_cast<ContinuousVector *>(ctx_ids.get());
  ctx_ids_vec->SetSize(4);
  auto ctx_ids_ptr = reinterpret_cast<int32_t *>(ctx_ids_vec->MutableData());
  for (size_t i = 0; i < ctx_ids_vec->GetSize(); i++) {
    ctx_ids_ptr[i] = i;
  }

  // prefetch context id: 4~5
  auto prefetch_ctx = ContinuousVector::Create<uint32_t>(4);
  auto prefetch_ctx_vec = reinterpret_cast<ContinuousVector *>(prefetch_ctx.get());
  prefetch_ctx_vec->SetSize(2);
  auto prefetch_ctx_ptr = reinterpret_cast<uint32_t *>(prefetch_ctx_vec->MutableData());
  for (size_t i = 0; i < prefetch_ctx_vec->GetSize(); i++) {
    prefetch_ctx_ptr[i] = i + 4;
  }
  // writeback context id: 6~7
  auto writ_ctx = ContinuousVector::Create<uint32_t>(4);
  auto writ_ctx_vec = reinterpret_cast<ContinuousVector *>(writ_ctx.get());
  writ_ctx_vec->SetSize(2);
  auto writ_ctx_ptr = reinterpret_cast<uint32_t *>(writ_ctx_vec->MutableData());
  for (size_t i = 0; i < writ_ctx_vec->GetSize(); i++) {
    writ_ctx_ptr[i] = i + 6;
  }
  // invalid context id: 8~9
  auto invalid_ctx = ContinuousVector::Create<uint32_t>(4);
  auto invalid_ctx_vec = reinterpret_cast<ContinuousVector *>(invalid_ctx.get());
  invalid_ctx_vec->SetSize(2);
  auto invalid_ctx_ptr = reinterpret_cast<uint32_t *>(invalid_ctx_vec->MutableData());
  for (size_t i = 0; i < invalid_ctx_vec->GetSize(); i++) {
    invalid_ctx_ptr[i] = i + 8;
  }
  auto run_context = KernelRunContextFaker().KernelIONum(static_cast<size_t>(AutoUpdateKey::RESERVED), 0).
      NodeIoNum(2,2).IrInputNum(2)
      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .Build();
  run_context.value_holder[static_cast<size_t>(AutoUpdateKey::FLUSH_DATA)].Set(&flush_data, nullptr);
  run_context.value_holder[static_cast<size_t>(AutoUpdateKey::AICORE_CTX)].Set(ctx_ids_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(AutoUpdateKey::PREFETCH_IDX)].Set(prefetch_idx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(AutoUpdateKey::WRITEBACK_IDX)].Set(prefetch_idx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(AutoUpdateKey::INVALID_IDX)].Set(empty_idx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(AutoUpdateKey::PREFETCH_CTX)].Set(prefetch_ctx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(AutoUpdateKey::WRITEBACK_CTX)].Set(writ_ctx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(AutoUpdateKey::INVALID_CTX)].Set(invalid_ctx_vec, nullptr);

  size_t descBufLen = sizeof(rtFftsPlusComCtx_t) * static_cast<size_t>(16);
  size_t total_size = sizeof(TransTaskInfo) + descBufLen + sizeof(rtFftsPlusSqe_t) ;
  auto holder = ge::MakeUnique<uint8_t[]>(total_size);
  TransTaskInfo *task_info_ptr = reinterpret_cast<TransTaskInfo*>(holder.get());
  size_t buf_offset = sizeof(rtFftsPlusSqe_t);
  task_info_ptr->offsets[static_cast<size_t>(InfoStType::kDescBuf)] = buf_offset;
  task_info_ptr->rt_task_info.descBufLen = descBufLen;
  auto *buff_ptr = &task_info_ptr->args[buf_offset];
  for (int i = 0; i < 4; ++i) {
    buff_ptr += sizeof(rtFftsPlusComCtx_t);
    auto context = reinterpret_cast<rtFftsPlusAicAivCtx_t*>(buff_ptr);
    context->contextType = RT_CTX_TYPE_AICORE;
  }
  for (int i = 0; i < 2; ++i) {
    buff_ptr += sizeof(rtFftsPlusComCtx_t);
    auto context = reinterpret_cast<rtFftsPlusDataCtx_t*>(buff_ptr);
    context->contextType = RT_CTX_TYPE_FLUSH_DATA;
  }
  for (int i = 0; i < 2; ++i) {
    buff_ptr += sizeof(rtFftsPlusComCtx_t);
    auto context = reinterpret_cast<rtFftsPlusDataCtx_t*>(buff_ptr);
    context->contextType = RT_CTX_TYPE_WRITEBACK_DATA;
  }
  for (int i = 0; i < 2; ++i) {
    buff_ptr += sizeof(rtFftsPlusComCtx_t);
    auto context = reinterpret_cast<rtFftsPlusDataCtx_t*>(buff_ptr);
    context->contextType = RT_CTX_TYPE_INVALIDATE_DATA;
  }
  rtFftsPlusTaskInfo_t task_inf;
  auto *const ffts_plus_sqe = ge::PtrToPtr<uint8_t, rtFftsPlusSqe_t>(task_info_ptr->args);
  task_inf.fftsPlusSqe = ffts_plus_sqe;
  task_inf.descBuf = &task_info_ptr->args[buf_offset];
  ffts_plus_sqe->totalContextNum = 16;
  run_context.value_holder[static_cast<size_t>(AutoUpdateKey::TASK_INFO)].Set(&task_inf, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("StaAutoUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);

  flush_data.window_size = 5;
  ASSERT_NE(registry.FindKernelFuncs("StaAutoUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);
  flush_data.window_size = 2;

  prefetch_idx_ptr[0] = 155;
  ASSERT_NE(registry.FindKernelFuncs("StaAutoUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);
  prefetch_idx_ptr[0] = 0;

  prefetch_ctx_ptr[0] = 24;
  ASSERT_NE(registry.FindKernelFuncs("StaAutoUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);
  prefetch_ctx_ptr[0] = 4;

  ctx_ids_ptr[0] = 21;
  ASSERT_NE(registry.FindKernelFuncs("StaAutoUpdateContext")->run_func(run_context), ge::GRAPH_SUCCESS);
  ctx_ids_ptr[0] = 0;

  // profiling
  uint32_t blk = 4;
  run_context.value_holder[static_cast<size_t>(AutoUpdateKey::BLOCK_DIM)].Set(reinterpret_cast<void *>(blk), nullptr);
  ProfNodeAdditionInfo info;
  CannProfilingInfoWrapper prof_info(&info);
  ASSERT_EQ(registry.FindKernelFuncs("StaAutoUpdateContext")->profiling_info_filler(run_context, prof_info),
            ge::GRAPH_SUCCESS);
  ASSERT_EQ(prof_info.add_infos_[0]->node_basic_info.data.nodeBasicInfo.blockDim, 4);
}

TEST_F(FFTSAICoreKernelTestUT, test_AICoreUpdateGeDataDumpInfo) {
  auto context = KernelRunContextFaker().KernelIONum(static_cast<size_t>(DataDumpKey::RESERVED) + 1, 0).NodeIoNum(1,1)
      .IrInputNum(1)
      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
      .Build();

  uint32_t thread_dim = 2;
  context.value_holder[static_cast<size_t>(DataDumpKey::THREAD_DIM)].Set(reinterpret_cast<void *>(thread_dim), nullptr);
  auto ctx_ids = ContinuousVector::Create<int32_t>(4);
  auto ctx_ids_vec = reinterpret_cast<ContinuousVector *>(ctx_ids.get());
  ctx_ids_vec->SetSize(4);
  auto ctx_ids_ptr = reinterpret_cast<int32_t *>(ctx_ids_vec->MutableData());
  for (size_t i = 0; i < ctx_ids_vec->GetSize(); i++) {
    ctx_ids_ptr[i] = i;
  }
  context.value_holder[static_cast<size_t>(DataDumpKey::AICORE_CTX)].Set(ctx_ids_vec, nullptr);

  AICoreThreadParam thread_param{0};
  thread_param.input_num = 1;
  thread_param.input_output_num = 2;
  context.value_holder[static_cast<size_t>(DataDumpKey::THREAD_PARAM)].Set(&thread_param, nullptr);

  auto in_type = ContinuousVector::Create<uint32_t>(1);
  auto in_type_vec = reinterpret_cast<ContinuousVector *>(in_type.get());
  in_type_vec->SetSize(1);
  auto in_type_ptr = reinterpret_cast<uint32_t*>(in_type_vec->MutableData());
  in_type_ptr[0] = 0;

  auto out_type = ContinuousVector::Create<uint32_t>(1);
  auto out_type_vec = reinterpret_cast<ContinuousVector *>(out_type.get());
  out_type_vec->SetSize(1);
  auto out_type_ptr = reinterpret_cast<uint32_t*>(out_type_vec->MutableData());
  out_type_ptr[0] = 0;
  context.value_holder[static_cast<size_t>(DataDumpKey::IN_MEM_TYPE)].Set(in_type_vec, nullptr);
  context.value_holder[static_cast<size_t>(DataDumpKey::OUT_MEM_TYPE)].Set(out_type_vec, nullptr);

  Shape shape({3, 12, 16});
  auto in_shapes = ContinuousVector::Create<Shape>(1);
  auto in_shapes_vec = reinterpret_cast<ContinuousVector *>(in_shapes.get());
  in_shapes_vec->SetSize(1);
  auto in_shapes_vec_ptr = reinterpret_cast<Shape *>(in_shapes_vec->MutableData());
  in_shapes_vec_ptr[0] = shape;

  auto out_shapes = ContinuousVector::Create<Shape>(1);
  auto out_shapes_vec = reinterpret_cast<ContinuousVector *>(out_shapes.get());
  out_shapes_vec->SetSize(1);
  auto out_shapes_ptr = reinterpret_cast<Shape *>(out_shapes_vec->MutableData());
  out_shapes_ptr[0] = shape;

  auto last_in_shapes = ContinuousVector::Create<Shape>(1);
  auto last_in_shapes_vec = reinterpret_cast<ContinuousVector *>(last_in_shapes.get());
  last_in_shapes_vec->SetSize(1);
  auto last_in_shapes_ptr = reinterpret_cast<Shape *>(last_in_shapes_vec->MutableData());
  last_in_shapes_ptr[0] = shape;

  auto last_out_shapes = ContinuousVector::Create<Shape>(1);
  auto last_out_shapes_vec = reinterpret_cast<ContinuousVector *>(last_out_shapes.get());
  last_out_shapes_vec->SetSize(1);
  auto last_out_shapes_ptr = reinterpret_cast<Shape *>(last_out_shapes_vec->MutableData());
  last_out_shapes_ptr[0] = shape;
  context.value_holder[static_cast<size_t>(DataDumpKey::IN_SHAPES)].Set(in_shapes_vec, nullptr);
  context.value_holder[static_cast<size_t>(DataDumpKey::OUT_SHAPES)].Set(out_shapes_vec, nullptr);
  context.value_holder[static_cast<size_t>(DataDumpKey::LAST_IN_SHAPES)].Set(last_in_shapes_vec, nullptr);
  context.value_holder[static_cast<size_t>(DataDumpKey::LAST_OUT_SHAPES)].Set(last_out_shapes_vec, nullptr);

  auto input_slice_indexes = ContinuousVector::Create<uint32_t>(1);
  auto input_slice_indexes_vec = reinterpret_cast<ContinuousVector *>(input_slice_indexes.get());
  input_slice_indexes_vec->SetSize(1);
  auto input_slice_indexes_ptr = reinterpret_cast<uint32_t*>(input_slice_indexes_vec->MutableData());
  input_slice_indexes_ptr[0] = 1;
  auto output_slice_indexes = ContinuousVector::Create<uint32_t>(1);
  auto output_slice_indexes_vec = reinterpret_cast<ContinuousVector *>(output_slice_indexes.get());
  output_slice_indexes_vec->SetSize(1);
  auto output_slice_indexes_ptr = reinterpret_cast<uint32_t*>(output_slice_indexes_vec->MutableData());
  output_slice_indexes_ptr[0] = 1;
  context.value_holder[static_cast<size_t>(DataDumpKey::INPUT_SLICE_INDEXES)].Set(input_slice_indexes_vec, nullptr);
  context.value_holder[static_cast<size_t>(DataDumpKey::OUTPUT_SLICE_INDEXES)].Set(output_slice_indexes_vec, nullptr);

  auto device_data1 = std::vector<int8_t>{10};
  GertTensorData in_data = {(uint8_t *)device_data1.data(), 0U, kTensorPlacementEnd, -1};
  GertTensorData out_data = {(uint8_t *)device_data1.data(), 0U, kTensorPlacementEnd, -1};
  context.value_holder[static_cast<size_t>(DataDumpKey::IO_START)].Set(&in_data, nullptr);
  context.value_holder[static_cast<size_t>(DataDumpKey::IO_START) + 1].Set(&out_data, nullptr);

  ASSERT_NE(registry.FindKernelFuncs("AICoreUpdateDataDumpInfo"), nullptr);
  NodeDumpUnit dump_unit;
  gert::ExecutorDataDumpInfoWrapper wrapper(&dump_unit);
  auto ret = registry.FindKernelFuncs("AICoreUpdateDataDumpInfo")->data_dump_info_filler(context, wrapper);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("AICoreUpdateDataDumpInfo")->run_func(context),
      ge::GRAPH_SUCCESS);

}

TEST_F(FFTSAICoreKernelTestUT, test_AICoreUpdateGeExceptionDumpInfo) {
  auto context = BuildKernelRunContext(static_cast<size_t>(ExceptionDumpKey::RESERVED), 0);
  uint32_t thread_dim = 1;
  context.value_holder[static_cast<size_t>(ExceptionDumpKey::THREAD_DIM)].Set(reinterpret_cast<void *>(thread_dim), nullptr);

  auto level_1_allocator = memory::CachingMemAllocator::GetAllocator();
  ASSERT_NE(level_1_allocator, nullptr);
  auto level_2_allocator = memory::FftsMemAllocator::GetAllocator(*level_1_allocator, 2U);
  ASSERT_NE(level_2_allocator, nullptr);
  size_t ws_size = 2;
  auto work_space = ContinuousVector::Create<memory::FftsMemBlock *>(ws_size);
  auto work_space_vector = reinterpret_cast<ContinuousVector *>(work_space.get());
  work_space_vector->SetSize(ws_size);
  auto work_space_ptr = reinterpret_cast<memory::FftsMemBlock **>(work_space_vector->MutableData());
  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    work_space_ptr[i] = level_2_allocator->Malloc(ws_size);
  }
  context.value_holder[static_cast<size_t>(ExceptionDumpKey::WORKSPACE)].Set(work_space_vector, nullptr);

  RtFFTSKernelLaunchArgs::ComputeNodeDesc node_desc;
  node_desc.max_tiling_data = 63;
  node_desc.max_tail_tiling_data = 0;
  node_desc.addr_num = 0;
  node_desc.input_num = 2;
  node_desc.output_num = 1;
  node_desc.workspace_cap = 8;
  node_desc.thread_num_max = 1;
  size_t size = 0;
  ge::NodePtr tmp_node = std::make_shared<ge::Node>();
  auto rt_arg = RtFFTSKernelLaunchArgs::Create(tmp_node, node_desc, size);

  NodeMemPara node_para;
  char *mem_1 = new char[size];
  char *mem_2 = new char[size];
  node_para.host_addr = (void*)mem_1;
  node_para.dev_addr = (void*)mem_2;
  (void)memcpy_s(node_para.host_addr, node_para.size, rt_arg.get(), node_para.size);
  context.value_holder[static_cast<size_t>(ExceptionDumpKey::ARGS_PARA)].Set(&node_para, nullptr);

  ExceptionDumpUint dump_unit;
  ExecutorExceptionDumpInfoWrapper wrapper(&dump_unit);
  ASSERT_NE(registry.FindKernelFuncs("AICoreUpdateExceptionDumpInfo"), nullptr);
  auto ret = registry.FindKernelFuncs("AICoreUpdateExceptionDumpInfo")->exception_dump_info_filler(context, wrapper);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("AICoreUpdateExceptionDumpInfo")->run_func(context),
      ge::GRAPH_SUCCESS);
  delete[] mem_1;
  delete[] mem_2;
  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    level_2_allocator->Free(work_space_ptr[i]);
  }
  level_2_allocator->Recycle();
  level_1_allocator->Finalize();
}

TEST_F(FFTSAICoreKernelTestUT, set_node_skip_ctx_test) {
  auto run_context = BuildKernelRunContext(static_cast<size_t>(SkipInKey::kNUM), 0);
  SkipCtxRecord skip_holder;
  skip_holder.Init();
  run_context.value_holder[static_cast<size_t>(SkipInKey::DISCARD_HOLDER)].Set(&skip_holder, nullptr);

  uint32_t ctx_type = RT_CTX_TYPE_AICORE;
  run_context.value_holder[static_cast<size_t>(SkipInKey::CTX_TYPE)].Set(&ctx_type, nullptr);

  auto node_ctx = ContinuousVector::Create<uint32_t>(4);
  auto node_ctx_vec = reinterpret_cast<ContinuousVector *>(node_ctx.get());
  node_ctx_vec->SetSize(3);
  auto node_ctx_ptr = reinterpret_cast<uint32_t *>(node_ctx_vec->MutableData());
  for (size_t i = 0; i < node_ctx_vec->GetSize(); i++) {
    node_ctx_ptr[i] = i;
  }
  run_context.value_holder[static_cast<size_t>(SkipInKey::CTX_ID)].Set(node_ctx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(SkipInKey::ATOMIC_CTX_ID)].Set(node_ctx_vec, nullptr);

  auto writ_ctx = ContinuousVector::Create<uint32_t>(4);
  auto writ_ctx_vec = reinterpret_cast<ContinuousVector *>(writ_ctx.get());
  writ_ctx_vec->SetSize(2);
  auto writ_ctx_ptr = reinterpret_cast<uint32_t *>(writ_ctx_vec->MutableData());
  for (size_t i = 0; i < writ_ctx_vec->GetSize(); i++) {
    writ_ctx_ptr[i] = i + 4;
  }
  run_context.value_holder[static_cast<size_t>(SkipInKey::PREFETCH_CTX_ID)].Set(writ_ctx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(SkipInKey::INVALID_CTX_ID)].Set(writ_ctx_vec, nullptr);
  run_context.value_holder[static_cast<size_t>(SkipInKey::WRITEBACK_CTX_ID)].Set(writ_ctx_vec, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("SetNodeSkipCtx")->run_func(run_context), ge::GRAPH_SUCCESS);
  auto context = run_context.GetContext<KernelContext>();
  auto skip_holder_ptr = context->GetInputValue<SkipCtxRecord*>(static_cast<size_t>(SkipInKey::DISCARD_HOLDER));
  ASSERT_EQ(skip_holder_ptr->GetCtxNum(), 12);
  uint32_t ctx_id = 0;
  ctx_type = 1;
  ASSERT_EQ(skip_holder_ptr->GetSkipCtx(4, ctx_id, ctx_type), true);
  ASSERT_EQ(ctx_id, 1);
  ASSERT_EQ(ctx_type, RT_CTX_TYPE_AIV);
}
TEST_F(FFTSAICoreKernelTestUT, ExpandDfxWorkspaceSize_test) {
  auto run_context = BuildKernelRunContext(2, 0);
  auto work_space = ContinuousVector::Create<size_t>(3);
  auto work_space_vector = reinterpret_cast<ContinuousVector *>(work_space.get());
  work_space_vector->SetSize(3);
  auto work_space_ptr = reinterpret_cast<size_t *>(work_space_vector->MutableData());
  for (size_t i = 0; i < work_space_vector->GetSize(); i++) {
    work_space_ptr[i] = i + 100;
  }
  run_context.value_holder[0].Set(work_space_vector, nullptr);
  int64_t buf_size = 0;
  run_context.value_holder[1].Set(reinterpret_cast<void *>(buf_size), nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("ExpandDfxWorkspaceSize")->run_func(run_context), ge::GRAPH_SUCCESS);
  auto context = run_context.GetContext<KernelContext>();
  auto workspace_v = context->MutableInputPointer<gert::TypedContinuousVector<size_t>>(0U);
  auto work_vec = reinterpret_cast<size_t *>(workspace_v->MutableData());
  ASSERT_EQ(work_vec[0], 100);

  buf_size = 222;
  run_context.value_holder[1].Set(reinterpret_cast<void *>(buf_size), nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("ExpandDfxWorkspaceSize")->run_func(run_context), ge::GRAPH_SUCCESS);
  ASSERT_EQ(work_vec[0], 322);
}

}  // namespace gert
