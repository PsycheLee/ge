/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "common/model/ge_model.h"
#include "common/model/ge_root_model.h"
#include "framework/common/helper/model_helper.h"
#include "framework/common/helper/om_file_helper.h"
#include "framework/common/types.h"
#include "graph/custom_op.h"
#include "graph/custom_op_factory.h"

namespace ge {
namespace {
constexpr const char *kCollectRootType = "StModelHelperCollectRootPortableOp";
constexpr const char *kCollectSubType = "StModelHelperCollectSubPortableOp";
constexpr const char *kSerializeNonPortableType = "StModelHelperSerializeNonPortableOp";
constexpr const char *kSerializeFailType = "StModelHelperSerializeFailPortableOp";
constexpr const char *kSerializeEmptyType = "StModelHelperSerializeEmptyPortableOp";
constexpr const char *kSerializeSuccessType = "StModelHelperSerializeSuccessPortableOp";
constexpr const char *kSaveEmptyRootType = "StModelHelperSaveEmptyRootPortableOp";
constexpr const char *kSaveEmptySubType = "StModelHelperSaveEmptySubPortableOp";
constexpr const char *kSaveSuccessRootType = "StModelHelperSaveSuccessRootPortableOp";
constexpr const char *kSaveSuccessSubType = "StModelHelperSaveSuccessSubPortableOp";
constexpr const char *kLoadSuccessType = "StModelHelperLoadSuccessPortableOp";

const std::vector<uint8_t> kPortableKernelBin = {0x11U, 0x22U, 0x33U};
size_t g_deserialize_called_count = 0U;
size_t g_last_deserialize_bin_size = 0U;

class TestableModelHelper : public ModelHelper {
 public:
  using ModelHelper::CollectUsedCustomOpTypes;
  using ModelHelper::LoadCustomKernels;
  using ModelHelper::SaveCustomKernelsPartition;
  using ModelHelper::SerializeCustomOpKernel;
};

class PortableOpForSerializeSuccess : public PortableOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    return GRAPH_SUCCESS;
  }

  graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    buffer = kPortableKernelBin;
    return GRAPH_SUCCESS;
  }

  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    (void)buffer;
    return GRAPH_SUCCESS;
  }
};

class PortableOpForSerializeEmpty : public PortableOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    return GRAPH_SUCCESS;
  }

  graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    buffer.clear();
    return GRAPH_SUCCESS;
  }

  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    (void)buffer;
    return GRAPH_SUCCESS;
  }
};

class PortableOpForSerializeFail : public PortableOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    return GRAPH_SUCCESS;
  }

  graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    (void)buffer;
    return GRAPH_FAILED;
  }

  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    (void)buffer;
    return GRAPH_SUCCESS;
  }
};

class NonPortableCustomOp : public BaseCustomOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    return GRAPH_SUCCESS;
  }
};

class PortableOpForDeserializeRecord : public PortableOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    return GRAPH_SUCCESS;
  }

  graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    buffer = kPortableKernelBin;
    return GRAPH_SUCCESS;
  }

  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    g_deserialize_called_count++;
    g_last_deserialize_bin_size = buffer.size();
    return GRAPH_SUCCESS;
  }
};

static void RegisterCustomOpCreatorForSt(const std::string &op_type, const BaseOpCreator &creator) {
  const auto ret = CustomOpFactory::RegisterCustomOpCreator(op_type.c_str(), creator);
  EXPECT_TRUE((ret == GRAPH_SUCCESS) || (ret == GRAPH_FAILED));
}

static NodePtr AddNodeWithType(const ComputeGraphPtr &graph, const std::string &node_name, const std::string &op_type) {
  auto op_desc = std::make_shared<OpDesc>(node_name, op_type);
  if (op_desc == nullptr) {
    return nullptr;
  }
  (void)op_desc->AddDynamicInputDesc("x", 1);
  (void)op_desc->AddDynamicOutputDesc("y", 1);
  return graph->AddNode(op_desc);
}

static GeRootModelPtr CreateRootModelForCustomKernels(const std::string &root_op_type,
                                                       const std::string &sub_op_type,
                                                       const bool with_null_sub_model,
                                                       const bool with_null_sub_graph) {
  auto root_graph = std::make_shared<ComputeGraph>("st_root_graph_for_custom_kernels_helper");
  if (!root_op_type.empty()) {
    (void)AddNodeWithType(root_graph, "root_custom_node", root_op_type);
  }
  (void)AddNodeWithType(root_graph, "root_builtin_node", "Data");

  auto ge_root_model = std::make_shared<GeRootModel>();
  if (ge_root_model->Initialize(root_graph) != SUCCESS) {
    return nullptr;
  }

  auto sub_graph = std::make_shared<ComputeGraph>("st_sub_graph_for_custom_kernels_helper");
  if (!sub_op_type.empty()) {
    (void)AddNodeWithType(sub_graph, "sub_custom_node", sub_op_type);
  }
  auto sub_model = std::make_shared<GeModel>();
  sub_model->SetGraph(sub_graph);
  ge_root_model->SetSubgraphInstanceNameToModel("st_sub_graph_with_custom_node", sub_model);

  if (with_null_sub_model) {
    ge_root_model->SetSubgraphInstanceNameToModel("st_sub_graph_null_model", nullptr);
  }
  if (with_null_sub_graph) {
    auto null_graph_model = std::make_shared<GeModel>();
    ge_root_model->SetSubgraphInstanceNameToModel("st_sub_graph_null_graph", null_graph_model);
  }
  return ge_root_model;
}

static std::vector<uint8_t> BuildCustomKernelPartitionPayload(const std::string &op_type,
                                                              const std::vector<uint8_t> &bin) {
  CustomKernelItemHeader header{kCustomKernelItemMagic, static_cast<uint32_t>(op_type.size()),
                                static_cast<uint32_t>(bin.size())};
  std::vector<uint8_t> payload(sizeof(CustomKernelItemHeader) + op_type.size() + bin.size(), 0U);
  (void)std::memcpy(payload.data(), &header, sizeof(CustomKernelItemHeader));
  (void)std::memcpy(payload.data() + sizeof(CustomKernelItemHeader), op_type.data(), op_type.size());
  if (!bin.empty()) {
    (void)std::memcpy(payload.data() + sizeof(CustomKernelItemHeader) + op_type.size(), bin.data(), bin.size());
  }
  return payload;
}

}  // namespace

class TestModelCustomKernelsHelper : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(TestModelCustomKernelsHelper, collect_used_custom_op_types_collects_root_subgraph_and_skips_invalid_subgraphs) {
  RegisterCustomOpCreatorForSt(kCollectRootType, []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<PortableOpForSerializeSuccess>();
  });
  RegisterCustomOpCreatorForSt(kCollectSubType, []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<PortableOpForSerializeSuccess>();
  });

  const auto ge_root_model = CreateRootModelForCustomKernels(kCollectRootType, kCollectSubType, true, true);
  ASSERT_NE(ge_root_model, nullptr);

  TestableModelHelper model_helper;
  std::set<std::string> used_custom_op_types;
  EXPECT_EQ(model_helper.CollectUsedCustomOpTypes(ge_root_model, used_custom_op_types), SUCCESS);
  EXPECT_EQ(used_custom_op_types.size(), 2U);
  EXPECT_EQ(used_custom_op_types.count(kCollectRootType), 1U);
  EXPECT_EQ(used_custom_op_types.count(kCollectSubType), 1U);
}

TEST_F(TestModelCustomKernelsHelper, serialize_custom_op_kernel_covers_all_target_branches) {
  RegisterCustomOpCreatorForSt(kSerializeNonPortableType, []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<NonPortableCustomOp>();
  });
  RegisterCustomOpCreatorForSt(kSerializeFailType, []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<PortableOpForSerializeFail>();
  });
  RegisterCustomOpCreatorForSt(kSerializeEmptyType, []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<PortableOpForSerializeEmpty>();
  });
  RegisterCustomOpCreatorForSt(kSerializeSuccessType, []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<PortableOpForSerializeSuccess>();
  });

  TestableModelHelper model_helper;

  std::vector<uint8_t> create_fail_merged_kernels = {0xA1U};
  EXPECT_EQ(model_helper.SerializeCustomOpKernel("StModelHelperSerializeCreateFailPortableOp", create_fail_merged_kernels),
            SUCCESS);
  EXPECT_EQ(create_fail_merged_kernels, std::vector<uint8_t>({0xA1U}));

  std::vector<uint8_t> non_portable_merged_kernels = {0xB2U};
  EXPECT_EQ(model_helper.SerializeCustomOpKernel(kSerializeNonPortableType, non_portable_merged_kernels), SUCCESS);
  EXPECT_EQ(non_portable_merged_kernels, std::vector<uint8_t>({0xB2U}));

  std::vector<uint8_t> serialize_fail_merged_kernels = {0xC3U};
  EXPECT_EQ(model_helper.SerializeCustomOpKernel(kSerializeFailType, serialize_fail_merged_kernels), GRAPH_FAILED);
  EXPECT_EQ(serialize_fail_merged_kernels, std::vector<uint8_t>({0xC3U}));

  std::vector<uint8_t> empty_bin_merged_kernels = {0xD4U};
  EXPECT_EQ(model_helper.SerializeCustomOpKernel(kSerializeEmptyType, empty_bin_merged_kernels), SUCCESS);
  EXPECT_EQ(empty_bin_merged_kernels, std::vector<uint8_t>({0xD4U}));

  std::vector<uint8_t> success_merged_kernels = {0xE5U};
  const auto old_size = success_merged_kernels.size();
  EXPECT_EQ(model_helper.SerializeCustomOpKernel(kSerializeSuccessType, success_merged_kernels), SUCCESS);

  const auto expected_size =
      old_size + sizeof(CustomKernelItemHeader) + strlen(kSerializeSuccessType) + kPortableKernelBin.size();
  ASSERT_EQ(success_merged_kernels.size(), expected_size);

  CustomKernelItemHeader header{};
  (void)std::memcpy(&header, success_merged_kernels.data() + old_size, sizeof(CustomKernelItemHeader));
  EXPECT_EQ(header.magic, kCustomKernelItemMagic);
  EXPECT_EQ(header.name_len, strlen(kSerializeSuccessType));
  EXPECT_EQ(header.bin_len, kPortableKernelBin.size());
}

TEST_F(TestModelCustomKernelsHelper, save_custom_kernels_partition_skips_when_merged_kernels_empty_after_loop) {
  RegisterCustomOpCreatorForSt(kSaveEmptyRootType, []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<PortableOpForSerializeEmpty>();
  });
  RegisterCustomOpCreatorForSt(kSaveEmptySubType, []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<PortableOpForSerializeEmpty>();
  });

  const auto ge_root_model = CreateRootModelForCustomKernels(kSaveEmptyRootType, kSaveEmptySubType, false, false);
  ASSERT_NE(ge_root_model, nullptr);

  auto om_file_save_helper = std::make_shared<OmFileSaveHelper>();
  TestableModelHelper model_helper;
  EXPECT_EQ(model_helper.SaveCustomKernelsPartition(om_file_save_helper, ge_root_model), SUCCESS);
}

TEST_F(TestModelCustomKernelsHelper, save_custom_kernels_partition_success_with_non_empty_used_custom_op_types) {
  RegisterCustomOpCreatorForSt(kSaveSuccessRootType, []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<PortableOpForSerializeSuccess>();
  });
  RegisterCustomOpCreatorForSt(kSaveSuccessSubType, []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<PortableOpForSerializeSuccess>();
  });

  const auto ge_root_model = CreateRootModelForCustomKernels(kSaveSuccessRootType, kSaveSuccessSubType, false, false);
  ASSERT_NE(ge_root_model, nullptr);

  auto om_file_save_helper = std::make_shared<OmFileSaveHelper>();
  TestableModelHelper model_helper;
  EXPECT_EQ(model_helper.SaveCustomKernelsPartition(om_file_save_helper, ge_root_model), SUCCESS);
}

TEST_F(TestModelCustomKernelsHelper, load_custom_kernels_returns_success_when_partition_not_found) {
  TestableModelHelper model_helper;
  OmFileLoadHelper load_helper;
  load_helper.is_inited_ = true;
  load_helper.model_contexts_.emplace_back(OmFileContext{});
  EXPECT_EQ(model_helper.LoadCustomKernels(load_helper), SUCCESS);
}

TEST_F(TestModelCustomKernelsHelper, load_custom_kernels_loads_non_empty_partition_successfully) {
  RegisterCustomOpCreatorForSt(kLoadSuccessType, []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<PortableOpForDeserializeRecord>();
  });

  const std::vector<uint8_t> serialized_bin = {0x66U, 0x77U};
  const auto payload = BuildCustomKernelPartitionPayload(kLoadSuccessType, serialized_bin);

  OmFileLoadHelper load_helper;
  load_helper.is_inited_ = true;
  OmFileContext context;
  ModelPartition custom_partition;
  custom_partition.type = ModelPartitionType::CUSTOM_KERNELS;
  custom_partition.data = payload.data();
  custom_partition.size = payload.size();
  context.partition_datas_.push_back(custom_partition);
  load_helper.model_contexts_.push_back(context);

  g_deserialize_called_count = 0U;
  g_last_deserialize_bin_size = 0U;
  TestableModelHelper model_helper;
  EXPECT_EQ(model_helper.LoadCustomKernels(load_helper), SUCCESS);
  EXPECT_EQ(g_deserialize_called_count, 1U);
  EXPECT_EQ(g_last_deserialize_bin_size, serialized_bin.size());
}
}  // namespace ge
