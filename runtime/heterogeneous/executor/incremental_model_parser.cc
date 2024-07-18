/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "incremental_model_parser.h"
#include "framework/common/helper/model_helper.h"
#include "graph/utils/graph_utils.h"
#include "common/proto_util.h"
#include "proto/task.pb.h"
#include "common/host_resource_center/host_resource_center.h"
#include "common/host_resource_center/host_resource_serializer.h"

namespace ge {
namespace {
constexpr uint64_t kBlockSize = 1024U * 1024U * 10U;
constexpr uint32_t kMaxIncreasePartitionNum = 2U;
}

IncrementalModelParser::IncrementalModelParser(uint64_t model_size) : model_size_(model_size) {}

Status IncrementalModelParser::Init(const void *buffer, size_t size) {
  if (root_model_ != nullptr) {
    GELOGE(FAILED, "repeat init");
    return FAILED;
  }

  // parse header
  GE_CHECK_GE(size, sizeof(ModelFileHeader));
  root_model_ = MakeShared<GeRootModel>();
  GE_CHECK_NOTNULL(root_model_);
  file_header_ = MakeUnique<ModelFileHeader>(*reinterpret_cast<const ModelFileHeader *>(buffer));
  GE_CHECK_NOTNULL(file_header_);
  GELOGD("[Parse][Header] model version = %u, model_length = %lu, length = %u",
         file_header_->version, file_header_->model_length, file_header_->length);
  if (file_header_->version >= ge::MODEL_VERSION) {
    num_models_ = file_header_->model_num;
    GELOGD("number of submodels = %u", num_models_);
  }
  uint64_t length =
      (file_header_->model_length == 0UL) ? static_cast<uint64_t>(file_header_->length) : file_header_->model_length;
  if (length != model_size_ - sizeof(ModelFileHeader)) {
    GELOGE(FAILED,
           "file_header_->(model_)length = %lu, model_size = %lu, sizeof(ModelFileHeader) = %zu",
           length,
           model_size_,
           sizeof(ModelFileHeader));
    return FAILED;
  }

  return SUCCESS;
}

Status IncrementalModelParser::ParsePartitionTable() {
  size_t info_size =
    (file_header_->model_length == 0UL) ? sizeof(TinyModelPartitionMemInfo) : sizeof(ModelPartitionMemInfo);
  GE_CHK_BOOL_RET_STATUS(current_parse_state_.partition_size >= info_size, FAILED,
                         "Check buffer size[%lu] failed, must >= %zu.",
                         current_parse_state_.partition_size, info_size);
  if (file_header_->model_length == 0UL) {
    auto *const tiny_partitions = reinterpret_cast<TinyModelPartitionMemInfo *>(current_parse_state_.buf);
    for (uint32_t i = 0U; i < num_partitions_; ++i) {
      ModelPartitionDesc partition{};
      partition.size = tiny_partitions[i].mem_size;
      partition.type = ToParsePartitionType(tiny_partitions[i].type);
      partition_descs_.emplace_back(partition);
      GELOGD("Partition[%u], type:%d, size:%lu", i, static_cast<int32_t>(partition.type), partition.size);
    }
  } else {
    auto *const partitions = reinterpret_cast<ModelPartitionMemInfo *>(current_parse_state_.buf);
    for (uint32_t i = 0U; i < num_partitions_; ++i) {
      ModelPartitionDesc partition{};
      partition.size = partitions[i].mem_size;
      partition.type = ToParsePartitionType(partitions[i].type);
      partition_descs_.emplace_back(partition);
      GELOGD("Partition[%u], type:%d, size:%lu", i, static_cast<int32_t>(partition.type), partition.size);
    }
  }
  
  return SUCCESS;
}

Status IncrementalModelParser::CheckParams(uint64_t offset, const void *model_buffer, uint64_t buffer_size) const {
  (void) buffer_size;
  GE_CHECK_NOTNULL(model_buffer);
  if (completed_) {
    GELOGE(FAILED, "Already completed");
    return FAILED;
  }

  if (offset != expected_offset_) {
    GELOGE(PARAM_INVALID, "[Check][Offset] failed, expected = %lu, actual = %lu", expected_offset_, offset);
    return PARAM_INVALID;
  }

  return SUCCESS;
}

Status IncrementalModelParser::ParseModel(const std::string &model_path) {
  GE_CHK_BOOL_RET_STATUS(!model_path.empty(), PARAM_INVALID, "model path is empty");
  auto input_stream = MakeUnique<std::ifstream>(model_path, std::ios::in | std::ios::binary);
  GE_CHECK_NOTNULL(input_stream);
  if (input_stream->fail()) {
    GELOGE(FAILED, "Failed to open [%s] for reading", model_path.c_str());
    return FAILED;
  }
  input_stream->seekg(0, std::ios_base::end);
  model_size_ = static_cast<uint64_t>(input_stream->tellg());

  input_stream->seekg(0, std::ios_base::beg);
  uint64_t remaining_size = model_size_;
  uint64_t offset = 0;
  std::vector<char_t> buffer(kBlockSize);
  while (remaining_size > 0) {
    uint64_t size_to_read = std::min(kBlockSize, remaining_size);
    remaining_size -= size_to_read;
    input_stream->read(buffer.data(), static_cast<std::streamsize>(size_to_read));
    GE_CHK_BOOL_RET_STATUS(!input_stream->fail(), FAILED, "Failed to read from file");
    GE_CHK_STATUS_RET_NOLOG(ParseAndDeserialize(offset, buffer.data(), size_to_read));
    offset += size_to_read;
  }
  return SUCCESS;
}

Status IncrementalModelParser::ParseAndDeserialize(uint64_t offset, const void *model_buffer, uint64_t buffer_size) {
  GE_CHK_STATUS_RET_NOLOG(CheckParams(offset, model_buffer, buffer_size));
  expected_offset_ += buffer_size;
  GELOGD("[Recv][ModelData] offset = %lu, size = %lu, progress: %lu/%lu",
         offset,
         buffer_size,
         expected_offset_,
         model_size_);
  BufferReader reader(model_buffer, buffer_size);
  if (offset == 0) {
    GE_CHK_STATUS_RET(Init(model_buffer, buffer_size), "Failed to init parser");
    reader.AdvanceBy(sizeof(ModelFileHeader));
    GE_CHK_STATUS_RET(ResetParseState(), "Failed to reset parse state");
  }

  while (true) {
    auto remaining_size = reader.GetSize();
    auto need_by_current_partition = current_parse_state_.partition_size - current_parse_state_.current_offset;
    GELOGD("[Parse][Model] current partition need additional %lu bytes, incoming size = %lu",
           need_by_current_partition, remaining_size);

    if (remaining_size < need_by_current_partition) {
      GE_CHK_STATUS_RET_NOLOG(reader.DrainTo(current_parse_state_, remaining_size));
      return SUCCESS;
    }

    GE_CHK_STATUS_RET_NOLOG(reader.DrainTo(current_parse_state_, need_by_current_partition));
    GE_CHK_STATUS_RET(ParseCurrentPartition());
    if (current_parse_state_.index == partition_descs_.size() - 1U) {
      bool has_next = false;
      GE_CHK_STATUS_RET(OnSubmodelParsed(has_next));
      if (has_next) {
        continue;
      }

      // all partitions were parsed
      if ((expected_offset_ != model_size_) || (!reader.IsEmpty())) {
        GELOGE(FAILED, "[Parse][Model] failed, not all model_data was consumed, received_size = %lu, "
                       "model_size = %lu, buffer_remaining_size = %lu",
               expected_offset_, model_size_, reader.GetSize());
        return FAILED;
      }

      GELOGD("[Parse][Model] success");
      completed_ = true;
      return SUCCESS;
    }
    GE_CHK_STATUS_RET(SetCurrentPartition(current_parse_state_.index + 1),
                      "Failed to advance to next partition");
  }
}

Status IncrementalModelParser::OnSubmodelParsed(bool &has_next) {
  GELOGI("Parsed model num = %zu, all model num = %u",
         root_model_->GetSubgraphInstanceNameToModel().size(),
         num_models_);
  root_model_->SetSubgraphInstanceNameToModel(model_->GetName(), model_);
  // first submodel is root_model
  if (root_model_->GetSubgraphInstanceNameToModel().size() == 1U) {
    GE_CHECK_NOTNULL(model_->GetGraph());
    GE_ASSERT_SUCCESS(root_model_->Initialize(model_->GetGraph()));
    root_model_->SetModelName(model_->GetGraph()->GetName());
    GELOGD("Set model name success, model_name is %s", model_->GetGraph()->GetName().c_str());
    GE_ASSERT_SUCCESS(HostResourceSerializer::RecoverOpRunInfoToExtAttrs(*root_model_->GetHostResourceCenterPtr(),
                                                                         model_->GetGraph()),
                      "Recover op_run_info to exe attr failed.");
  }
  if (root_model_->GetSubgraphInstanceNameToModel().size() < num_models_) {
    // more submodel to parse
    GE_CHK_STATUS_RET(ResetParseState(), "Failed to reset parse state");
    has_next = true;
  } else {
    has_next = false;
  }
  return SUCCESS;
}

Status IncrementalModelParser::SetCurrentPartition(size_t index) {
  const auto &partition_desc = partition_descs_[index];
  current_parse_state_.current_offset = 0U;
  current_parse_state_.partition_size = partition_desc.size;
  current_parse_state_.type = partition_desc.type;
  current_parse_state_.index = index;
  if (current_parse_state_.partition_size > 0) {
    if (current_parse_state_.type == ParsePartitionType::kWeightData) {
      model_->SetWeight(Buffer(current_parse_state_.partition_size));
      current_parse_state_.buf = model_->GetWeightData();
    } else {
      current_parse_state_.recv_buffer.reset(new(std::nothrow)uint8_t[current_parse_state_.partition_size]);
      current_parse_state_.buf = current_parse_state_.recv_buffer.get();
    }
    GE_CHECK_NOTNULL(current_parse_state_.buf);
  } else {
    current_parse_state_.buf = nullptr;
  }
  GELOGD("[Set][CurrentPartition] Set working partition, index = %zu, type = %d",
         index, static_cast<int32_t>(current_parse_state_.type));
  return SUCCESS;
}

Status IncrementalModelParser::ResetParseState() {
  partition_descs_.clear();
  ModelPartitionDesc partition{};
  partition.size = (file_header_->model_length == 0UL) ? sizeof(TinyModelPartitionTable) : sizeof(ModelPartitionTable);
  partition.type = ParsePartitionType::kPartitionTableHeader;
  partition_descs_.emplace_back(partition);
  GE_CHK_STATUS_RET(SetCurrentPartition(0), "Failed to set current partition");
  model_ = MakeShared<GeModel>();
  GE_CHECK_NOTNULL(model_);
  return SUCCESS;
}

bool IncrementalModelParser::IsPartitionTableNumValid(uint32_t partition_num,
                                                      uint32_t increase_partition_num) const {
  const uint32_t optional_num = 2U;
  if ((partition_num != (PARTITION_SIZE + increase_partition_num)) &&
      (partition_num != (PARTITION_SIZE - 1U + increase_partition_num)) &&
      (partition_num != (PARTITION_SIZE - optional_num + increase_partition_num)) &&
      (partition_num != (1U + increase_partition_num))) {
      GELOGW("Invalid partition_table->num:%u", partition_num);
      return false;
  }
  return true;
}

Status IncrementalModelParser::ParsePartitionTableNum() {
  size_t table_size = 0U;
  uint64_t partition_size = 0UL;
  if (file_header_->model_length == 0UL) {
    table_size = sizeof(TinyModelPartitionTable);
    const auto *tiny_partition_table = reinterpret_cast<const TinyModelPartitionTable*>(current_parse_state_.buf);
    num_partitions_ = tiny_partition_table->num;
    partition_size = SizeOfTinyModelPartitionTable(*tiny_partition_table) - sizeof(TinyModelPartitionTable);
  } else {
    table_size = sizeof(ModelPartitionTable);
    const auto *partition_table = reinterpret_cast<const ModelPartitionTable *>(current_parse_state_.buf);
    num_partitions_ = partition_table->num;
    partition_size = SizeOfModelPartitionTable(*partition_table) - sizeof(ModelPartitionTable);
  }
  GE_CHK_BOOL_RET_STATUS(current_parse_state_.partition_size >= table_size, FAILED,
                         "Check buffer size[%lu] failed, must >= %zu.",
                         current_parse_state_.partition_size, table_size);
  
  ModelPartitionDesc partition{};
  partition.size = partition_size;
  partition.type = ParsePartitionType::kPartitionTable;
  partition_descs_.emplace_back(partition);

  bool is_partition_num_valid = false;
  for (uint32_t i = 0U; i <= kMaxIncreasePartitionNum; ++i) {
    if (IsPartitionTableNumValid(num_partitions_, i)) {
      is_partition_num_valid = true;
      break;
    }
  }
  if (!is_partition_num_valid) {
    GELOGE(PARAM_INVALID, "Invalid partition_table->num:%u", num_partitions_);
    return PARAM_INVALID;
  }

  GELOGD("Partition num = %u, size = %lu", num_partitions_, partition.size);
  return SUCCESS;
}

Status IncrementalModelParser::ParseCurrentPartition() {
  uint8_t *buf = current_parse_state_.buf;
  size_t size = current_parse_state_.partition_size;
  Status ret = SUCCESS;
  switch (current_parse_state_.type) {
    case ParsePartitionType::kPartitionTableHeader: {
      ret = ParsePartitionTableNum();
      break;
    }
    case ParsePartitionType::kPartitionTable: {
      ret = ParsePartitionTable();
      break;
    }
    case ParsePartitionType::kModelDef: {
      ge::Model model;
      GE_CHK_STATUS_RET(Model::Load(buf, size, model), "[Load][ModelDef] failed");
      GE_CHK_STATUS_RET(ModelHelper::SetModelToGeModel(model_, nullptr, model));
      GELOGD("[Load][ModelDef] success");
      break;
    }
    case ParsePartitionType::kWeightData: {
      GELOGD("[Load][Weight] success");  // need do nothing
      break;
    }
    case ParsePartitionType::kTaskInfo: {
      auto model_task_def = MakeShared<domi::ModelTaskDef>();
      GE_CHECK_NOTNULL(model_task_def);
      if (ReadProtoFromArray(buf, static_cast<int32_t>(size), model_task_def.get())) {
        model_->SetModelTaskDef(model_task_def);
        GELOGD("[Load][TaskInfo] success");
      } else {
        ret = FAILED;
        GELOGE(FAILED, "[Load][TaskInfo] failed");
      }
      break;
    }
    case ParsePartitionType::kTbeKernels: {
      TBEKernelStore tbe_kernel_store;
      if (tbe_kernel_store.Load(buf, size)) {
        model_->SetTBEKernelStore(tbe_kernel_store);
        GELOGD("[Load][TBEKernels] success");
      } else {
        ret = FAILED;
        GELOGE(FAILED, "[Load][TBEKernels] failed");
      }
      break;
    }
    case ParsePartitionType::kCustAiCpuKernels: {
      CustAICPUKernelStore aicpu_kernel_store;
      if (aicpu_kernel_store.Load(buf, size)) {
        model_->SetCustAICPUKernelStore(aicpu_kernel_store);
        GELOGD("[Load][CustomAiCpuKernels] success");
      } else {
        ret = FAILED;
        GELOGE(FAILED, "[Load][CustomAiCpuKernels] failed");
      }
      break;
    }
    case ParsePartitionType::kModelInOutInfo: {
      GELOGD("[Load][ModelInOutInfo] success");  // need do nothing
      break;
    }
    case ParsePartitionType::kTilingData: {
      GE_ASSERT_NOTNULL(root_model_);
      GE_ASSERT_NOTNULL(root_model_->GetHostResourceCenterPtr());
      GE_ASSERT_SUCCESS(
          HostResourceSerializer::DeSerializeTilingData(*root_model_->GetHostResourceCenterPtr(), buf, size),
          "Failed to deserialize tiling data.");
      GELOGD("[Load][TilingData] success");
      break;
    }
    default: {
      ret = UNSUPPORTED;
      GELOGE(UNSUPPORTED, "[Load][Partition] failed, unexpected partition type: %d",
             static_cast<int32_t>(current_parse_state_.type));
      break;
    }
  }
  return ret;
}

Status IncrementalModelParser::GetModel(GeRootModelPtr &model) const {
  if (!completed_) {
    GELOGE(FAILED, "Parse not completed, progress: %lu/%lu", expected_offset_, model_size_);
    return FAILED;
  }
  GE_CHECK_NOTNULL(root_model_);
  model = root_model_;
  return SUCCESS;
}

IncrementalModelParser::ParsePartitionType IncrementalModelParser::ToParsePartitionType(ModelPartitionType type) {
  ParsePartitionType ret;
  switch (type) {
    case ModelPartitionType::MODEL_DEF:
      ret = ParsePartitionType::kModelDef;
      break;
    case ModelPartitionType::WEIGHTS_DATA:
      ret = ParsePartitionType::kWeightData;
      break;
    case ModelPartitionType::TASK_INFO:
      ret = ParsePartitionType::kTaskInfo;
      break;
    case ModelPartitionType::TBE_KERNELS:
      ret = ParsePartitionType::kTbeKernels;
      break;
    case ModelPartitionType::CUST_AICPU_KERNELS:
      ret = ParsePartitionType::kCustAiCpuKernels;
      break;
    case ModelPartitionType::MODEL_INOUT_INFO:
      ret = ParsePartitionType::kModelInOutInfo;
      break;
    case ModelPartitionType::TILING_DATA:
      ret = ParsePartitionType::kTilingData;
      break;
    default:
      ret = ParsePartitionType::kInvalid;
      break;
  }
  return ret;
}

Status IncrementalModelParser::BufferReader::DrainTo(IncrementalModelParser::PartitionParseState &state,
                                                     uint64_t size) {
  GE_CHECK_LE(size, size_);
  void *dst_buffer = state.buf + state.current_offset;
  // dst_size can not be 0
  if (size > 0U) {
    if (memcpy_s(dst_buffer, size, buffer_, size) != EOK) {
      GELOGE(FAILED, "[Copy][Buffer] failed");
      return FAILED;
    }
    state.current_offset += size;
    AdvanceBy(size);
  }
  return SUCCESS;
}

void IncrementalModelParser::BufferReader::AdvanceBy(uint64_t delta) {
  // checked by invoker
  buffer_ += delta;
  size_ -= delta;
}
}  // namespace ge
