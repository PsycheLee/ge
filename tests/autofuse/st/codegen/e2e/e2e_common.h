#include "schedule_result.h"
#include "ascendc_ir.h"

void InitScheduleResultsByImplGraphs(const std::vector<ge::AscGraph> &impl_graphs,
                                     std::vector<ascir::ScheduleResult> &schedule_results) {
  for (auto node : impl_graphs[0].GetAllNodes()) {
    if (node->GetType() == "Data") {
      int64_t index = -1;
      if (node->attr.ir_attr->GetAttrValue("index", index) == ge::GRAPH_FAILED) {
        auto &attr = reinterpret_cast<ge::AscDataIrAttrDef &>(*node->attr.ir_attr);
        attr.SetIndex(static_cast<int64_t>(schedule_results[0].input_nodes.size()));
      }
      for (auto& schedule_result: schedule_results) {
        schedule_result.input_nodes.emplace_back(node);
      }
    } else if (node->GetType() == "Output") {
      int64_t index = -1;
      if (node->attr.ir_attr->GetAttrValue("index", index) == ge::GRAPH_FAILED) {
        auto &attr = reinterpret_cast<ge::AscDataIrAttrDef &>(*node->attr.ir_attr);
        attr.SetIndex(static_cast<int64_t>(schedule_results[0].output_nodes.size()));
      }
      for (auto& schedule_result: schedule_results) {
        schedule_result.output_nodes.emplace_back(node);
      }
    } else if (node->GetType() == "Workspace") {
      for (auto& schedule_result: schedule_results) {
        schedule_result.workspace_nodes.emplace_back(node);
      }
    }
  }
  for (auto& schedule_result: schedule_results) {
    schedule_result.schedule_groups.emplace_back(ascir::ScheduleGroup{impl_graphs});
  }
}

void AssignDefaultIoIndex(ge::AscGraph &graph) {
  int32_t data_index = 0;
  int32_t output_index = 0;
  for (const auto &node : graph.GetAllNodes()) {
    if (node->GetType() == "Data") {
      auto &attr = reinterpret_cast<ge::AscDataIrAttrDef &>(*node->attr.ir_attr);
      attr.SetIndex(data_index++);
    } else if (node->GetType() == "Output") {
      node->attr.ir_attr = ge::AscDataIrAttrDef().Clone();
      auto &attr = reinterpret_cast<ge::AscDataIrAttrDef &>(*node->attr.ir_attr);
      attr.SetIndex(output_index++);
    } else {
    }
  }
}

std::string OptilingStub() {
  std::stringstream ss;

  std::string sym_func = R"(
namespace {
#define Max(a, b) ((a) > (b) ? (a) : (b))
#define Min(a, b) ((a) < (b) ? (a) : (b))
#define Pow(a, b) (std::pow(a, b))
#define Exp(a) (std::exp(a))
#define Log(a) (std::log(a))
#define Sqrt(a) (std::sqrt(a))
#define Ceiling(a) (std::ceil(a))
#define Floor(a) (std::floor(a))
#define Abs(a) (std::abs(a))
#define Rational(a, b) (static_cast<double>(a) / static_cast<double>(b))
}
  )";
  ss << sym_func << std::endl;
  ss << "namespace optiling {" << std::endl;
  ss << "static bool GetTiling(AutofuseTilingData &tiling_data, int32_t tilingCaseId) {" << std::endl;
  ss << "  (void)tilingCaseId;" << std::endl;
  ss << "  return true;" << std::endl;
  ss << "}" << std::endl;
  ss << "}";

  return ss.str();
}