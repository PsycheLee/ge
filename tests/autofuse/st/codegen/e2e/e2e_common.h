#include "schedule_result.h"
#include "ascend_ir.h"

void InitScheduleResultsByImplGraphs(const std::vector<ge::AscGraph>& impl_graphs,
  std::vector<ascir::ScheduleResult>& schedule_results) {
  for (auto node : impl_graphs[0].GetAllNodes()) {
    if (node->GetType() == "Data") {
      schedule_results[0].input_nodes.emplace_back(node);
    } else if (node->GetType() == "Output") {
      schedule_results[0].output_nodes.emplace_back(node);
    } else if (node->GetType() == "Workspace") {
      schedule_results[0].workspace_nodes.emplace_back(node);
    }
  }
  schedule_results[0].schedule_groups.emplace_back(ascir::ScheduleGroup{impl_graphs});
}
