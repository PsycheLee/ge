#ifndef ASCIR_UTILS_HPP
#define ASCIR_UTILS_HPP

#include <string>
#include "ascir.h"
#include "schedule_result.h"

namespace ascir::utils {
/**
 * @brief Dumps the graph to a pbtxt file
 */
void DumpGraph(const ascir::Graph &graph, const std::string &suffix, const uint32_t graph_id = 0U,
               const bool verbose = false);

void DumpComputeGraph(const ge::ComputeGraphPtr &compute_graph, const std::string &suffix);

void DumpImplGraphs(const std::vector<ascir::ImplGraph> &graphs, const std::string &suffix);

void DumpPyCode(const ge::AscGraph &graph);
/**
 * @brief Prints nodes info in graph.
 */
std::string DebugStr(const ascir::Graph &graph, bool verbose = false);

std::string DebugHintGraphStr(const ascir::HintGraph &graph);
std::string DebugImplGraphStr(const ascir::ImplGraph &graph);

void DumpScheduleResult(const ascir::FusedScheduledResult &fused_scheduled_result, const std::string &suffix,
                        uint32_t graph_id = 0U, bool verbose = true);

std::string IdentifierToStr(ascir::Identifier id);

bool UseSmallTailConcatApi(const ge::AscNode &node);
}  // namespace ascir::utils

#endif
