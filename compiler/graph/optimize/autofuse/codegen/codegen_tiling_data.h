#ifndef __CODEGEN_TILING_DATA_H__
#define __CODEGEN_TILING_DATA_H__

#include <string>

#include "ascir.h"
#include "schedule_result.h"
namespace codegen {

class TilingData {
 public:
  explicit TilingData(const std::string &kernel, const std::string &name_class = "TilingData");
  std::string Generate(const std::vector<ascir::ScheduleResult> &schedule_results);

 protected:
  std::string class_name;
  std::string kernel_name;

  static std::string transposeApiTilingData;
  static std::string macros_and_includes;

  static std::string common_tiling_filed;

  std::string ClassBegin(const std::string& begin_kernel_name, const std::string& begin_class_name) const;
  std::string DataFieldDefine(ascir::SizeVar &size) const;
  std::string StructDataFiledDefine(const std::string& type_name, const std::string& filed_name) const;
  std::string ClassEnd() const;
  std::string ClassRegister();
  void ProcessSingleGroup(const ascir::ScheduleGroup &schedule_group, std::stringstream &ss);
  void ProcessMultiGroup(uint64_t pos, const std::vector<ascir::ScheduleGroup> &schedule_groups, std::stringstream &ss1,
                         std::stringstream &ss2);
  void AddApiTilingData(const ge::AscGraph &graph, std::stringstream &ss, uint32_t tiling_case_id);
};
};  // namespace codegen

#endif
