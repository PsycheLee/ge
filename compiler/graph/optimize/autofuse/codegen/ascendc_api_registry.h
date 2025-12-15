#ifndef CODEGEN_ASCENDC_API_REGISTRY_H
#define CODEGEN_ASCENDC_API_REGISTRY_H

#include <string>
#include <unordered_map>
#include <functional>

namespace codegen {
class AscendCApiRegistry {
 public:
  static AscendCApiRegistry &GetInstance();

  const std::string &GetFileContent(const std::string &api_name);

  void RegisterApi(const std::unordered_map<std::string, std::string> &api_to_file_content);

 private:
  AscendCApiRegistry() = default;
  ~AscendCApiRegistry() = default;
  std::unordered_map<std::string, std::string> api_to_file_content_;
};
}  // namespace codegen

#endif  // CODEGEN_ASCENDC_API_REGISTRY_H
