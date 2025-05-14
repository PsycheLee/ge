#ifndef __AUTOFUSE_API_CALL_FACTORY_H__
#define __AUTOFUSE_API_CALL_FACTORY_H__

#include <string>
#include <memory>
#include <functional>
#include <map>
#include <mutex>
#include "../codegen_kernel.h"

namespace codegen {
using ApiCallCreatorFun = std::function<ApiCall*(const ascir::NodeView&)>;

class ApiCallFactory {
 public:
  static ApiCallFactory &Instance() {
    static ApiCallFactory instance;
    return instance;
  }

  ApiCall* Create(const ascir::NodeView& node) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto &node_type = node->GetType();
    const auto iter = creator_map_.find(node_type);
    if (iter == creator_map_.end()) {
      GELOGW("Cannot find node type %s in inner map.", node_type.c_str());
      return nullptr;
    }
    return iter->second(node);
  }

  ApiCallFactory(const ApiCallFactory&) = delete;
  ApiCallFactory& operator=(const ApiCallFactory&) = delete;

  class Registerar {
   public:
    Registerar(const std::string type, const ApiCallCreatorFun &func) noexcept {
      ApiCallFactory::Instance().RegisterCreator(type, func);
    }

    ~Registerar() = default;
  };

 private:
  friend class ApiCallRegistryStub;  // for test
  ApiCallFactory() = default;

  ~ApiCallFactory() = default;
  void RegisterCreator(const std::string type, const ApiCallCreatorFun &func) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto iter = creator_map_.find(type);
    if (iter != creator_map_.end()) {
      GELOGD("ApiCallFactory::RegisterCreator: %s creator already exist", type);
      return;
    }
    creator_map_[type] = func;
  }

  std::map<std::string, ApiCallCreatorFun> creator_map_;
  std::mutex mutex_;
};

#define REGISTER_API_CALL_INFO(type, clazz, api_name)                          \
    ApiCallCreatorFun creator_##api_name = [](const ascir::NodeView& node){    \
        return new clazz(node);};                                              \
    ApiCallFactory::Registerar g_Api_call_Creator_##api_name(type, creator_##api_name)
}

#endif // __AUTOFUSE_API_CALL_FACTORY_H__