#ifndef __AUTOFUSE_API_CALL_FACTORY_H__
#define __AUTOFUSE_API_CALL_FACTORY_H__

#include <string>
#include <memory>
#include <functional>
#include <map>
#include <mutex>
#include <tuple>
#include "../codegen_kernel.h"

namespace codegen {
using ApiCallCreatorFun = std::function<ApiCall*(const std::string&)>;

class ApiCallFactory {
public:
  static ApiCallFactory &Instance() {
    static ApiCallFactory instance;
    return instance;
  }

  ApiCall* Create(const std::string& node_type) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto iter = creator_map_.find(node_type);
    if (iter == creator_map_.end()) {
      GELOGW("Cannot find node type %s in inner map.", node_type.c_str());
      return nullptr;
    }
    auto& func = std::get<0>(creator_map_[node_type]);
    string& api_name = std::get<1>(creator_map_[node_type]);
    return func(api_name);
  }

  ApiCallFactory(const ApiCallFactory&) = delete;
  ApiCallFactory& operator=(const ApiCallFactory&) = delete;

  class Registerar {
  public:
    Registerar(const std::string type, const ApiCallCreatorFun &func, const string &api_call_name) noexcept {
      ApiCallFactory::Instance().RegisterCreator(type, func, api_call_name);
    }

    ~Registerar() = default;
  };

private:
  friend class ApiCallRegistryStub;  // for test
  ApiCallFactory() = default;

  ~ApiCallFactory() = default;
  void RegisterCreator(const std::string type, const ApiCallCreatorFun &func, const string &api_call_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto iter = creator_map_.find(type);
    if (iter != creator_map_.end()) {
      GELOGD("ApiCallFactory::RegisterCreator: %s creator already exist", type.c_str());
      return;
    }
    std::tuple<ApiCallCreatorFun, std::string> func_info = std::make_tuple(func, api_call_name);
    creator_map_[type] = func_info;
  }

  std::map<std::string, std::tuple<ApiCallCreatorFun, std::string>> creator_map_;
  std::mutex mutex_;
  std::string api_call_name_;
};

#define REGISTER_API_CALL_INFO(type, clazz, api_name)                          \
    ApiCallCreatorFun creator_##type = []( const std::string& name){           \
      return new clazz(name);};                                                \
    ApiCallFactory::Registerar g_Api_call_Creator_##type(#type, creator_##type, #api_name)
}

#endif // __AUTOFUSE_API_CALL_FACTORY_H__