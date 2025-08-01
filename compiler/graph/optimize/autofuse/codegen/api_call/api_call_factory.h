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

  ApiCall *CreateV2(const std::string &class_name, const std::string &api_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto iter = creator_map_v2_.find(class_name);
    if (iter == creator_map_v2_.end()) {
      GELOGW("Cannot find node type %s in inner map.", class_name.c_str());
      return nullptr;
    }
    auto &func = creator_map_v2_[class_name];
    return func(api_name);
  }

  ApiCallFactory(const ApiCallFactory&) = delete;
  ApiCallFactory& operator=(const ApiCallFactory&) = delete;

  class Registerar {
  public:
    Registerar(const std::string type, const ApiCallCreatorFun &func, const string &api_call_name) noexcept {
      ApiCallFactory::Instance().RegisterCreator(type, func, api_call_name);
    }
    Registerar(const std::string class_name, const ApiCallCreatorFun &func) noexcept {
      ApiCallFactory::Instance().RegisterCreatorV2(class_name, func);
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

  void RegisterCreatorV2(const std::string class_name, const ApiCallCreatorFun &func) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto iter = creator_map_v2_.find(class_name);
    if (iter != creator_map_v2_.end()) {
      GELOGD("ApiCallFactory::RegisterCreator: %s creator already exist", class_name.c_str());
      return;
    }
    creator_map_v2_[class_name] = func;
  }

  std::map<std::string, std::tuple<ApiCallCreatorFun, std::string>> creator_map_;
  std::map<std::string, ApiCallCreatorFun> creator_map_v2_;
  std::mutex mutex_;
  std::string api_call_name_;
};
// todo::这个注册宏, 后面走线删除
#define REGISTER_API_CALL_INFO(type, clazz, api_name)                                         \
  ApiCallCreatorFun creator_##type = [](const std::string &name) { return new clazz(name); }; \
  ApiCallFactory::Registerar g_Api_call_Creator_##type(#type, creator_##type, #api_name)

// todo:: 各api call类后期切换到这个注册宏
#define REGISTER_API_CALL(clazz)                                                                  \
  ApiCallCreatorFun creator_v2_##clazz = [](const std::string &name) { return new clazz(name); }; \
  ApiCallFactory::Registerar g_Api_call_Creator_v2_##clazz(#clazz, creator_v2_##clazz)

// 注册工具：模板类，用于自动注册ApiCall的子类（包括基类自身）


// 修正后的注册模板类
template <typename T>
class ApiCallRegister {
public:
    // 构造函数：自动注册类
    explicit ApiCallRegister(const std::string& className) {
        // 正确用法：使用模板参数T创建对象，而非字符串className
        ApiCallCreatorFun creator = [](const std::string& name) { 
            return new T(name);  // 直接使用模板类型T
        };
        ApiCallFactory::Registerar(className, creator);
    }
};



}  // namespace codegen
#endif // __AUTOFUSE_API_CALL_FACTORY_H__