#include "register/op_def.h"
#include "op_def_impl.h"
#include "common/ge_common/debug/ge_log.h"

namespace ops {
OpHostCPUDef::OpHostCPUDef() : impl_(new(std::nothrow) OpHostCPUDefImpl) {
    this->Engine("DNN_VM_HOST_CPU")
    .FlagPartial(false)
    .ComputeCost("100")
    .FlagAsync(false)
    .OpKernelLib("HOSTCPUKernel")
    .KernelSo("libcpu_kernels.so")
    .FunctionName("RunCpuKernel")
    .UserDefined(false);
}

OpHostCPUDef::OpHostCPUDef(const OpHostCPUDef &aicpu_config) : impl_(new(std::nothrow) OpHostCPUDefImpl) {
  this->impl_->cfg_keys = aicpu_config.impl_->cfg_keys;
  this->impl_->cfg_info = aicpu_config.impl_->cfg_info;
}

OpHostCPUDef::~OpHostCPUDef() = default;

OpHostCPUDef &OpHostCPUDef::operator=(const OpHostCPUDef &hostcpu_def) {
  if (this != &hostcpu_def) {
    *this->impl_ = *hostcpu_def.impl_;
  }
  return *this;
}

OpHostCPUDef &OpHostCPUDef::ExtendCfgInfo(const char *key, const char *value) {
    this->AddCfgItem(key, value);
    return *this;
}

void OpHostCPUDef::AddCfgItem(const char *key, const char *value) {
  auto it = this->impl_->cfg_info.find(key);
  if (it == this->impl_->cfg_info.cend()) {
    this->impl_->cfg_keys.emplace_back(key);
  } else {
    this->impl_->cfg_info.erase(key);
  }
  this->impl_->cfg_info.emplace(key, value);
}

std::vector<ge::AscendString> &OpHostCPUDef::GetCfgKeys(void) {
  return this->impl_->cfg_keys;
}

std::map<ge::AscendString, ge::AscendString> &OpHostCPUDef::GetCfgInfo(void) {
  return this->impl_->cfg_info;
}

ge::AscendString &OpHostCPUDef::GetConfigValue(const char *key) {
  return this->impl_->cfg_info[key];
}

OpHostCPUDef &OpHostCPUDef::Engine(const char *value) {
    this->AddCfgItem("opInfo.engine", value);
    return *this;
}

OpHostCPUDef &OpHostCPUDef::FlagPartial(bool flag) {
    this->AddCfgItem("opInfo.flagPartial", flag ? "True" : "False");
    return *this;
}

OpHostCPUDef &OpHostCPUDef::ComputeCost(const char *value) {
    this->AddCfgItem("opInfo.computeCost", value);
    return *this;
}

OpHostCPUDef &OpHostCPUDef::FlagAsync(bool flag) {
    this->AddCfgItem("opInfo.flagAsync", flag ? "True" : "False");
    return *this;
}

OpHostCPUDef &OpHostCPUDef::OpKernelLib(const char *value) {
    this->AddCfgItem("opInfo.opKernelLib", value);
    return *this;
}

OpHostCPUDef &OpHostCPUDef::KernelSo(const char *value) {
    this->AddCfgItem("opInfo.kernelSo", value);
    return *this;
}

OpHostCPUDef &OpHostCPUDef::FunctionName(const char *value) {
    this->AddCfgItem("opInfo.functionName", value);
    return *this;
}

OpHostCPUDef &OpHostCPUDef::UserDefined(bool flag) {
    this->AddCfgItem("opInfo.userDefined", flag ? "True" : "False");
    return *this;
}
}