/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "macro_utils/dt_public_scope.h"
#include "common/plugin/op_tiling_manager.h"
#include "common/plugin/plugin_manager.h"
#include "common/plugin/tbe_plugin_manager.h"
#include "common/plugin/runtime_plugin_loader.h"
#include "common/plugin/opp_so_manager.h"
#include "register/op_impl_space_registry.h"
#include "faker/space_registry_faker.h"
#include "common/path_utils.h"

using namespace testing;
using namespace std;

namespace ge {
namespace {
const char *const kEnvName = "ASCEND_OPP_PATH";
const string kInner = "built-in";
const string kx86OpsProtoPath = "/op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64/";

void SetRt2OpImplSo(std::set<std::string> &temp_paths, bool flag = true) {
  std::string opp_path = "./";
  mmSetEnv(kEnvName, opp_path.c_str(), 1);

  std::string path = "./../opp";
  temp_paths.insert(path);
  system(("mkdir -p " + path).c_str());
  path += "/scene.info";
  system(("touch " + path).c_str());
  system(("echo 'os=linux' > " + path).c_str());
  system(("echo 'arch=x86_64' >> " + path).c_str());

  std::string path1 = "./../../opp";
  temp_paths.insert(path1);
  system(("mkdir -p " + path1).c_str());
  path1 += "/scene.info";
  system(("touch " + path1).c_str());
  system(("echo 'os=linux' > " + path1).c_str());
  system(("echo 'arch=x86_64' >> " + path1).c_str());

  system("pwd");
  system(("realpath " + path).c_str());
  system(("realpath " + path1).c_str());

  std::string path_vendors = opp_path + "vendors";
  temp_paths.insert(path_vendors);
  std::string path_config = path_vendors + "/config.ini";
  system(("mkdir -p " + path_vendors).c_str());
  system(("echo 'load_priority=customize' > " + path_config).c_str());

  std::string opmaster_rt2_path = opp_path + kInner + kx86OpsProtoPath;
  temp_paths.insert(opp_path + kInner);
  std::string command = "mkdir -p " + opmaster_rt2_path;
  system(command.c_str());
  GELOGD("command: %s", command.c_str());
  system(("realpath " + opmaster_rt2_path).c_str());
  if (flag) {
    opmaster_rt2_path += "libopmaster_success_rt2.0.so";
    command = "touch " + opmaster_rt2_path;
    GELOGD("command: %s", command.c_str());
    system(("realpath " + opmaster_rt2_path).c_str());
    system(command.c_str());
  } else {
    opmaster_rt2_path += "libopmaster_error_rt2.0.so";
    command = "touch " + opmaster_rt2_path;
    GELOGD("command: %s", command.c_str());
    system(("realpath " + opmaster_rt2_path).c_str());
    system(command.c_str());
  }
}

void RemoveTempPaths(const std::set<std::string> &temp_paths) {
  for (const auto &path : temp_paths) {
    system(("rm -rf " + path).c_str());
  }
}
} // namespace

class OppSoManagerUT : public testing::Test {};

TEST_F(OppSoManagerUT, LoadOppSo_fail) {
  std::set<std::string> temp_paths;
  SetRt2OpImplSo(temp_paths, false);
  OppSoManager::GetInstance().LoadOppPackage();

  auto space_registry = gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry();
  EXPECT_EQ(space_registry, nullptr);
  RemoveTempPaths(temp_paths);
}

TEST_F(OppSoManagerUT, LoadOppSo) {
  std::set<std::string> temp_paths;
  SetRt2OpImplSo(temp_paths);
  OppSoManager::GetInstance().LoadOppPackage();

  auto space_registry = gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry();
  EXPECT_NE(space_registry, nullptr);
  RemoveTempPaths(temp_paths);
}

TEST_F(OppSoManagerUT, LoadSplitAndUpgradedOppSo_suc) {
  std::vector<std::string> paths;
  gert::CreateBuiltInSplitAndUpgradedSo(paths);
  OppSoManager::GetInstance().LoadOppPackage();
  auto space_registry = gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry();
  EXPECT_NE(space_registry, nullptr);
  space_registry = gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry(OppImplVersion::kOppKernel);
  EXPECT_EQ(space_registry, nullptr);
  for (const auto &path : paths) {
   ge::PathUtils::RemoveDirectories(path);
  }
}
}  // namespace ge
