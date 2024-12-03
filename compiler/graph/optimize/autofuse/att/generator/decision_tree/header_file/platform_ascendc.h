/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed unde the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the license is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef ATT_PLATFORM_ASCENDC_H_
#define ATT_PLATFORM_ASCENDC_H_
#include <sstream>
#include <string>

namespace att {
static std::string GetPlatform() {
  std::stringstream ss;
  ss << "/**\n";
  ss << " * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.\n";
  ss << " *\n";
  ss << " * Licensed under the Apache License, Version 2.0 (the \"License\");\n";
  ss << " * you may not use this file except in compliance with the License.\n";
  ss << " * You may obtain a copy of the License at\n";
  ss << " *\n";
  ss << " * http://www.apache.org/licenses/LICENSE-2.0\n";
  ss << " *\n";
  ss << " * Unless required by applicable law or agreed to in writing, software\n";
  ss << " * distributed under the License is distributed on an \"AS IS\" BASIS,\n";
  ss << " * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n";
  ss << " * See the License for the specific language governing permissions and\n";
  ss << " * limitations under the License.\n";
  ss << " */\n";
  ss << "\n";
  ss << "/*!\n";
  ss << " * \file platform_ascendc.h\n";
  ss << " * \brief\n";
  ss << " */\n";
  ss << "\n";
  ss << "#ifndef PLATFORM_ASCENDC_H\n";
  ss << "#define PLATFORM_ASCENDC_H\n";
  ss << "\n";
  ss << "#include <cstdint>\n";
  ss << "#include <mutex>\n";
  ss << "\n";
  ss << "namespace fe {\n";
  ss << "class PlatFormInfos;\n";
  ss << "}\n";
  ss << "\n";
  ss << "namespace platform_ascendc {\n";
  ss << "enum class CoreMemType {\n";
  ss << "    L0_A = 0,\n";
  ss << "    L0_B = 1,\n";
  ss << "    L0_C = 2,\n";
  ss << "    L1 = 3,\n";
  ss << "    L2 = 4,\n";
  ss << "    UB = 5,\n";
  ss << "    HBM = 6,\n";
  ss << "    RESERVED\n";
  ss << "};\n";
  ss << "\n";
  ss << "enum class SocVersion {\n";
  ss << "    ASCEND910 = 0,  // Ascend910A, Ascend910B\n";
  ss << "    ASCEND910B,    // Ascend910B1~4, Ascend910B2C, Ascend910C1~4\n";
  ss << "    ASCEND310P,    // Ascend310P1, Ascend310P3\n";
  ss << "    ASCEND310B,    // Ascend310B1, Ascend310B2, Ascend310B3, Ascend310B4\n";
  ss << "    RESERVED_VERSION = 99999\n";
  ss << "};\n";
  ss << "\n";
  ss << "class PlatformAscendC {\n";
  ss << "public:\n";
  ss << "    PlatformAscendC() = delete;\n";
  ss << "    ~PlatformAscendC() = default;\n";
  ss << "    explicit PlatformAscendC(fe::PlatFormInfos *platformInfo): platformInfo_(platformInfo) {}\n";
  ss << "    /**\n";
  ss << "     * Get Core Number\n";
  ss << "     * On Ascend910B MIX model, return AICore number\n";
  ss << "     * @return core number by core type\n";
  ss << "     */\n";
  ss << "    uint32_t GetCoreNum(void) const {\n";
  ss << "        return 48u;\n";
  ss << "    }\n";
  ss << "    /**\n";
  ss << "     * Get Core Number AiCore\n";
  ss << "     * @return ai_core_num\n";
  ss << "     */\n";
  ss << "    uint32_t GetCoreNumAic(void) const {\n";
  ss << "        return 24u;\n";
  ss << "    }\n";
  ss << "    /**\n";
  ss << "     * Get Core Number VectorCore\n";
  ss << "     * @return vector_core_num\n";
  ss << "     */\n";
  ss << "    uint32_t GetCoreNumAiv(void) const {\n";
  ss << "        return 48u;\n";
  ss << "    }\n";
  ss << "    /**\n";
  ss << "     * Get Core Number VectorCore for m200\n";
  ss << "     * @return vector_core_num if m200, otherwise 0\n";
  ss << "     */\n";
  ss << "    uint32_t GetCoreNumVector(void) const {\n";
  ss << "        return 40u;\n";
  ss << "    }\n";
  ss << "    /**\n";
  ss << "     * Calc task schedule block dim\n";
  ss << "    * @sliceNum number slice of data division\n";
  ss << "     * @aicCoreNum value of GetCoreNumAic() if used cube API, otherwise 0\n";
  ss << "     * @aivCoreNum value of GetCoreNumAiv() if used vector API, otherwise 0\n";
  ss << "     * @return task schedule block dim\n";
  ss << "     */\n";
  ss << "    uint32_t CalcTschBlockDim(uint32_t sliceNum, uint32_t aicCoreNum, uint32_t aivCoreNum) const;\n";
  ss << "    /**\n";
  ss << "     * Get Work Space Size\n";
  ss << "     * @return work sapce size by chip type\n";
  ss << "     */\n";
  ss << "    uint32_t GetLibApiWorkSpaceSize(void) const {\n";
  ss << "        return 0u;\n";
  ss << "    }\n";
  ss << "    uint32_t GetResCubeGroupWorkSpaceSize(void) const {\n";
  ss << "        return 0u;\n";
  ss << "    }\n";
  ss << "    uint32_t GetResGroupBarrierWorkSpaceSize(void) const {\n";
  ss << "        return 0u;\n";
  ss << "    }\n";
  ss << "    void GetCoreMemSize(const CoreMemType &memType, uint64_t &size) const {\n";
  ss << "        if (memType == CoreMemType::L0_A) {\n";
  ss << "            size = 64 * 1024;\n";
  ss << "            return ;\n";
  ss << "        }\n";
  ss << "        if (memType == CoreMemType::L0_B) {\n";
  ss << "            size = 64 * 1024;\n";
  ss << "            return ;\n";
  ss << "        }\n";
  ss << "        if (memType == CoreMemType::L0_C) {\n";
  ss << "            size = 128 * 1024;\n";
  ss << "            return ;\n";
  ss << "        }\n";
  ss << "        if (memType == CoreMemType::L1) {\n";
  ss << "            size = 512 * 1024;\n";
  ss << "            return ;\n";
  ss << "        }\n";
  ss << "        if (memType == CoreMemType::L2) {\n";
  ss << "            size = 192 * 1024 * 1024;\n";
  ss << "            return ;\n";
  ss << "        }\n";
  ss << "        if (memType == CoreMemType::UB) {\n";
  ss << "            size = 192 * 1024;\n";
  ss << "            return ;\n";
  ss << "        }\n";
  ss << "        if (memType == CoreMemType::HBM) {\n";
  ss << "            size = 10 * 1024 * 1024;\n";
  ss << "            return ;\n";
  ss << "        }\n";
  ss << "        return;\n";
  ss << "    }\n";
  ss << "    void GetCoreMemBw(const CoreMemType &memType, uint64_t &bwSize) const {\n";
  ss << "        bwSize = 64u;\n";
  ss << "    }\n";
  ss << "    /**\n";
  ss << "     * Get Soc Version Enum\n";
  ss << "     * @return Enum SocVersion\n";
  ss << "     */\n";
  ss << "    SocVersion GetSocVersion(void) const {\n";
  ss << "        return SocVersion::ASCEND910B;\n";
  ss << "    }\n";
  ss << "\n";
  ss << "private:\n";
  ss << "    fe::PlatFormInfos *platformInfo_;\n";
  ss << "};\n";
  ss << "class PlatformAscendCManager {\n";
  ss << "public:\n";
  ss << "    static PlatformAscendC* GetInstance()\n";
  ss << "    {\n";
  ss << "        const std::lock_guard<std::mutex> lock(platformInitMtx);\n";
  ss << "        if (platformInfo == nullptr) {\n";
  ss << "            PlatformAscendCManagerInit(nullptr);\n";
  ss << "            if (platformInfo == nullptr) {\n";
  ss << "                return nullptr;\n";
  ss << "            }\n";
  ss << "        }\n";
  ss << "        return platformInfo;\n";
  ss << "    }\n";
  ss << "    static PlatformAscendC* GetInstance(const char *customSocVersion)\n";
  ss << "    {\n";
  ss << "        const std::lock_guard<std::mutex> lock(platformInitMtx);\n";
  ss << "        if (platformInfo == nullptr) {\n";
  ss << "            PlatformAscendCManagerInit(customSocVersion);\n";
  ss << "            if (platformInfo == nullptr) {\n";
  ss << "                return nullptr;\n";
  ss << "            }\n";
  ss << "        }\n";
  ss << "        return platformInfo;\n";
  ss << "    }\n";
  ss << "private:\n";
  ss << "    static PlatformAscendC *platformInfo;\n";
  ss << "    static std::mutex platformInitMtx;\n";
  ss << "    static PlatformAscendC* PlatformAscendCManagerInit(const char *customSocVersion);\n";
  ss << "    static SocVersion SocVersionMap(const char *socVersionStr);\n";
  ss << "    static fe::PlatFormInfos* PlatformAscendCInit(const char *customSocVersion);\n";
  ss << "    PlatformAscendCManager();\n";
  ss << "    ~PlatformAscendCManager() = default;\n";
  ss << "};\n";
  ss << "}\n";
  ss << "#endif\n";
  return ss.str();
}
static const std::string PLATFORM = GetPlatform();
}  // namespace att
#endif