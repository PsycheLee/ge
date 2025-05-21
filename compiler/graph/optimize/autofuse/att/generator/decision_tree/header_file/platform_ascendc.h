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
inline std::string GenAdditional() {
  std::string strs = "";
  strs += "/*!\n";
  strs += " * \file platform_ascendc.h\n";
  strs += " * \brief\n";
  strs += " */\n";
  strs += "\n";
  return strs;
}

inline std::string GenCoreMemType() {
  std::string strs = "";
  strs += "namespace platform_ascendc {\n";
  strs += "enum class CoreMemType {\n";
  strs += "    L0_A = 0,\n";
  strs += "    L0_B = 1,\n";
  strs += "    L0_C = 2,\n";
  strs += "    L1 = 3,\n";
  strs += "    L2 = 4,\n";
  strs += "    UB = 5,\n";
  strs += "    HBM = 6,\n";
  strs += "    RESERVED\n";
  strs += "};\n";
  strs += "\n";
  return strs;
}

inline std::string GenSocVersion() {
  std::string strs = "";
  strs += "enum class SocVersion {\n";
  strs += "    ASCEND910 = 0,  // Ascend910A, Ascend910B\n";
  strs += "    ASCEND910B,    // Ascend910B1~4, Ascend910B2C, Ascend910C1~4\n";
  strs += "    ASCEND310P,    // Ascend310P1, Ascend310P3\n";
  strs += "    ASCEND310B,    // Ascend310B1, Ascend310B2, Ascend310B3, Ascend310B4\n";
  strs += "    RESERVED_VERSION = 99999\n";
  strs += "};\n";
  strs += "\n";
  return strs;
}

inline std::string GenGetCoreNum() {
  std::string strs = "";
  strs += "    /**\n";
  strs += "     * Get Core Number\n";
  strs += "     * On Ascend910B MIX model, return AICore number\n";
  strs += "     * @return core number by core type\n";
  strs += "     */\n";
  strs += "    uint32_t GetCoreNum(void) const {\n";
  strs += "        return 48u;\n";
  strs += "    }\n";
  return strs;
}

inline std::string GenGetCoreNumAic() {
  std::string strs = "";
  strs += "    /**\n";
  strs += "     * Get Core Number AiCore\n";
  strs += "     * @return ai_core_num\n";
  strs += "     */\n";
  strs += "    uint32_t GetCoreNumAic(void) const {\n";
  strs += "        return 24u;\n";
  strs += "    }\n";
  return strs;
}

inline std::string GenGetCoreNumAiv() {
  std::string strs = "";
  strs += "    /**\n";
  strs += "     * Get Core Number VectorCore\n";
  strs += "     * @return vector_core_num\n";
  strs += "     */\n";
  strs += "    uint32_t GetCoreNumAiv(void) const {\n";
  strs += "        return 48u;\n";
  strs += "    }\n";
  return strs;
}

inline std::string GenGetCoreNumVector() {
  std::string strs = "";
  strs += "    /**\n";
  strs += "     * Get Core Number VectorCore for m200\n";
  strs += "     * @return vector_core_num if m200, otherwise 0\n";
  strs += "     */\n";
  strs += "    uint32_t GetCoreNumVector(void) const {\n";
  strs += "        return 40u;\n";
  strs += "    }\n";
  return strs;
}

inline std::string GenCalcTschBlockDim() {
  std::string strs = "";
  strs += "    /**\n";
  strs += "     * Calc task schedule block dim\n";
  strs += "    * @sliceNum number slice of data division\n";
  strs += "     * @aicCoreNum value of GetCoreNumAic() if used cube API, otherwise 0\n";
  strs += "     * @aivCoreNum value of GetCoreNumAiv() if used vector API, otherwise 0\n";
  strs += "     * @return task schedule block dim\n";
  strs += "     */\n";
  strs += "    uint32_t CalcTschBlockDim(uint32_t sliceNum, uint32_t aicCoreNum, uint32_t aivCoreNum) const;\n";
  return strs;
}

inline std::string GenGetLibApiWorkSpaceSize() {
  std::string strs = "";
  strs += "    /**\n";
  strs += "     * Get Work Space Size\n";
  strs += "     * @return work sapce size by chip type\n";
  strs += "     */\n";
  strs += "    uint32_t GetLibApiWorkSpaceSize(void) const {\n";
  strs += "        return 0u;\n";
  strs += "    }\n";
  return strs;
}

inline std::string GenGetCoreMemSize() {
  std::string strs = "";
  strs += "    void GetCoreMemSize(const CoreMemType &memType, uint64_t &size) const {\n";
  strs += "        if (memType == CoreMemType::L0_A) {\n";
  strs += "            size = 64 * 1024;\n";
  strs += "            return ;\n";
  strs += "        }\n";
  strs += "        if (memType == CoreMemType::L0_B) {\n";
  strs += "            size = 64 * 1024;\n";
  strs += "            return ;\n";
  strs += "        }\n";
  strs += "        if (memType == CoreMemType::L0_C) {\n";
  strs += "            size = 128 * 1024;\n";
  strs += "            return ;\n";
  strs += "        }\n";
  strs += "        if (memType == CoreMemType::L1) {\n";
  strs += "            size = 512 * 1024;\n";
  strs += "            return ;\n";
  strs += "        }\n";
  strs += "        if (memType == CoreMemType::L2) {\n";
  strs += "            size = 192 * 1024 * 1024;\n";
  strs += "            return ;\n";
  strs += "        }\n";
  strs += "        if (memType == CoreMemType::UB) {\n";
  strs += "            size = 192 * 1024;\n";
  strs += "            return ;\n";
  strs += "        }\n";
  strs += "        if (memType == CoreMemType::HBM) {\n";
  strs += "            size = 10 * 1024 * 1024;\n";
  strs += "            return ;\n";
  strs += "        }\n";
  strs += "        return;\n";
  strs += "    }\n";
  return strs;
}

inline std::string GenGetSocVersion() {
  std::string strs = "";
  strs += "    /**\n";
  strs += "     * Get Soc Version Enum\n";
  strs += "     * @return Enum SocVersion\n";
  strs += "     */\n";
  strs += "    SocVersion GetSocVersion(void) const {\n";
  strs += "        return SocVersion::ASCEND910B;\n";
  strs += "    }\n";
  return strs;
}

inline std::string GenPlatformAscendC() {
  std::string strs = "";
  strs += "class PlatformAscendC {\n";
  strs += "public:\n";
  strs += "    PlatformAscendC() = delete;\n";
  strs += "    ~PlatformAscendC() = default;\n";
  strs += "    explicit PlatformAscendC(fe::PlatFormInfos *platformInfo): platformInfo_(platformInfo) {}\n";
  strs += GenGetCoreNum();
  strs += GenGetCoreNumAic();
  strs += GenGetCoreNumAiv();
  strs += GenGetCoreNumVector();
  strs += GenCalcTschBlockDim();
  strs += GenGetLibApiWorkSpaceSize();
  strs += "    uint32_t GetResCubeGroupWorkSpaceSize(void) const {\n";
  strs += "        return 0u;\n";
  strs += "    }\n";
  strs += "    uint32_t GetResGroupBarrierWorkSpaceSize(void) const {\n";
  strs += "        return 0u;\n";
  strs += "    }\n";
  strs += GenGetCoreMemSize();
  strs += "    void GetCoreMemBw(const CoreMemType &memType, uint64_t &bwSize) const {\n";
  strs += "        bwSize = 64u;\n";
  strs += "    }\n";
  strs += GenGetSocVersion();
  strs += "\n";
  strs += "private:\n";
  strs += "    fe::PlatFormInfos *platformInfo_;\n";
  strs += "};\n";
  return strs;
}

inline std::string GenPlatformAscendCManager() {
  std::string strs = "";
  strs += "class PlatformAscendCManager {\n";
  strs += "public:\n";
  strs += "    static PlatformAscendC* GetInstance()\n";
  strs += "    {\n";
  strs += "        const std::lock_guard<std::mutex> lock(platformInitMtx);\n";
  strs += "        if (platformInfo == nullptr) {\n";
  strs += "            PlatformAscendCManagerInit(nullptr);\n";
  strs += "            if (platformInfo == nullptr) {\n";
  strs += "                return nullptr;\n";
  strs += "            }\n";
  strs += "        }\n";
  strs += "        return platformInfo;\n";
  strs += "    }\n";
  strs += "    static PlatformAscendC* GetInstance(const char *customSocVersion)\n";
  strs += "    {\n";
  strs += "        const std::lock_guard<std::mutex> lock(platformInitMtx);\n";
  strs += "        if (platformInfo == nullptr) {\n";
  strs += "            PlatformAscendCManagerInit(customSocVersion);\n";
  strs += "            if (platformInfo == nullptr) {\n";
  strs += "                return nullptr;\n";
  strs += "            }\n";
  strs += "        }\n";
  strs += "        return platformInfo;\n";
  strs += "    }\n";
  strs += "private:\n";
  strs += "    static PlatformAscendC *platformInfo;\n";
  strs += "    static std::mutex platformInitMtx;\n";
  strs += "    static PlatformAscendC* PlatformAscendCManagerInit(const char *customSocVersion);\n";
  strs += "    static SocVersion SocVersionMap(const char *socVersionStr);\n";
  strs += "    static fe::PlatFormInfos* PlatformAscendCInit(const char *customSocVersion);\n";
  strs += "    PlatformAscendCManager();\n";
  strs += "    ~PlatformAscendCManager() = default;\n";
  strs += "};\n";
  return strs;
}

inline std::string GetPlatform() {
  std::string strs = "";
  strs += GenAdditional();
  strs += "#ifndef PLATFORM_ASCENDC_H\n";
  strs += "#define PLATFORM_ASCENDC_H\n";
  strs += "#include <cstdint>\n";
  strs += "#include <mutex>\n";
  strs += "namespace fe {\n";
  strs += "class PlatFormInfos;\n";
  strs += "}\n";
  strs += "\n";
  strs += GenCoreMemType();
  strs += GenSocVersion();
  strs += GenPlatformAscendC();
  strs += GenPlatformAscendCManager();
  strs += "}\n";
  strs += "#endif\n";
  return strs;
}
inline const std::string PLATFORM = GetPlatform();
}  // namespace att
#endif