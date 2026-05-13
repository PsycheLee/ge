/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "compiler/graph/fusion/pass/python_pass_bridge_loader_detail.h"

namespace ge {
namespace fusion {
namespace detail {
namespace {

class TempDir {
 public:
  explicit TempDir(const std::string &prefix) {
    char tmpl[] = "/tmp/ge_detail_ut_XXXXXX";
    path_ = mkdtemp(tmpl);
  }
  ~TempDir() {
    if (!path_.empty()) {
      std::string cmd = "rm -rf " + path_;
      (void)system(cmd.c_str());
    }
  }
  const std::string &Path() const { return path_; }
  bool Valid() const { return !path_.empty(); }

 private:
  std::string path_;
};

bool WriteFile(const std::string &path, const std::string &content) {
  std::ofstream ofs(path, std::ios::trunc);
  if (!ofs.is_open()) {
    return false;
  }
  ofs << content;
  return true;
}

bool EnsureDir(const std::string &path) {
  std::string cmd = "mkdir -p " + path;
  return system(cmd.c_str()) == 0;
}

}  // namespace

// ==================== ParseLeadingNumber ====================

TEST(PythonPassBridgeLoaderDetail, ParseLeadingNumberBasic) {
  const char *cursor = "123abc";
  int value = 0;
  EXPECT_TRUE(ParseLeadingNumber(cursor, value));
  EXPECT_EQ(value, 123);
  EXPECT_EQ(*cursor, 'a');
}

TEST(PythonPassBridgeLoaderDetail, ParseLeadingNumberZero) {
  const char *cursor = "0xyz";
  int value = -1;
  EXPECT_TRUE(ParseLeadingNumber(cursor, value));
  EXPECT_EQ(value, 0);
  EXPECT_EQ(*cursor, 'x');
}

TEST(PythonPassBridgeLoaderDetail, ParseLeadingNumberNullptr) {
  const char *cursor = nullptr;
  int value = 0;
  EXPECT_FALSE(ParseLeadingNumber(cursor, value));
}

TEST(PythonPassBridgeLoaderDetail, ParseLeadingNumberNotDigit) {
  const char *cursor = "abc";
  int value = 0;
  EXPECT_FALSE(ParseLeadingNumber(cursor, value));
}

TEST(PythonPassBridgeLoaderDetail, ParseLeadingNumberEmpty) {
  const char *cursor = "";
  int value = 0;
  EXPECT_FALSE(ParseLeadingNumber(cursor, value));
}

// ==================== ParsePythonTag ====================

TEST(PythonPassBridgeLoaderDetail, ParsePythonTagNormal) {
  EXPECT_EQ(ParsePythonTag("3.10.1"), "cp310");
  EXPECT_EQ(ParsePythonTag("3.8.0"), "cp38");
  EXPECT_EQ(ParsePythonTag("2.7.18"), "cp27");
}

TEST(PythonPassBridgeLoaderDetail, ParsePythonTagNullptr) {
  EXPECT_EQ(ParsePythonTag(nullptr), "");
}

TEST(PythonPassBridgeLoaderDetail, ParsePythonTagNoDot) {
  EXPECT_EQ(ParsePythonTag("310"), "");
}

TEST(PythonPassBridgeLoaderDetail, ParsePythonTagNoMinor) {
  EXPECT_EQ(ParsePythonTag("3."), "");
}

TEST(PythonPassBridgeLoaderDetail, ParsePythonTagEmpty) {
  EXPECT_EQ(ParsePythonTag(""), "");
}

TEST(PythonPassBridgeLoaderDetail, ParsePythonTagNoMajor) {
  EXPECT_EQ(ParsePythonTag(".10"), "");
}

// ==================== FirstLine / SecondLine ====================

TEST(PythonPassBridgeLoaderDetail, FirstLineBasic) {
  EXPECT_EQ(FirstLine("hello\nworld"), "hello");
  EXPECT_EQ(FirstLine("hello"), "hello");
  EXPECT_EQ(FirstLine(""), "");
  EXPECT_EQ(FirstLine("\nsecond"), "");
}

TEST(PythonPassBridgeLoaderDetail, SecondLineBasic) {
  EXPECT_EQ(SecondLine("first\nsecond\nthird"), "second");
  EXPECT_EQ(SecondLine("first\nsecond"), "second");
  EXPECT_EQ(SecondLine("no newline"), "");
  EXPECT_EQ(SecondLine("only\n"), "");
}

// ==================== DirName / BaseName / JoinPath ====================

TEST(PythonPassBridgeLoaderDetail, DirNameBasic) {
  EXPECT_EQ(DirName("/a/b/c"), "/a/b");
  EXPECT_EQ(DirName("/a/b"), "/a");
  EXPECT_EQ(DirName("/a"), "/");
  EXPECT_EQ(DirName("a"), ".");
  EXPECT_EQ(DirName(""), ".");
}

TEST(PythonPassBridgeLoaderDetail, BaseNameBasic) {
  EXPECT_EQ(BaseName("/a/b/c"), "c");
  EXPECT_EQ(BaseName("/a/b"), "b");
  EXPECT_EQ(BaseName("/a"), "a");
  EXPECT_EQ(BaseName("a"), "a");
  EXPECT_EQ(BaseName(""), "");
}

TEST(PythonPassBridgeLoaderDetail, JoinPathBasic) {
  EXPECT_EQ(JoinPath("/a/b", "c"), "/a/b/c");
  EXPECT_EQ(JoinPath("/a/b/", "c"), "/a/b/c");
  EXPECT_EQ(JoinPath("", "c"), "c");
  EXPECT_EQ(JoinPath("/a", "b"), "/a/b");
}

// ==================== CurrentPlatformTag ====================

TEST(PythonPassBridgeLoaderDetail, CurrentPlatformTagReturnsLinuxPrefix) {
  const auto tag = CurrentPlatformTag();
  EXPECT_EQ(tag.substr(0U, 6U), "linux-");
}

// ==================== ReadTextFile ====================

TEST(PythonPassBridgeLoaderDetail, ReadTextFileSuccess) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::string file_path = JoinPath(tmp.Path(), "test.txt");
  ASSERT_TRUE(WriteFile(file_path, "hello world"));
  std::string content;
  EXPECT_TRUE(ReadTextFile(file_path, content));
  EXPECT_EQ(content, "hello world");
}

TEST(PythonPassBridgeLoaderDetail, ReadTextFileNonexistent) {
  std::string content;
  EXPECT_FALSE(ReadTextFile("/nonexistent/path/file.txt", content));
}

// ==================== ReadCommandOutput ====================

TEST(PythonPassBridgeLoaderDetail, ReadCommandOutputSuccess) {
  std::string output;
  EXPECT_TRUE(ReadCommandOutput("echo hello", output));
  EXPECT_EQ(FirstLine(output), "hello");
}

TEST(PythonPassBridgeLoaderDetail, ReadCommandOutputFailure) {
  std::string output;
  EXPECT_FALSE(ReadCommandOutput("false", output));
}

TEST(PythonPassBridgeLoaderDetail, ReadCommandOutputEmpty) {
  std::string output;
  // Command that succeeds but produces no output
  EXPECT_FALSE(ReadCommandOutput("true", output));
}

// ==================== GetJsonString / GetJsonUint32 ====================

TEST(PythonPassBridgeLoaderDetail, GetJsonStringSuccess) {
  nlohmann::json j = {{"key", "value"}};
  std::string val;
  EXPECT_TRUE(GetJsonString(j, "key", val));
  EXPECT_EQ(val, "value");
}

TEST(PythonPassBridgeLoaderDetail, GetJsonStringMissing) {
  nlohmann::json j = {{"other", "value"}};
  std::string val;
  EXPECT_FALSE(GetJsonString(j, "key", val));
}

TEST(PythonPassBridgeLoaderDetail, GetJsonStringNotString) {
  nlohmann::json j = {{"key", 123}};
  std::string val;
  EXPECT_FALSE(GetJsonString(j, "key", val));
}

TEST(PythonPassBridgeLoaderDetail, GetJsonStringEmpty) {
  nlohmann::json j = {{"key", ""}};
  std::string val;
  EXPECT_FALSE(GetJsonString(j, "key", val));
}

TEST(PythonPassBridgeLoaderDetail, GetJsonUint32Success) {
  nlohmann::json j = {{"num", 42U}};
  uint32_t val = 0U;
  EXPECT_TRUE(GetJsonUint32(j, "num", val));
  EXPECT_EQ(val, 42U);
}

TEST(PythonPassBridgeLoaderDetail, GetJsonUint32Missing) {
  nlohmann::json j = {{"other", 42U}};
  uint32_t val = 0U;
  EXPECT_FALSE(GetJsonUint32(j, "num", val));
}

TEST(PythonPassBridgeLoaderDetail, GetJsonUint32NotUnsigned) {
  nlohmann::json j = {{"num", "not_a_number"}};
  uint32_t val = 0U;
  EXPECT_FALSE(GetJsonUint32(j, "num", val));
}

TEST(PythonPassBridgeLoaderDetail, GetJsonUint32Negative) {
  nlohmann::json j = {{"num", -1}};
  uint32_t val = 0U;
  EXPECT_FALSE(GetJsonUint32(j, "num", val));
}

// ==================== LoadArtifactManifest ====================

TEST(PythonPassBridgeLoaderDetail, LoadArtifactManifestInvalidJson) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::string manifest_path = JoinPath(tmp.Path(), "manifest.json");
  ASSERT_TRUE(WriteFile(manifest_path, "{invalid json}"));
  PythonPassArtifactSet artifact;
  EXPECT_FALSE(LoadArtifactManifest(manifest_path, artifact));
}

TEST(PythonPassBridgeLoaderDetail, LoadArtifactManifestMissingFields) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::string manifest_path = JoinPath(tmp.Path(), "manifest.json");
  ASSERT_TRUE(WriteFile(manifest_path, R"({"python_tag": "cp310"})"));
  PythonPassArtifactSet artifact;
  EXPECT_FALSE(LoadArtifactManifest(manifest_path, artifact));
}

TEST(PythonPassBridgeLoaderDetail, LoadArtifactManifestEmptyStrings) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::string manifest_path = JoinPath(tmp.Path(), "manifest.json");
  ASSERT_TRUE(WriteFile(manifest_path, R"({
    "python_tag": "",
    "platform": "linux-x86_64",
    "bridge_abi": 1,
    "artifacts": {"bridge": "bridge.so", "native": "native.so"}
  })"));
  PythonPassArtifactSet artifact;
  EXPECT_FALSE(LoadArtifactManifest(manifest_path, artifact));
}

TEST(PythonPassBridgeLoaderDetail, LoadArtifactManifestArtifactsNotObject) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::string manifest_path = JoinPath(tmp.Path(), "manifest.json");
  ASSERT_TRUE(WriteFile(manifest_path, R"({
    "python_tag": "cp310",
    "platform": "linux-x86_64",
    "bridge_abi": 1,
    "artifacts": "not_an_object"
  })"));
  PythonPassArtifactSet artifact;
  EXPECT_FALSE(LoadArtifactManifest(manifest_path, artifact));
}

TEST(PythonPassBridgeLoaderDetail, LoadArtifactManifestArtifactsMissingFields) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::string manifest_path = JoinPath(tmp.Path(), "manifest.json");
  ASSERT_TRUE(WriteFile(manifest_path, R"({
    "python_tag": "cp310",
    "platform": "linux-x86_64",
    "bridge_abi": 1,
    "artifacts": {"bridge": "bridge.so"}
  })"));
  PythonPassArtifactSet artifact;
  EXPECT_FALSE(LoadArtifactManifest(manifest_path, artifact));
}

TEST(PythonPassBridgeLoaderDetail, LoadArtifactManifestBridgeAbiWrongType) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::string manifest_path = JoinPath(tmp.Path(), "manifest.json");
  ASSERT_TRUE(WriteFile(manifest_path, R"({
    "python_tag": "cp310",
    "platform": "linux-x86_64",
    "bridge_abi": "not_a_number",
    "artifacts": {"bridge": "bridge.so", "native": "native.so"}
  })"));
  PythonPassArtifactSet artifact;
  EXPECT_FALSE(LoadArtifactManifest(manifest_path, artifact));
}

TEST(PythonPassBridgeLoaderDetail, LoadArtifactManifestNonexistentBridgePath) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::string manifest_path = JoinPath(tmp.Path(), "manifest.json");
  ASSERT_TRUE(WriteFile(manifest_path, R"({
    "python_tag": "cp310",
    "platform": "linux-x86_64",
    "bridge_abi": 1,
    "artifacts": {"bridge": "nonexistent_bridge.so", "native": "nonexistent_native.so"}
  })"));
  PythonPassArtifactSet artifact;
  EXPECT_FALSE(LoadArtifactManifest(manifest_path, artifact));
}

TEST(PythonPassBridgeLoaderDetail, LoadArtifactManifestUnreadable) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::string manifest_path = JoinPath(tmp.Path(), "manifest.json");
  ASSERT_TRUE(WriteFile(manifest_path, "{}"));
  // chmod 000 makes file unreadable
  (void)chmod(manifest_path.c_str(), 0000);
  PythonPassArtifactSet artifact;
  EXPECT_FALSE(LoadArtifactManifest(manifest_path, artifact));
  // Restore permissions for cleanup
  (void)chmod(manifest_path.c_str(), 0644);
}

// ==================== AppendManifestCandidatesFromRoot ====================

TEST(PythonPassBridgeLoaderDetail, AppendManifestCandidatesFromNonexistentRoot) {
  std::vector<std::string> paths;
  AppendManifestCandidatesFromRoot("/nonexistent/path/that/does/not/exist", paths);
  EXPECT_TRUE(paths.empty());
}

TEST(PythonPassBridgeLoaderDetail, AppendManifestCandidatesWithManifest) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::string subdir = JoinPath(tmp.Path(), "subdir");
  ASSERT_TRUE(EnsureDir(subdir));
  ASSERT_TRUE(WriteFile(JoinPath(tmp.Path(), "manifest.json"), "{}"));
  ASSERT_TRUE(WriteFile(JoinPath(subdir, "manifest.json"), "{}"));

  std::vector<std::string> paths;
  AppendManifestCandidatesFromRoot(tmp.Path(), paths);
  EXPECT_EQ(paths.size(), 2U);
}

TEST(PythonPassBridgeLoaderDetail, AppendManifestCandidatesEmptyRoot) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  // No manifest.json in root or subdirs
  std::vector<std::string> paths;
  AppendManifestCandidatesFromRoot(tmp.Path(), paths);
  EXPECT_TRUE(paths.empty());
}

// ==================== AppendUniquePath ====================

TEST(PythonPassBridgeLoaderDetail, AppendUniquePathNonexistent) {
  std::vector<std::string> paths;
  AppendUniquePath("/nonexistent/path", paths);
  EXPECT_TRUE(paths.empty());
}

TEST(PythonPassBridgeLoaderDetail, AppendUniquePathDuplicate) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::vector<std::string> paths;
  AppendUniquePath(tmp.Path(), paths);
  EXPECT_EQ(paths.size(), 1U);
  AppendUniquePath(tmp.Path(), paths);
  EXPECT_EQ(paths.size(), 1U);
}

// ==================== AppendMatchedArtifactCandidate ====================

TEST(PythonPassBridgeLoaderDetail, AppendMatchedArtifactWrongPythonTag) {
  PythonRuntimeKey runtime_key;
  runtime_key.python_tag = "cp310";
  PythonPassArtifactSet artifact;
  artifact.python_tag = "cp27";
  artifact.platform = "linux-x86_64";
  artifact.bridge_abi = kPythonFusionPassBridgeAbiVersionForTest;
  artifact.root = "/test";
  std::vector<BridgeLibraryCandidate> candidates;
  AppendMatchedArtifactCandidate(runtime_key, artifact, "linux-x86_64", candidates);
  EXPECT_TRUE(candidates.empty());
}

TEST(PythonPassBridgeLoaderDetail, AppendMatchedArtifactWrongPlatform) {
  PythonRuntimeKey runtime_key;
  runtime_key.python_tag = "cp310";
  PythonPassArtifactSet artifact;
  artifact.python_tag = "cp310";
  artifact.platform = "linux-abc";
  artifact.bridge_abi = kPythonFusionPassBridgeAbiVersionForTest;
  artifact.root = "/test";
  std::vector<BridgeLibraryCandidate> candidates;
  AppendMatchedArtifactCandidate(runtime_key, artifact, "linux-x86_64", candidates);
  EXPECT_TRUE(candidates.empty());
}

TEST(PythonPassBridgeLoaderDetail, AppendMatchedArtifactWrongAbi) {
  PythonRuntimeKey runtime_key;
  runtime_key.python_tag = "cp310";
  PythonPassArtifactSet artifact;
  artifact.python_tag = "cp310";
  artifact.platform = "linux-x86_64";
  artifact.bridge_abi = 99999U;
  artifact.root = "/test";
  std::vector<BridgeLibraryCandidate> candidates;
  AppendMatchedArtifactCandidate(runtime_key, artifact, "linux-x86_64", candidates);
  EXPECT_TRUE(candidates.empty());
}

TEST(PythonPassBridgeLoaderDetail, AppendMatchedArtifactSuccess) {
  PythonRuntimeKey runtime_key;
  runtime_key.python_tag = "cp310";
  PythonPassArtifactSet artifact;
  artifact.python_tag = "cp310";
  artifact.platform = "linux-x86_64";
  artifact.bridge_abi = kPythonFusionPassBridgeAbiVersionForTest;
  artifact.root = "/test";
  artifact.bridge_path = "/test/bridge.so";
  artifact.native_module_path = "/test/native.so";
  std::vector<BridgeLibraryCandidate> candidates;
  AppendMatchedArtifactCandidate(runtime_key, artifact, "linux-x86_64", candidates);
  EXPECT_EQ(candidates.size(), 1U);
  EXPECT_EQ(candidates[0].bridge_path, "/test/bridge.so");
  EXPECT_EQ(candidates[0].artifact_root, "/test");
}

// ==================== BuildGePackageDirCandidates ====================

TEST(PythonPassBridgeLoaderDetail, BuildGePackageDirCandidatesEmpty) {
  auto dirs = BuildGePackageDirCandidates("");
  EXPECT_TRUE(dirs.empty());
}

TEST(PythonPassBridgeLoaderDetail, BuildGePackageDirCandidatesCapiDir) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::string capi_dir = JoinPath(tmp.Path(), "_capi");
  ASSERT_TRUE(EnsureDir(capi_dir));
  std::string lib_path = JoinPath(capi_dir, "libge_compiler.so");
  ASSERT_TRUE(WriteFile(lib_path, ""));

  auto dirs = BuildGePackageDirCandidates(lib_path);
  // Should find at least one candidate based on _capi parent
  EXPECT_FALSE(dirs.empty());
}

TEST(PythonPassBridgeLoaderDetail, BuildGePackageDirCandidatesGeDir) {
  TempDir tmp("detail_ut");
  ASSERT_TRUE(tmp.Valid());
  std::string ge_dir = JoinPath(tmp.Path(), "ge");
  ASSERT_TRUE(EnsureDir(ge_dir));
  std::string lib_path = JoinPath(ge_dir, "libge_compiler.so");
  ASSERT_TRUE(WriteFile(lib_path, ""));

  auto dirs = BuildGePackageDirCandidates(lib_path);
  EXPECT_FALSE(dirs.empty());
}

// ==================== GetLoaderLibraryPathBySymbol ====================

TEST(PythonPassBridgeLoaderDetail, GetLoaderLibraryPathBySymbolNullptr) {
  auto path = GetLoaderLibraryPathBySymbol(nullptr);
  EXPECT_TRUE(path.empty());
}

TEST(PythonPassBridgeLoaderDetail, GetLoaderLibraryPathBySymbolInvalidAddr) {
  auto path = GetLoaderLibraryPathBySymbol(reinterpret_cast<const void *>(0x1));
  // May or may not succeed depending on platform, just call it for coverage
  (void)path;
}

TEST(PythonPassBridgeLoaderDetail, GetLoaderLibraryPathBySymbolWithRealSymbol) {
  // Use the address of a real function (e.g. printf) to get a valid library path
  auto path = GetLoaderLibraryPathBySymbol(reinterpret_cast<const void *>(&printf));
  EXPECT_FALSE(path.empty());
}

// ==================== BuildArtifactManifestCandidates ====================

TEST(PythonPassBridgeLoaderDetail, BuildArtifactManifestCandidatesEmpty) {
  auto paths = BuildArtifactManifestCandidates("");
  EXPECT_TRUE(paths.empty());
}

// ==================== PythonRuntimeKey::ToString ====================

TEST(PythonPassBridgeLoaderDetail, PythonRuntimeKeyToStringUnresolved) {
  PythonRuntimeKey key;
  EXPECT_EQ(key.ToString(), "unresolved");
}

TEST(PythonPassBridgeLoaderDetail, PythonRuntimeKeyToStringWithSource) {
  PythonRuntimeKey key;
  key.source = "test_source";
  EXPECT_EQ(key.ToString(), "test_source");
}

TEST(PythonPassBridgeLoaderDetail, PythonRuntimeKeyToStringFull) {
  PythonRuntimeKey key;
  key.source = "loaded Py_* symbols";
  key.python_tag = "cp310";
  key.is_initialized = true;
  key.version = "3.10.1";
  auto str = key.ToString();
  EXPECT_NE(str.find("cp310"), std::string::npos);
  EXPECT_NE(str.find("3.10.1"), std::string::npos);
  EXPECT_NE(str.find("1"), std::string::npos);
}

TEST(PythonPassBridgeLoaderDetail, PythonRuntimeKeyToStringEmptySource) {
  PythonRuntimeKey key;
  key.python_tag = "cp310";
  key.version = "3.10";
  auto str = key.ToString();
  EXPECT_NE(str.find("cp310"), std::string::npos);
  EXPECT_NE(str.find("unknown"), std::string::npos);  // empty source -> "unknown"
}

// ==================== ProbePythonRuntimeFromCommand ====================

TEST(PythonPassBridgeLoaderDetail, ProbePythonRuntimeFromInvalidCommand) {
  PythonRuntimeKey key;
  EXPECT_FALSE(ProbePythonRuntimeFromCommand("nonexistent_command_xyz", key));
}

// ==================== ResolveTargetPythonRuntimeKey ====================

TEST(PythonPassBridgeLoaderDetail, ResolveTargetPythonRuntimeKeyReturnsKey) {
  // Should return a key (either from loaded symbols or probed from PATH)
  auto key = ResolveTargetPythonRuntimeKey();
  // At minimum, source should not be empty
  EXPECT_FALSE(key.source.empty());
}

}  // namespace detail
}  // namespace fusion
}  // namespace ge
