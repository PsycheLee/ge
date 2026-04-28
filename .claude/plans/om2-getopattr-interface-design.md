# Implementation Design: Om2ModelExecutor::GetOpAttr Interface

**Task ID**: om2_acl_adapt_getopattr  
**Date**: 2026-04-21  
**Type**: Interface Addition + ACL Integration  
**Priority**: High (Critical for Task 6/8 completion)

---

## Executive Summary

Add `Om2ModelExecutor::GetOpAttr()` getter method to expose parsed operator attributes from `op_attr.json`, enabling ACL to replace its direct parsing logic with a cleaner executor-based API call. This consolidates attribute parsing logic in the OM2 executor layer and follows the established getter method pattern.

---

## Design Requirements

### Functional Requirements
1. **Add GetOpAttr method to Om2ModelExecutor public API**
   - Return type: `std::map<std::string, std::map<std::string, std::string>>`
   - Method signature: `const` method following existing pattern
   - Parse op_attr.json stored in RunModelInfo::op_attr_json
   
2. **Replace ACL's direct parsing with executor call**
   - Modify PopulateDescFromOm2Data (model.cpp)
   - Remove duplicate parsing logic
   - Maintain same error handling semantics
   
3. **Reuse existing ParseOpAttrJsonToMap logic**
   - Move or share parsing implementation
   - Avoid code duplication
   
### Non-Functional Requirements
1. **Error handling consistency**
   - Use GE_ASSERT_SUCCESS/GE_ASSERT_TRUE pattern
   - Return ge::SUCCESS or error codes
   - Handle invalid/empty op_attr.json gracefully
   
2. **Performance**
   - Parse on-demand (don't cache parsed map in RunModelInfo)
   - Lightweight implementation
   
3. **Testability**
   - Unit test coverage for new method
   - Integration test with ACL GetDescFromFile/GetDescFromMem

---

## Architecture Analysis

### Current State Analysis

**Om2ModelExecutor Current Structure**:
```
Om2ModelExecutor (public API)
├── GetModelDescInfo() ✓ const method
├── GetModelAttrs() ✓ const method  
├── GetDynamicBatchInfo() ✓ const method
├── GetUserDesignateShapeOrder() ✓ const method
└── [MISSING] GetOpAttr() ← NEW

Om2ModelExecutor::Impl (internal)
├── run_model_info_.op_attr_json ← Already populated (lines 302-315)
├── ParseArchiveFiles() ← Loads op_attr.json into field
└── [MISSING] GetOpAttr implementation
```

**ACL Current Implementation**:
```
PopulateDescFromOm2Data (model.cpp:2036-2147)
├── Lines 2140-2143: Direct parsing
│   ├── ExtractOpAttrJsonFromOm2() ← Extract from archive
│   └ ParseOpAttrJsonToMap() ← Parse JSON to map
│   └ modelDesc->opAttrValueMap ← Destination
└── Problem: Duplicate logic, not using executor API
```

**op_attr.json Structure** (already documented):
```json
{
  "op_name": {
    "_datadump_original_op_names": {
      "status": "ok",
      "type": "LIST_STRING",
      "value": ["name1", "name2"]
    }
  }
}
```

**opAttrValueMap Target Structure**:
```cpp
std::map<std::string, std::map<std::string, std::string>>
// First key: op_name
// Second key: attr_name (e.g., "_datadump_original_op_names")
// Value: JSON serialized string (e.g., "["name1","name2"]")
```

### Key Design Decisions

**Decision 1: Where to implement ParseOpAttrJsonToMap logic?**

Options:
- A: Keep in ACL, Om2ModelExecutor::Impl duplicates logic
- B: Move to utility namespace (e.g., `ge::om2::ParseOpAttrJsonToMap`)
- C: Add as private method in Om2ModelExecutor::Impl

**Recommendation**: Option C - Add as private static helper in Om2ModelExecutor::Impl
- Reasons:
  - Minimal code movement (lowest risk)
  - ACL's ParseOpAttrJsonToMap is static function (lines 1973-2034)
  - Can copy logic with minor adaptations
  - No need for cross-module utility sharing
  - OM2 executor owns its parsing logic

**Decision 2: Should GetOpAttr cache the parsed map?**

Options:
- A: Parse once and cache in Impl (add map field to RunModelInfo)
- B: Parse on every call (no cache)

**Recommendation**: Option B - Parse on-demand
- Reasons:
  - op_attr.json is typically small (few ops with one attr)
  - GetOpAttr called infrequently (only during desc creation)
  - Avoids additional memory overhead in RunModelInfo
  - Simpler lifecycle management
  - Matches existing getters (GetModelDescInfo parses each call)

**Decision 3: Error handling for invalid/empty op_attr.json?**

**Recommendation**: Return empty map, not error code
- Current behavior (lines 1976-1978): Invalid JSON returns early (no error)
- Design doc (section 3.4.3): Empty JSON {} is valid (no attributes)
- Consistency: Empty map is a valid response, not a failure
- ACL expectation: opAttrValueMap can be empty

---

## Implementation Design

### Phase 1: Add GetOpAttr to Om2ModelExecutor

#### Step 1.1: Add Method Declaration (Header)

**File**: `/home/wuzheng/workspace/ge/inc/framework/runtime/om2_model_executor.h`

**Location**: After line 50 (after GetUserDesignateShapeOrder)

**Method Signature**:
```cpp
ge::Status GetOpAttr(std::map<std::string, std::map<std::string, std::string>> &op_attr_map) const;
```

**Rationale**:
- `const` method (matches pattern of GetModelDescInfo, GetDynamicBatchInfo)
- Output parameter (matches pattern of other getters)
- Returns ge::Status for error handling
- No input parameters (op_attr.json is internal)

**Implementation Pattern Reference**:
- GetDynamicBatchInfo (lines 410-415 in om2_model_executor.cc)
- GetModelAttrs (lines 417-421)

#### Step 1.2: Add Impl::GetOpAttr Implementation

**File**: `/home/wuzheng/workspace/ge/runtime/om2/om2_model_executor.cc`

**Location**: Add method in Impl class public section (after GetUserDesignateShapeOrder, line 441)

**Implementation Logic**:
```cpp
ge::Status GetOpAttr(std::map<std::string, std::map<std::string, std::string>> &op_attr_map) const {
  GE_ASSERT_TRUE(has_model_);
  op_attr_map.clear();
  
  if (!run_model_info_.op_attr_json.IsValid()) {
    // Invalid JSON - return empty map (matches ACL behavior)
    return ge::SUCCESS;
  }
  
  ParseOpAttrJsonToMapInternal(run_model_info_.op_attr_json, op_attr_map);
  return ge::SUCCESS;
}
```

**Key Points**:
- Check has_model_ (standard pattern)
- Clear output map (standard pattern)
- Handle invalid JSON gracefully
- Delegate parsing to helper method

#### Step 1.3: Add Private Parsing Helper

**File**: `/home/wuzheng/workspace/ge/runtime/om2/om2_model_executor.cc`

**Location**: Add as private method in Impl class (or static helper in anonymous namespace)

**Implementation** (adapted from ACL lines 1973-2034):
```cpp
namespace {
// Private helper for parsing op_attr.json
void ParseOpAttrJsonToMapInternal(const ge::JsonFile &op_attr_json,
                                   std::map<std::string, std::map<std::string, std::string>> &attr_map) {
  if (!op_attr_json.IsValid()) {
    return;
  }
  
  const auto &json_data = op_attr_json.Raw();
  if (!json_data.is_object()) {
    GELOGW("[OM2] op_attr.json root is not an object");
    return;
  }
  
  for (auto it_op = json_data.begin(); it_op != json_data.end(); ++it_op) {
    const std::string op_name = it_op.key();
    if (!it_op.value().is_object()) {
      continue;
    }
    
    for (auto it_attr = it_op.value().begin(); it_attr != it_op.value().end(); ++it_attr) {
      const std::string attr_name = it_attr.key();
      if (!it_attr.value().is_object()) {
        continue;
      }
      
      ge::JsonFile attr_obj(it_attr.value());
      std::string status;
      if (!attr_obj.Get("status", status) || status != "ok") {
        continue;
      }
      
      std::string type;
      if (!attr_obj.Get("type", type)) {
        continue;
      }
      
      // Get value field as JSON string
      if (!attr_obj.Raw().contains("value")) {
        continue;
      }
      
      try {
        std::string value_str;
        if (type == "LIST_STRING") {
          // Serialize list as JSON array string
          const auto &value_array = attr_obj.Raw()["value"];
          if (value_array.is_array()) {
            value_str = value_array.dump();
          }
        } else {
          // For other types, serialize as JSON string
          value_str = attr_obj.Raw()["value"].dump();
        }
        
        attr_map[op_name][attr_name] = value_str;
      } catch (const std::exception &e) {
        GELOGW("[OM2] Failed to serialize attr value for op[%s] attr[%s]: %s",
               op_name.c_str(), attr_name.c_str(), e.what());
      }
    }
  }
}
}  // namespace
```

**Key Differences from ACL Version**:
- Log prefix changed from "ACL" to "[OM2]"
- Location: anonymous namespace in om2_model_executor.cc
- Otherwise identical logic

#### Step 1.4: Add Public Wrapper Method

**File**: `/home/wuzheng/workspace/ge/runtime/om2/om2_model_executor.cc`

**Location**: Add after GetUserDesignateShapeOrder implementation (after line 638)

**Implementation**:
```cpp
ge::Status Om2ModelExecutor::GetOpAttr(std::map<std::string, std::map<std::string, std::string>> &op_attr_map) const {
  return impl_->GetOpAttr(op_attr_map);
}
```

**Pattern Match**: Exact match with other getter wrappers (lines 622-638)

---

### Phase 2: Modify ACL PopulateDescFromOm2Data

#### Step 2.1: Replace Direct Parsing with Executor Call

**File**: `/home/wuzheng/workspace/ge/api/acl/acl_model/model/model.cpp`

**Location**: Lines 2140-2143 (in PopulateDescFromOm2Data function)

**Current Code**:
```cpp
// Extract and parse op_attr.json
ge::JsonFile op_attr_json;
ACL_REQUIRES_OK(ExtractOpAttrJsonFromOm2(om2_data, op_attr_json));
ParseOpAttrJsonToMap(op_attr_json, modelDesc->opAttrValueMap);
```

**Replacement Code**:
```cpp
// Get operator attributes from OM2 executor
std::map<std::string, std::map<std::string, std::string>> op_attr_map;
ge::Status ret = temp_executor->GetOpAttr(op_attr_map);
if (ret == ge::SUCCESS) {
  modelDesc->opAttrValueMap = op_attr_map;
} else {
  ACL_LOG_CALL_ERROR("[Get][OpAttr]failed to get OM2 op attributes, result[%u]", ret);
  return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
}
```

**Key Changes**:
- Remove ExtractOpAttrJsonFromOm2 call (executor already has op_attr_json)
- Remove ParseOpAttrJsonToMap call (executor handles parsing)
- Call executor->GetOpAttr() instead
- Copy result to modelDesc->opAttrValueMap
- Add error handling

#### Step 2.2: Remove or Keep Helper Functions

**Decision**: Keep ExtractOpAttrJsonFromOm2 and ParseOpAttrJsonToMap as utility functions

**Rationale**:
- May be useful for other scenarios (backward compatibility)
- No harm in keeping static functions
- Low maintenance cost
- Can remove in future cleanup if needed

**Action**: No changes to helper functions (lines 1948-2034 remain as-is)

---

## Detailed File Modifications

### File 1: om2_model_executor.h

**Path**: `/home/wuzheng/workspace/ge/inc/framework/runtime/om2_model_executor.h`

**Change Type**: Add method declaration

**Location**: Line 50 (after GetUserDesignateShapeOrder)

**Modification**:
```cpp
// Line 50: Add new method declaration
ge::Status GetOpAttr(std::map<std::string, std::map<std::string, std::string>> &op_attr_map) const;
```

**Impact Analysis**:
- Public API addition (non-breaking change)
- Follows existing const getter pattern
- No ABI compatibility concerns (new method)

---

### File 2: om2_model_executor.cc

**Path**: `/home/wuzheng/workspace/ge/runtime/om2/om2_model_executor.cc`

**Changes**: Three modifications

#### Modification 2.1: Add parsing helper in anonymous namespace

**Location**: Add in anonymous namespace before Impl class (around line 241)

**Code**: See Step 1.3 above (ParseOpAttrJsonToMapInternal)

**Dependencies**:
- Uses ge::JsonFile (already included, line 24)
- Uses GELOGW (already available)

#### Modification 2.2: Add Impl::GetOpAttr method

**Location**: Impl class public section, after GetUserDesignateShapeOrder (after line 441)

**Code**: See Step 1.2 above

**Dependencies**:
- Uses run_model_info_.op_attr_json (already populated)
- Uses has_model_ (existing field)
- Calls ParseOpAttrJsonToMapInternal (new helper)

#### Modification 2.3: Add Om2ModelExecutor::GetOpAttr wrapper

**Location**: After GetUserDesignateShapeOrder wrapper (after line 638)

**Code**: See Step 1.4 above

**Dependencies**: None (simple delegation)

---

### File 3: model.cpp

**Path**: `/home/wuzheng/workspace/ge/api/acl/acl_model/model/model.cpp`

**Change Type**: Replace parsing logic with executor call

**Location**: Lines 2140-2143 (PopulateDescFromOm2Data function)

**Modification**: See Step 2.1 above

**Impact Analysis**:
- Uses temp_executor which is already created (line 2054)
- temp_executor has op_attr_json populated (ParseModel flow)
- Maintains same result in modelDesc->opAttrValueMap
- Improves code organization (uses executor API)

---

## Error Handling Strategy

### Error Cases and Handling

| Scenario | Current Behavior | New Behavior | Status Code |
|----------|------------------|--------------|-------------|
| op_attr.json missing | Returns empty JSON {} | Impl::op_attr_json initialized to empty object | ge::SUCCESS |
| Invalid JSON syntax | Returns empty JSON {} | IsValid() returns false, Impl returns empty map | ge::SUCCESS |
| Empty JSON {} | Parses to empty map | Parses to empty map | ge::SUCCESS |
| Valid JSON with attrs | Parses to map | Parses to map | ge::SUCCESS |
| has_model_ false | N/A | GE_ASSERT_TRUE fails | ge::FAILED |

**Key Principle**: Empty/invalid op_attr.json is NOT an error - it's a valid case (no attributes)

### Error Logging

**Log Levels**:
- Invalid JSON root type: `GELOGW` (warning, not error)
- Failed to serialize value: `GELOGW` (warning, skip entry)
- Missing op_attr.json: `GELOGW` (warning, use empty)

**Consistency**: Matches ACL behavior (lines 1960, 1967-1968, 1982, 2029)

---

## Testing Strategy

### Unit Test Design

**Test File**: Add tests to existing test suite (possibly acl_model_unittest.cpp or new om2_executor_unittest.cpp)

#### Test Case 1: Valid op_attr.json

**Setup**:
- Create mock OM2 with valid op_attr.json
- Executor loads model with op_attr.json

**Test**:
```cpp
std::map<std::string, std::map<std::string, std::string>> op_attr_map;
ge::Status ret = executor->GetOpAttr(op_attr_map);
ASSERT_EQ(ret, ge::SUCCESS);
ASSERT_FALSE(op_attr_map.empty());
ASSERT_TRUE(op_attr_map.count("Conv_1") > 0);
ASSERT_TRUE(op_attr_map["Conv_1"].count("_datadump_original_op_names") > 0);
```

#### Test Case 2: Missing op_attr.json

**Setup**:
- Create mock OM2 without op_attr.json file
- Executor loads model (op_attr_json initialized to empty object)

**Test**:
```cpp
std::map<std::string, std::map<std::string, std::string>> op_attr_map;
ge::Status ret = executor->GetOpAttr(op_attr_map);
ASSERT_EQ(ret, ge::SUCCESS);  // Empty is valid
ASSERT_TRUE(op_attr_map.empty());
```

#### Test Case 3: Invalid JSON syntax

**Setup**:
- Create mock OM2 with malformed op_attr.json
- Executor loads model (IsValid() false)

**Test**:
```cpp
std::map<std::string, std::map<std::string, std::string>> op_attr_map;
ge::Status ret = executor->GetOpAttr(op_attr_map);
ASSERT_EQ(ret, ge::SUCCESS);  // Invalid is handled gracefully
ASSERT_TRUE(op_attr_map.empty());
```

#### Test Case 4: Integration with ACL

**Setup**:
- Mock OM2 model file with op_attr.json
- Call aclmdlGetDescFromFile

**Test**:
```cpp
aclmdlDesc *desc = aclmdlCreateDesc();
aclError ret = aclmdlGetDescFromFile(desc, "test.om2");
ASSERT_EQ(ret, ACL_SUCCESS);
ASSERT_FALSE(desc->opAttrValueMap.empty());
// Verify GetOpAttr can read from populated desc
const char *value = aclmdlGetOpAttr(desc, "Conv_1", ACL_ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES);
ASSERT_NE(value, nullptr);
```

### Test Coverage Goals

- Unit test coverage: >95% for GetOpAttr implementation
- Integration test coverage: Validate ACL end-to-end flow
- Negative testing: Invalid JSON, missing file, malformed structure
- Edge cases: Empty map, large map, special characters in values

---

## Implementation Sequence

### Task Breakdown

**Task 1**: Add method declaration (om2_model_executor.h)
- Complexity: Low
- Risk: Low
- Dependencies: None

**Task 2**: Add parsing helper (om2_model_executor.cc anonymous namespace)
- Complexity: Medium
- Risk: Low (copy existing logic)
- Dependencies: None

**Task 3**: Add Impl::GetOpAttr implementation
- Complexity: Low
- Risk: Low
- Dependencies: Task 2

**Task 4**: Add public wrapper method
- Complexity: Low
- Risk: Low
- Dependencies: Task 3

**Task 5**: Modify ACL PopulateDescFromOm2Data
- Complexity: Low
- Risk: Medium (integration change)
- Dependencies: Task 4

**Task 6**: Add unit tests
- Complexity: Medium
- Risk: Low
- Dependencies: Task 4

**Task 7**: Add integration tests
- Complexity: Medium
- Risk: Low
- Dependencies: Task 5

### Recommended Execution Order

1. Tasks 1-4 (Om2ModelExecutor changes) - Single commit
2. Task 5 (ACL integration) - Separate commit
3. Task 6-7 (Testing) - Separate commits

### Git Commit Strategy

**Commit 1**: Om2ModelExecutor GetOpAttr implementation
```bash
git add inc/framework/runtime/om2_model_executor.h runtime/om2/om2_model_executor.cc
git commit -m "feat(om2): add GetOpAttr method to Om2ModelExecutor"
```

**Commit 2**: ACL integration
```bash
git add api/acl/acl_model/model/model.cpp
git commit -m "refactor(acl): use Om2ModelExecutor::GetOpAttr in PopulateDescFromOm2Data"
```

**Commit 3**: Unit tests
```bash
git add tests/...
git commit -m "test(om2): add unit tests for GetOpAttr method"
```

---

## Code Quality Considerations

### Code Review Checklist

- [ ] Method signature follows existing pattern (const, output param)
- [ ] Error handling uses GE_ASSERT macros
- [ ] Log messages use consistent prefix "[OM2]"
- [ ] No memory leaks (no new allocations)
- [ ] Thread safety (const method, no mutable state)
- [ ] Code duplication minimized (helper function)
- [ ] Documentation added (method comment)

### Performance Considerations

**Parsing Overhead**:
- JSON parsing on every call (acceptable for low frequency)
- nlohmann::json library efficient for small files
- No caching needed (small data, infrequent calls)

**Memory Usage**:
- Temporary map created on stack
- Map copied to output parameter (standard pattern)
- No additional heap allocation in Impl

### Maintainability

**Code Comments**:
```cpp
/**
 * Get operator attributes from op_attr.json
 * @param op_attr_map Output: map[op_name][attr_name] = JSON serialized value
 * @return ge::SUCCESS (empty map if no attributes or invalid JSON)
 */
ge::Status GetOpAttr(std::map<std::string, std::map<std::string, std::string>> &op_attr_map) const;
```

**Future Extensions**:
- Can add caching if performance becomes issue
- Can support more attribute types (current: LIST_STRING)
- Can add selective attribute filtering

---

## Potential Challenges and Mitigations

### Challenge 1: ParseOpAttrJsonToMap Logic Duplication

**Risk**: Two implementations (ACL and OM2) could diverge

**Mitigation**:
- Copy logic exactly (verified by code review)
- Document in comments that logic matches ACL
- Consider future refactoring to shared utility

### Challenge 2: Integration Testing Complexity

**Risk**: Mocking OM2 executor in ACL tests may be difficult

**Mitigation**:
- Use existing test infrastructure (acl_stub.h pattern)
- Focus on unit tests first
- Integration tests can use real OM2 files

### Challenge 3: Backward Compatibility

**Risk**: Changing ACL parsing flow might break existing behavior

**Mitigation**:
- Executor-based approach produces identical map
- Same error handling (empty map for invalid)
- Unit tests verify output equivalence

### Challenge 4: Empty Executor Scenario

**Risk**: temp_executor in PopulateDescFromOm2Data might not have op_attr_json

**Analysis**: Verified ParseModel flow (lines 245-277) calls ParseArchiveFiles (line 274) which loads op_attr.json (lines 302-315). LoadOm2ExecutorFromData calls ParseModel (line 692). Therefore, temp_executor GUARANTEED to have op_attr_json populated.

**Mitigation**: None needed - design is correct

---

## Summary

### Key Design Points

1. **Add const getter method GetOpAttr to Om2ModelExecutor** following existing pattern
2. **Implement parsing logic in Impl class** using adapted ACL logic
3. **Replace ACL direct parsing with executor call** for cleaner architecture
4. **Handle invalid/empty JSON gracefully** returning empty map (not error)
5. **Add comprehensive unit and integration tests**

### Benefits

- **Code organization**: Centralizes OM2 attribute handling in executor
- **Maintainability**: Single parsing logic location
- **Consistency**: Follows established getter method pattern
- **Testability**: Executor method easier to unit test
- **Extensibility**: Future attributes can use same API

### Implementation Estimate

- **Complexity**: Medium (requires understanding parsing logic and integration)
- **Lines of Code**: ~100 lines (helper + impl + wrapper + ACL change)
- **Time Estimate**: 2-4 hours for implementation + testing
- **Risk Level**: Low-Medium (well-understood pattern, verified dependencies)

---

## Appendix: Code Snippets Reference

### Reference A: Existing Getter Pattern (GetDynamicBatchInfo)

```cpp
// Header (line 49)
ge::Status GetDynamicBatchInfo(std::vector<std::vector<int64_t>> &dynamic_batch_info, int32_t &dynamic_type) const;

// Impl (lines 410-415)
ge::Status GetDynamicBatchInfo(std::vector<std::vector<int64_t>> &dynamic_batch_info, int32_t &dynamic_type) const {
  GE_ASSERT_TRUE(has_model_);
  GE_ASSERT_SUCCESS(GetModelJsonValue("dynamic_batch_info", dynamic_batch_info, run_model_info_.model_meta_json));
  GE_ASSERT_SUCCESS(GetModelJsonValue("dynamic_type", dynamic_type, run_model_info_.model_meta_json));
  return ge::SUCCESS;
}

// Wrapper (lines 631-634)
ge::Status Om2ModelExecutor::GetDynamicBatchInfo(std::vector<std::vector<int64_t>> &dynamic_batch_info,
                                                 int32_t &dynamic_type) const {
  return impl_->GetDynamicBatchInfo(dynamic_batch_info, dynamic_type);
}
```

### Reference B: op_attr.json Loading Logic (Verified)

```cpp
// ParseArchiveFiles (lines 302-315)
if (IsFileNameEndsWith(file_name, "op_attr.json")) {
  auto buff_data = archive.ExtractToMem(file_name, buff_size);
  if (buff_data == nullptr || buff_size == 0U) {
    GELOGW("[OM2] op_attr.json not found, using empty json content.");
    run_model_info_.op_attr_json = ge::JsonFile(ge::JsonFile::json::object());
  } else {
    run_model_info_.op_attr_json = ge::JsonFile(buff_data.get(), buff_size);
    if (!run_model_info_.op_attr_json.IsValid()) {
      GELOGW("[OM2] op_attr.json is not valid, using empty json content.");
      run_model_info_.op_attr_json = ge::JsonFile(ge::JsonFile::json::object());
    }
  }
  continue;
}
```

**Verification**: This code is already executed during ParseModel, which is called by LoadOm2ExecutorFromData (line 692), which is used by PopulateDescFromOm2Data (line 2054). Therefore, temp_executor GUARANTEED to have op_attr_json populated.

---

## Critical Files for Implementation

### Primary Implementation Files

1. **`/home/wuzheng/workspace/ge/inc/framework/runtime/om2_model_executor.h`**
   - Role: Add method declaration
   - Modification: Single line addition (method signature)
   - Complexity: Low

2. **`/home/wuzheng/workspace/ge/runtime/om2/om2_model_executor.cc`**
   - Role: Core implementation (helper + Impl method + wrapper)
   - Modification: Three additions (helper, impl, wrapper)
   - Complexity: Medium
   - Key: Adapt ACL parsing logic (lines 1973-2034 from model.cpp)

3. **`/home/wuzheng/workspace/ge/api/acl/acl_model/model/model.cpp`**
   - Role: Integration point (replace direct parsing)
   - Modification: Replace lines 2140-2143 with executor call
   - Complexity: Low-Medium
   - Key: Use temp_executor->GetOpAttr() instead of ExtractOpAttrJsonFromOm2

### Reference Files (Read-Only)

4. **`/home/wuzheng/workspace/ge/api/acl/acl_model/model/model.cpp` (lines 1973-2034)**
   - Role: Source for parsing logic adaptation
   - Usage: Copy ParseOpAttrJsonToMap logic to OM2 helper

5. **`/home/wuzheng/workspace/ge/base/common/helper/om2/json_file.h`**
   - Role: API reference for ge::JsonFile class
   - Usage: Understand IsValid(), Raw(), Get() methods

### Testing Files (To Be Created/Modified)

6. **`/home/wuzheng/workspace/ge/tests/.../om2_executor_unittest.cpp`** (or existing test file)
   - Role: Unit test coverage
   - Modification: Add test cases for GetOpAttr

---

## Next Steps

1. Review this design with team
2. Implement Task 1-4 (Om2ModelExecutor changes)
3. Implement Task 5 (ACL integration)
4. Add unit tests (Task 6)
5. Add integration tests (Task 7)
6. Code review and commit
7. Update documentation

---

**Document Version**: 1.0  
**Status**: Design Complete - Ready for Implementation  
**Next Action**: Team review and implementation approval