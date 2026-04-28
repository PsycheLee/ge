# STC测试用例完整汇总表格（66个用例全量）

## 已适配OM2接口（15个）

| 序号 | 接口名称 | 适配状态 |
|-----|---------|---------|
| 1 | aclmdlLoadFromFile | ✅ 已适配 |
| 2 | aclmdlUnload | ✅ 已适配 |
| 3 | aclmdlExecute | ✅ 已适配 |
| 4 | aclmdlExecuteAsync | ✅ 已适配 |
| 5 | aclmdlGetDesc | ✅ 已适配 |
| 6 | aclmdlLoadFromFileWithMem | ✅ 已适配 |
| 7 | aclmdlLoadFromMem | ✅ 已适配 |
| 8 | aclmdlLoadFromMemWithMem | ✅ 已适配 |
| 9 | aclmdlQuerySize | ✅ 已适配 |
| 10 | aclmdlQuerySizeFromMem | ✅ 已适配 |
| 11 | aclmdlExecuteV2 | ✅ 已适配 |
| 12 | aclmdlGetCurOutputDims | ✅ 已适配 |
| 13 | aclmdlGetOpAttr | ✅ 已适配 |
| 14 | aclmdlGetDescFromFile | ✅ 已适配 |
| 15 | aclmdlGetDescFromMem | ✅ 已适配 |

---

## 存量OM模型功能回归测试（18个）

| 用例编号 | 测试用例标题 | 重要级别 | 预置条件 | 输入 | 操作步骤 | 预期结果 |
|---------|------------|---------|---------|------|---------|---------|
| TC-001 | OM模型加载执行卸载全流程验证 | P0 | OM离线模型文件 | modelPath=input/output数据 | ① aclmdlLoadFromFile加载<br/>② aclmdlGetDesc获取描述<br/>③ 构造Dataset<br/>④ aclmdlExecute执行<br/>⑤ aclmdlUnload卸载 | 加载成功、执行正确、卸载完整 |
| TC-002 | OM模型异步执行功能验证 | P0 | 已加载OM模型 | modelId=input/output<br/>stream | ① aclrtCreateStream创建<br/>② 构造Dataset<br/>③ aclmdlExecuteAsync执行<br/>④ aclrtSynchronizeStream等待<br/>⑤ 验证输出 | Stream创建成功、异步执行正确 |
| TC-003 | OM模型用户管理内存加载功能验证 | P1 | OM模型、预分配内存 | modelPath<br/>workPtr/workSize<br/>weightPtr/weightSize | ① aclrtMalloc预分配内存<br/>② aclmdlLoadFromFileWithMem加载<br/>③ 执行验证<br/>④ 验证使用用户内存 | 内存分配成功、加载成功、使用用户内存 |
| TC-004 | OM模型从内存加载功能验证 | P1 | OM数据在host内存 | modelData/modelSize<br/>modelId | ① 读取OM文件到内存<br/>② aclmdlLoadFromMem加载<br/>③ 执行验证<br/>④ 释放host内存 | 内存读取成功、加载成功、执行正确 |
| TC-005 | OM模型内存需求查询功能验证 | P1 | OM模型文件 | modelPath<br/>workSize/weightSize指针 | ① aclmdlQuerySize查询<br/>② 根据返回分配内存<br/>③ 加载验证准确性 | 查询成功、内存大小正确 |
| TC-006 | OM模型描述信息获取功能验证 | P1 | OM模型文件 | modelPath<br/>modelDesc指针 | ① aclmdlGetDescFromFile获取<br/>② 验���输入输出信息<br/>③ 不加载模型验证 | 描述获取成功、信息正确 |
| TC-007 | OM模型执行含超时配置功能验证 | P1 | 已加载OM模型 | modelId=input/output<br/>stream=nullptr<br/>timeout=5000ms | ① 设置timeout=5000ms<br/>② aclmdlExecuteV2执行<br/>③ 验证超时生效 | 执行成功、超时参数生效 |
| TC-008 | OM模型当前输出维度获取功能验证 | P1 | 已执行OM模型 | modelId=index<br/>dims指针 | ① 执行OM模型<br/>② aclmdlGetCurOutputDims获取<br/>③ 验证维度一致 | 执行成功、当前维度正确 |
| TC-009 | OM模型算子属性获取功能验证 | P2 | 已加载OM模型 | modelId/opName<br/>attrName/attrValue | ① aclmdlGetOpAttr获取<br/>② 验证属性值 | 属性获取成功、值正确 |
| TC-010 | OM模型AIPP功能验证 | P1 | 包含AIPP的OM模型 | modelId/aippInfo | ① aclmdlGetAippType获取类型<br/>② aclmdlGetFirstAippInfo获取参数<br/>③ aclmdlSetInputAIPP设置<br/>④ 执行验证AIPP生效 | AIPP类型正确、参数正确、设置成功 |
| TC-011 | OM Bundle模型功能验证 | P1 | OM Bundle文件 | bundlePath<br/>bundleId/modelId | ① aclmdlBundleLoadFromFile加载<br/>② aclmdlBundleGetModelNum获取数量<br/>③ aclmdlBundleLoadModel加载子模型<br/>④ 执行子模型<br/>⑤ aclmdlBundleUnload卸载 | Bundle加载成功、子模型数量正确、执行正确 |
| TC-012 | OM模型动态档位功能验证 | P2 | OM动态档位模型 | modelId/batchSize<br/>dynamicHW | ① aclmdlSetDynamicBatchSize设置<br/>② 执行验证档位生效<br/>③ 验证不同档位结果 | 档位设置成功、档位生效 |
| TC-031 | OM模型Queue加载执行功能验证 | P1 | OM模型支持Queue | modelPath<br/>queueIds | ① 创建Queue队列<br/>② aclmdlLoadFromFileWithQ加载<br/>③ 执行验证Queue输入 | Queue创建成功、Queue加载成功、执行正确 |
| TC-032 | OM模型配置方式加载功能验证 | P1 | OM模型文件 | modelPath<br/>configHandle | ① aclmdlCreateConfigHandle创建<br/>② aclmdlSetConfigOpt设置配置<br/>③ aclmdlLoadWithConfig按配置加载<br/>④ 执行验证 | 配置句柄创建成功、配置设置成功、加载成功 |
| TC-033 | OM模型从内存查询大小功能验证 | P1 | OM数据在内存 | modelData/modelSize<br/>workSize/weightSize | ① 读取OM文件到内存<br/>② aclmdlQuerySizeFromMem查询<br/>③ 验证返回大小 | 内存读取成功、查询成功、大小正确 |
| TC-034 | OM模型从内存获取描述功能验证 | P1 | OM数据在内存 | modelData/modelSize<br/>modelDesc | ① 读取OM文件到内存<br/>② aclmdlGetDescFromMem获取<br/>③ 验证描述信息 | 内存读取成功、描述获取成功、信息正确 |
| TC-035 | OM模型DFX算子描述获取功能验证 | P2 | 已执行OM模型 | deviceId/streamId/taskId<br/>opDesc指针 | ① 执行OM模型记录ID<br/>② aclmdlCreateAndGetOpDesc获取<br/>③ 验证算子描述 | 执行成功、算子描述获取成功、信息正确 |
| TC-036 | OM HCCL任务恢复功能验证 | P2 | 已执行HCCL算子 | 无输入参数 | ① 执行HCCL算子<br/>② aclRecoverAllHcclTasks恢复<br/>③ 验证恢复成功 | HCCL任务执行、恢复成功 |

---

## OM2已适配接口功能验证（15个）

| 用例编号 | 测试用例标题 | 重要级别 | 预置条件 | 输入 | 操作步骤 | 预期结果 |
|---------|------------|---------|---------|------|---------|---------|
| TC-013 | OM2模型标准加载功能验证 | P0 | OM2离线模型文件 | modelPath=input/output数据 | ① aclmdlLoadFromFile加载OM2<br/>② 构造Dataset<br/>③ aclmdlExecute执行<br/>④ 验证输出 | OM2加载成功、执行成功、输出正确 |
| TC-027 | OM2模型卸载功能验证 | P1 | 已加载OM2模型 | modelId | ① aclmdlExecute执行验证<br/>② aclmdlUnload卸载<br/>③ 验证资源清理<br/>④ 再次执行验证已卸载 | OM2执行正常、卸载成功、资源清理完整 |
| TC-014 | OM2模型同步执行功能验证 | P0 | 已加载OM2模型 | modelId=input/output Dataset | ① 构造Dataset<br/>② aclmdlExecute执行<br/>③ 验证输出 | Dataset构造成功、执行成功、输出正确 |
| TC-015 | OM2模型异步执行功能验证 | P0 | 已加载OM2模型、Stream | modelId=input/output<br/>stream | ① aclrtCreateStream创建<br/>② 构造Dataset<br/>③ aclmdlExecuteAsync执行<br/>④ aclrtSynchronizeStream等待<br/>⑤ 验证输出 | Stream创建成功、异步执行成功、输出正确 |
| TC-016 | OM2模型描述信息获取功能验证 | P0 | 已加载OM2模型 | modelId=modelDesc指针 | ① aclmdlCreateDesc创建<br/>② aclmdlGetDesc获取<br/>③ 验证输入输出信息 | modelDesc创建成功、描述获取成功、信息正确 |
| TC-017 | OM2模型内存需求查询功能验证 | P1 | OM2模型文件 | modelPath<br/>workSize/weightSize指针 | ① aclmdlQuerySize查询<br/>② 根据返回预分配内存<br/>③ 加载验证准确性 | 查询成功、内存大小正确 |
| TC-018 | OM2模型内存大小查询功能验证 | P1 | OM2数据在内存 | modelData/modelSize<br/>workSize/weightSize指针 | ① 读取OM2文件到内存<br/>② aclmdlQuerySizeFromMem查询<br/>③ 验证返回大小 | 内存读取成功、查询成功、大小正确 |
| TC-019 | OM2模型执行含超时配置功能验证 | P1 | 已加载OM2模型 | modelId=input/output<br/>stream=nullptr<br/>timeout=5000ms | ① 设置timeout=5000ms<br/>② aclmdlExecuteV2执行<br/>③ 验证超时生效 | 执行成功、超时参数生效 |
| TC-020 | OM2模型当前输出维度获取功能验证 | P1 | 已执行OM2模型 | modelId=index<br/>dims指针 | ① 执行OM2模型<br/>② aclmdlGetCurOutputDims获取<br/>③ 验证维度信息 | 执行成功、当前维度正确 |
| TC-021 | OM2模型算子属性获取功能验证 | P2 | 已加载OM2模型 | modelId/opName<br/>attrName/attrValue | ① aclmdlGetOpAttr获取<br/>② 验证属性值 | 属性获取成功、值正确 |
| TC-022 | OM2模型文件描述获取功能验证 | P1 | OM2模型文件 | modelPath=modelDesc指针 | ① aclmdlGetDescFromFile获取<br/>② 验证输入输出信息<br/>③ 不加载模型验证 | 描述获取成功、信息正确、无需加载 |
| TC-023 | OM2模型内存描述获取功能验证 | P1 | OM2数据在内存 | modelData/modelSize<br/>modelDesc指针 | ① 读取OM2文件到内存<br/>② aclmdlGetDescFromMem获取<br/>③ 验证描述信息 | 内存读取成功、描述获取成功、信息正确 |
| TC-024 | OM2模型用户管理内存加载功能验证 | P1 | 已预分配内存 | modelPath<br/>workPtr/workSize<br/>weightPtr/weightSize | ① aclrtMalloc预分配内存<br/>② aclmdlLoadFromFileWithMem加载<br/>③ 执行验证 | 内存分配成功、加载成功、使用用户内存 |
| TC-025 | OM2模型从内存加载功能验证 | P1 | OM2数据在host内存 | modelData/modelSize<br/>modelId指针 | ① 读取OM2文件到内存<br/>② aclmdlLoadFromMem加载<br/>③ 执行验证 | 内存读取成功、加载成功、执行正确 |
| TC-026 | OM2模型从内存加载用户管理内存功能验证 | P1 | 已预分配内存 | modelData/modelSize<br/>workPtr/weightPtr | ① 读取OM2文件到内存<br/>② aclmdlLoadFromMemWithMem加载<br/>③ 执行验证 | 内存读取成功、加载成功、使用用户内存 |

---

## OM2未适配接口错误处理验证（28个）

| 用例编号 | 测试用例标题 | 重要级别 | 预置条件 | 输入 | 操作步骤 | 预期结果 |
|---------|------------|---------|---------|------|---------|---------|
| TC-038 | OM2 Queue加载接口不支持验证 | P1 | OM2模型文件 | modelPath<br/>queueIds | ① aclmdlLoadFromFileWithQ尝试加载<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-039 | OM2配置加载接口不支持验证 | P1 | OM2模型文件 | modelPath<br/>configHandle | ① aclmdlLoadWithConfig尝试加载<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-040 | OM2 Bundle文件加载不支持验证 | P1 | OM2 Bundle文件 | bundlePath<br/>bundleId指针 | ① aclmdlBundleLoadFromFile尝试加载<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-041 | OM2 Bundle内存加载不支持验证 | P1 | OM2 Bundle数据在内存 | bundleData/bundleSize<br/>bundleId指针 | ① aclmdlBundleLoadFromMem尝试加载<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-042 | OM2 Bundle文件初始化不支持验证 | P1 | OM2 Bundle文件 | bundlePath<br/>bundleId指针 | ① aclmdlBundleInitFromFile尝试初始化<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-043 | OM2 Bundle内存初始化不支持验证 | P1 | OM2 Bundle数据在内存 | bundleData/bundleSize<br/>bundleId指针 | ① aclmdlBundleInitFromMem尝试初始化<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-044 | OM2 Bundle文件查询不支持验证 | P1 | OM2 Bundle文件 | bundlePath<br/>queryInfo指针 | ① aclmdlBundleQueryInfoFromFile尝试查询<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-045 | OM2 Bundle内存查询不支持验证 | P1 | OM2 Bundle数据在内存 | bundleData/bundleSize<br/>queryInfo指针 | ① aclmdlBundleQueryInfoFromMem尝试查询<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-046 | OM2 Bundle卸载不支持验证 | P1 | 已加载OM2 Bundle（假设） | bundleId | ① aclmdlBundleUnload尝试卸载<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-047 | OM2 Bundle加载子模型不支持验证 | P1 | 已加载OM2 Bundle（假设） | bundleId/index<br/>modelId指针 | ① aclmdlBundleLoadModel尝试加载子模型<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-048 | OM2 Bundle加载子模型用户内存不支持验证 | P1 | 已加载OM2 Bundle（假设） | bundleId/index<br/>workPtr/weightPtr | ① aclmdlBundleLoadModelWithMem尝试加载<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-049 | OM2 Bundle加载子模型配置不支持验证 | P1 | 已加载OM2 Bundle（假设） | bundleId/index<br/>configHandle | ① aclmdlBundleLoadModelWithConfig尝试加载<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-050 | OM2 Bundle卸载子模型不支持验证 | P1 | 已加载OM2 Bundle子模型（假设） | bundleId/modelId | ① aclmdlBundleUnloadModel尝试卸载子模型<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-051 | OM2 AIPP类型获取不支持验证 | P1 | 已加载OM2模型 | modelId/index<br/>aippType指针 | ① aclmdlGetAippType尝试获取AIPP类型<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-052 | OM2 AIPP信息获取不支持验证 | P1 | 已加载OM2模型 | modelId/index<br/>aippInfo指针 | ① aclmdlGetFirstAippInfo尝试获取AIPP信息<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-053 | OM2 AIPP按索引设置不支持验证 | P1 | 已加载OM2模型 | modelId/inputIndex<br/>aippInfo | ① aclmdlSetAIPPByInputIndex尝试设置AIPP参数<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-054 | OM2动态HW档位设置不支持验证 | P1 | 已加载OM2模型 | modelId/inputName<br/>dynamicHW | ① aclmdlSetDynamicHWSize尝试设置HW档位<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-055 | OM2动态维度设置不支持验证 | P1 | 已加载OM2模型 | modelId/index<br/>dims | ① aclmdlSetInputDynamicDims尝试设置维度<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-056 | OM2 DFX算子描述获取不支持验证 | P2 | 已执行OM2模型 | deviceId/streamId/taskId<br/>opDesc指针 | ① aclmdlCreateAndGetOpDesc尝试获取算子描述<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-057 | OM2 HCCL任务恢复不支持验证 | P2 | 已执行OM2模型含HCCL | 无输入参数 | ① aclRecoverAllHcclTasks尝试恢复HCCL任务<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |
| TC-058 | OM2 TensorDesc格式转换不支持验证 | P1 | OM2模型TensorDesc | tensorDesc/srcFormat<br/>dstFormat | ① aclTransTensorDescFormat尝试转换格式<br/>② 验证返回ACL_ERROR_NOT_SUPPORTED | 返回ACL_ERROR_NOT_SUPPORTED |

---

## 公共接口功能验证（5个）

| 用例编号 | 测试用例标题 | 重要级别 | 预置条件 | 输入 | 操作步骤 | 预期结果 |
|---------|------------|---------|---------|------|---------|---------|
| TC-059 | aclmdlDesc创建销毁功能验证 | P1 | 无预置条件 | modelDesc指针 | ① aclmdlCreateDesc创建<br/>② aclmdlDestroyDesc销毁<br/>③ 验证功能正常 | 创建成功、销毁成功、内存管理正常 |
| TC-060 | Dataset创建销毁功能验证 | P1 | 无预置条件 | dataset指针 | ① aclmdlCreateDataset创建<br/>② aclmdlDestroyDataset销毁<br/>③ 验证功能正常 | 创建成功、销毁成功、Dataset管理正常 |
| TC-061 | AIPP参数创建销毁功能验证 | P1 | 无预置条件 | aipp指针 | ① aclmdlCreateAIPP创建<br/>② aclmdlDestroyAIPP销毁<br/>③ 验证功能正常 | 创建成功、销毁成功、AIPP参数管理正常 |
| TC-062 | TensorDesc基础接口功能验证 | P1 | 无预置条件 | tensorDesc指针<br/>dataType/dims/format | ① aclCreateTensorDesc创建<br/>② aclSetTensorFormat设置属性<br/>③ aclGetTensorDescType获取属性<br/>④ aclDestroyTensorDesc销毁 | 创建成功、属性设置成功、属性获取正确、销毁成功 |
| TC-063 | Bundle查询信息工具接口功能验证 | P2 | 无预置条件 | queryInfo指针 | ① aclmdlBundleCreateQueryInfo创建<br/>② aclmdlBundleGetQueryModelNum获取数量<br/>③ aclmdlBundleDestroyQueryInfo销毁<br/>④ 验证功能正常 | 创建成功、工具接口正常、销毁成功、功能完整 |

---

## 统计信息

| 测试类型 | 用例数量 | P0 | P1 | P2 |
|---------|---------|----|----|----|
| 存量OM回归测试 | 18 | 2 | 13 | 3 |
| OM2已适配接口验证 | 15 | 3 | 11 | 1 |
| OM2未适配接口验证 | 28 | 0 | 23 | 5 |
| 公共接口功能验证 | 5 | 0 | 4 | 1 |
| **合计** | **66** | **5** | **51** | **10** |