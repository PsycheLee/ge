---
name: gitcode-pipeline
description: 触发 GitCode PR 流水线，并循环查询流水线状态直到完成。当用户提到触发流水线、查看流水线状态、等待流水线结果、流水线失败时自动使用此 skill。
---

# GitCode Pipeline Skill

## 工作流程

### 1. 触发流水线

在 PR 页面添加评论（评论内容为 `compile` ）即可触发流水线：

```bash
curl -s -X POST \
  -H "private-token: $GITCODE_API_TOKEN" \
  -H "Content-Type: application/json" \
  "https://gitcode.com/api/v5/repos/${owner}/${repo}/merge_requests/${PR_NUMBER}/notes" \
  -d '{"body": "compile"}'
```

### 2. 循环查询流水线状态

触发后，每隔 60 秒查询一次流水线状态，直到流水线完成（success/failed/canceled）。

**查询命令**：

```bash
curl -s "https://gitcode.com/api/v5/repos/${owner}/${repo}/merge_requests/${PR_NUMBER}/pipeline?access_token=${GITCODE_API_TOKEN}"
```

**解析响应**：

```bash
# 提取关键信息
pipeline_id=$(echo "$resp" | jq -r '.content[0].id')
status=$(echo "$resp" | jq -r '.content[0].status')
stages=$(echo "$resp" | jq -r '.content[0].stages[] | "\(.name):\(.status)"')
```

**状态显示格式**（简洁输出）：

```
流水线 #505783 | 状态: RUNNING | 已运行: 3分钟
阶段进度:
  ✅ 获取pr文件: COMPLETED
  🔄 子流水线: RUNNING
  ⏳ 后处理阶段: INIT
任务统计: 6个任务 | 2个完成 | 3个运行中 | 1个未开始
```

**循环逻辑**：

```bash
while true; do
  resp=$(curl -s "https://gitcode.com/api/v5/repos/${owner}/${repo}/merge_requests/${PR_NUMBER}/pipeline?access_token=${GITCODE_API_TOKEN}")
  status=$(echo "$resp" | jq -r '.content[0].status')

  if [[ "$status" == "success" || "$status" == "failed" || "$status" == "canceled" ]]; then
    break
  fi

  # 显示当前状态
  display_status "$resp"

  sleep 60
done
```

### 3. 流水线完成后的处理

#### 3.1 成功

```
✅ 流水线 #505783 通过！
   耗时: 11分钟
   所有阶段: 3/3 通过
```

#### 3.2 失败 - 获取失败任务日志

当流水线状态为 `failed` 时，按以下步骤获取失败原因：

**步骤 1**: 获取 REPORT PIPELINE 的 `pipeline_id` 和 `pipeline_run_id`

```bash
curl -s "https://gitcode.com/api/v5/repos/${owner}/${repo}/merge_requests/${PR_NUMBER}/pipeline?access_token=${GITCODE_API_TOKEN}&type=report_pipeline"
```

响应中包含：
- `pipeline_id`: UUID 格式，如 `c85338dd05464b82b0a098dacc32415d`
- `pipeline_run_id`: UUID 格式，如 `b4ec5188566b4810b97c5069384e08c4`
- `pipeline_detail`: JSON 字符串

**步骤 2**: 获取流水线详情（包含所有任务列表）

```bash
curl -s -X POST \
  "https://gitcode.com/api/v5/repos/${owner}/${repo}/pipelines/${pipeline_id}/pipeline-runs/detail?access_token=${GITCODE_API_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline_detail": "<pipeline_detail 字段值>",
    "pipeline_run_id": "<pipeline_run_id>"
  }'
```

**步骤 3**: 从响应中提取失败任务的 `job_run_id`

```bash
# 提取所有 FAILED 状态的 job_run_id
jq -r '.stages[].jobs[] | select(.status == "FAILED") | .id'
```

**步骤 4**: 获取失败任务的日志

```bash
curl -s -X POST \
  "https://gitcode.com/api/v5/repos/${owner}/${repo}/pipelines/${pipeline_id}/pipeline-runs/${pipeline_run_id}/jobs/${job_run_id}/logs?access_token=${GITCODE_API_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline_detail": "<pipeline_detail 字段值>"
  }'
```

日志在响应的 `.log` 字段中。

**步骤 5**: 判断日志类型并下钻

获取日志后，**必须判断日志内容类型**：

- **框架轮询日志**：日志内容全是 `queryNewPipelineStatus`、`Start to get the task status` 等，末尾有 `COCT.1140002.450,任务执行失败`。这说明该任务是**触发子流水线**的任务，实际失败原因在子流水线内部。
- **实际执行日志**：日志包含编译错误、测试失败、代码告警等具体内容。可以直接分析。

**如果是框架轮询日志，需要下钻子流水线**：

1. 从该任务的日志中提取子流水线 `pipelineRunId`，日志中会有类似这样的行：
   ```
   trigger new pipeline successfully, pipelineRunId:834baefcb4b54c438af830c8ff963ade
   ```

2. 用同一个 `pipeline_detail` 和子流水线的 `pipelineRunId` 获取子流水线详情：
   ```bash
   curl -s -X POST \
     "https://gitcode.com/api/v5/repos/${owner}/${repo}/pipelines/${pipeline_id}/pipeline-runs/detail?access_token=${GITCODE_API_TOKEN}" \
     -H "Content-Type: application/json" \
     -d '{
       "pipeline_detail": "<pipeline_detail 字段值>",
       "pipeline_run_id": "<子流水线 pipelineRunId>"
     }'
   ```

3. 从子流水线详情中提取失败任务的 `job_run_id`：
   ```bash
   jq -r '.stages[].jobs[] | select(.status == "FAILED") | .id'
   ```

4. 获取子流水线失败任务的日志：
   ```bash
   curl -s -X POST \
     "https://gitcode.com/api/v5/repos/${owner}/${repo}/pipelines/${pipeline_id}/pipeline-runs/<子流水线 pipelineRunId>/jobs/<子流水线 job_run_id>/logs?access_token=${GITCODE_API_TOKEN}" \
     -H "Content-Type: application/json" \
     -d '{
       "pipeline_detail": "<pipeline_detail 字段值>"
     }'
   ```

5. 如果子流水线任务的日志**仍然是框架轮询日志**，重复上述步骤继续下钻，直到获取到实际执行日志。通常下钻 1-2 层即可。

**关键提示**：`compile`、`llt`、`static-check` 等任务通常都是触发子流水线的任务，它们的日志本身只是轮询框架日志，必须下钻才能看到实际编译/测试输出。

### 4. 分析日志并修复

拿到实际执行日志后（可能需要下钻子流水线），根据失败日志判断错误类型：

| 错误类型 | 处理方式 |
|----------|----------|
| 编译错误 | 修复代码后 push，然后重新触发流水线 |
| UT/ST 执行错误 | 修复代码或测试用例后 push，然后重新触发流水线 |
| 覆盖率不足 | 补充测试用例后 push，然后重新触发流水线 |
| 代码告警 | 评估是否为误报：误报则报告并停止，非误报则修复后 push 并重新触发 |
| 环境/基础设施错误 | 已知环境问题，报告用户后停止；或等待恢复后重试流水线 |
| 其他错误 | 分析日志后决定 |

**误报判断原则**：
- 已知的环境问题或工具链 bug
- 与本次修改无关的历史告警
- 静态分析工具的误判（如变量未使用但实际通过宏使用）

如果判断为误报，**立即停止修复尝试**，向用户报告：

```
⚠️ 流水线失败，但经分析为误报：
   任务: static-check
   告警: xxx
   原因: 与本次修改无关/已知误报
   建议: 忽略或联系维护人员
```

### 5. 重新触发并循环查询

修复代码并 push 后，**重复步骤 1-4**：触发流水线 → 循环查询状态 → 获取失败日志 → 分析并修复。

**循环直到流水线成功**，或确认失败原因需要用户介入（如设计变更、需求确认等）。

**流水线重试**（无需修改代码时）：
如果只是环境问题或偶发失败，可以直接重试流水线而无需 push 新代码：

```bash
curl -s -X POST \
  -H "private-token: $GITCODE_API_TOKEN" \
  -H "Content-Type: application/json" \
  "https://gitcode.com/api/v5/repos/${owner}/${repo}/merge_requests/${PR_NUMBER}/pipelines/retry" \
  -d '{"pipeline_detail": "{\"id\":<pipeline_id>}"}'
```

其中 `pipeline_id` 是失败流水线的 ID（如 `505782`）。

## 环境变量

需要设置 `GITCODE_API_TOKEN`：

```bash
export GITCODE_API_TOKEN="your_token_here"
```

## 仓库信息

从 git remote 提取 owner/repo：

```bash
repo_url=$(git remote get-url origin)
# 处理 SSH 和 HTTPS 格式
owner=$(echo $repo_url | sed 's|.*[:/]\([^/]*\)/\([^/]*\)\.git$|\1|')
repo=$(echo $repo_url | sed 's|.*[:/]\([^/]*\)/\([^/]*\)\.git$|\2|')
```
