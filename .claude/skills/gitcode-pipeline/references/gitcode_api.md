# GitCode 流水线 API 参考

## 基础信息

| 项目 | 说明 |
|------|------|
| Base URL | `https://gitcode.com` |
| 认证方式 | `access_token`（Query 参数）或 `private-token`（Header） |
| 数据格式 | JSON |

---

## API 列表

### 1. 查询 PR 关联的流水线执行历史

**接口地址**: `GET /api/v5/repos/{owner}/{repo}/merge_requests/{merge_request_iid}/pipeline`

**查询参数**:
| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| access_token | string | 是 | 用户授权码 |
| commit_id | string | 否 | 根据 commit_id 过滤 |
| status | string | 否 | 根据状态过滤：`success`、`failed`、`running`、`canceled`、`skipped` |
| type | string | 否 | 类型过滤，如 `report_pipeline` |

**响应示例**:
```json
{
  "page_num": 1,
  "page_size": 20,
  "total": 1,
  "content": [{
    "id": 505783,
    "web_url": "https://gitcode.com/stevenaw0/ge/pipelines/505783",
    "sha": "3294d777fd7eab87b20ea512d050cfc7b280cc6e",
    "ref": "tmp",
    "status": "running",
    "type": "REPORT PIPELINE",
    "pipeline_id": "c85338dd05464b82b0a098dacc32415d",
    "pipeline_run_id": "b4ec5188566b4810b97c5069384e08c4",
    "pipeline_detail": "{\"hook_id\":\"42205\",\"hook_type\":\"project\",\"project_id\":\"8e3ae2e30c3a4cf4a75e4cdc75d41bac\",\"pipeline_host\":\"https://cloudpipeline-ext.cn-north-4.myhuaweicloud.com\"}",
    "stages": [{"name": "获取pr文件", "status": "running"}]
  }]
}
```

**注意**: `pipeline_id` 和 `pipeline_run_id` 仅在 `type=report_pipeline` 时返回。

---

### 2. 查询流水线运行详情

**接口地址**: `POST /api/v5/repos/{owner}/{repo}/pipelines/{pipeline_id}/pipeline-runs/detail`

**路径参数**:
| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| pipeline_id | string | 是 | 流水线 UUID |

**查询参数**:
| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| access_token | string | 是 | 用户授权码 |

**请求体**:
| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| pipeline_detail | string | 是 | 接口1返回的 `pipeline_detail` 字段值（JSON字符串） |
| pipeline_run_id | string | 否 | 流水线运行实例 ID |

**响应关键字段**:
```json
{
  "id": "b4ec5188566b4810b97c5069384e08c4",
  "pipeline_id": "c85338dd05464b82b0a098dacc32415d",
  "name": "cann_ge_all",
  "status": "RUNNING",
  "stages": [{
    "name": "子流水线",
    "status": "RUNNING",
    "jobs": [{
      "id": "990b3fe2178c44e388889bf52259bbc2",
      "name": "static-check",
      "status": "RUNNING"
    }]
  }]
}
```

---

### 3. 查询流水线任务日志

**接口地址**: `POST /api/v5/repos/{owner}/{repo}/pipelines/{pipeline_id}/pipeline-runs/{pipeline_run_id}/jobs/{job_run_id}/logs`

**路径参数**:
| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| pipeline_id | string | 是 | 流水线 UUID |
| pipeline_run_id | string | 是 | 流水线运行实例 ID |
| job_run_id | string | 是 | 任务运行实例 ID |

**查询参数**:
| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| access_token | string | 是 | 用户授权码 |

**请求体**:
| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| pipeline_detail | string | 是 | 接口1返回的 `pipeline_detail` 字段值 |
| start_offset | string | 否 | 日志开始位置 |
| end_offset | string | 否 | 日志结束位置 |
| limit | string | 否 | 每次获取条数 |
| sort | string | 否 | 排序方式，`asc` 或 `desc` |

**响应**:
```json
{
  "has_more": false,
  "log": "[2026/04/27 16:26:17.760] [INFO] 该步骤开始执行\n..."
}
```

---

### 4. 流水线重试

**接口地址**: `POST /api/v5/repos/{owner}/{repo}/merge_requests/{merge_request_iid}/pipelines/retry`

**请求体**:
```json
{
  "pipeline_detail": "{\"id\":505782}"
}
```

---

## 任务状态枚举

| 状态 | 说明 |
|------|------|
| INIT | 未开始 |
| RUNNING | 运行中 |
| COMPLETED | 已完成 |
| FAILED | 失败 |
| CANCELED | 已取消 |
| SKIPPED | 已跳过 |

## 流水线状态枚举

| 状态 | 说明 |
|------|------|
| running | 运行中 |
| success | 成功 |
| failed | 失败 |
| canceled | 已取消 |
| skipped | 已跳过 |
