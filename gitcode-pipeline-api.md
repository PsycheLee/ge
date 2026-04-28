# GitCode 流水线 API 接口文档

## 基础信息

| 项目 | 说明 |
|------|------|
| Base URL | `https://gitcode.com` |
| 认证方式 | `access_token`（Query 参数） |
| 数据格式 | JSON |

---

## 1. 查询 PR 关联的流水线执行历史

**接口地址：** `GET /api/v5/repos/{owner}/{repo}/merge_requests/{merge_request_iid}/pipeline`

### 路径参数

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| owner | string | 是 | 仓库所有者/组织名 |
| repo | string | 是 | 仓库名称 |
| merge_request_iid | string | 是 | PR/MR 的内部编号 |

### 查询参数

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| access_token | string | 是 | 用户授权码 |
| commit_id | string | 否 | 根据 commit_id 过滤 |
| status | string | 否 | 根据状态过滤，支持：`success`、`failed`、`running`、`canceled`、`skipped` |
| type | string | 否 | 类型过滤，目前支持 `report_pipeline` |

### 响应示例

```json
{
  "page_num": 1,
  "page_size": 20,
  "total": 1,
  "page_count": 1,
  "content": [
    {
      "id": 491278,
      "web_url": "https://gitcode.com/stevenaw0/ge/pipelines/491278",
      "sha": "33eb07ab47c10c945f6fd49f0aa45694ecee3ddb",
      "ref": "fix_offset_0",
      "status": "failed",
      "type": "MERGE REQUEST",
      "stages": [
        {
          "id": 883045,
          "name": "获取pr文件",
          "status": "success"
        },
        {
          "id": 883046,
          "name": "后处理阶段",
          "status": "failed"
        },
        {
          "id": 883047,
          "name": "子流水线",
          "status": "failed"
        }
      ],
      "pipeline_detail": "{\"hook_id\":\"42205\",...}",
      "pipeline_run_id": "067d1d8846a7457e824d4137de8e3ad0"
    }
  ]
}
```

---

## 2. 查询流水线运行详情

**接口地址：** `POST /api/v5/repos/{owner}/{repo}/pipelines/{pipeline_id}/pipeline-runs/detail`

### 路径参数

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| owner | string | 是 | 仓库所有者/组织名 |
| repo | string | 是 | 仓库名称 |
| pipeline_id | string | 是 | 流水线 ID |

### 查询参数

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| access_token | string | 是 | 用户授权码 |

### 请求体

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| pipeline_detail | string | 是 | 接口 1 返回的 `pipeline_detail` 字段值（JSON 字符串） |
| pipeline_run_id | string | 否 | 流水线运行实例 ID |

### 请求示例

```bash
curl -X POST "https://gitcode.com/api/v5/repos/{owner}/{repo}/pipelines/{pipeline_id}/pipeline-runs/detail?access_token=YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline_detail": "{\"hook_id\":\"42205\",\"hook_type\":\"project\",\"project_id\":\"xxx\",\"pipeline_host\":\"https://cloudpipeline-ext.cn-north-4.myhuaweicloud.com\"}",
    "pipeline_run_id": "067d1d8846a7457e824d4137de8e3ad0"
  }'
```

---

## 3. 查询流水线任务日志

**接口地址：** `POST /api/v5/repos/{owner}/{repo}/pipelines/{pipeline_id}/pipeline-runs/{pipeline_run_id}/jobs/{job_run_id}/logs`

### 路径参数

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| owner | string | 是 | 仓库所有者/组织名 |
| repo | string | 是 | 仓库名称 |
| pipeline_id | string | 是 | 流水线 ID |
| pipeline_run_id | string | 是 | 流水线运行实例 ID |
| job_run_id | string | 是 | 任务运行实例 ID |

### 查询参数

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| access_token | string | 是 | 用户授权码 |

### 请求体

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| pipeline_detail | string | 是 | 接口 1 返回的 `pipeline_detail` 字段值（JSON 字符串） |
| start_offset | string | 否 | 日志开始位置 |
| end_offset | string | 否 | 日志结束位置 |
| limit | string | 否 | 每次获取条数 |
| sort | string | 否 | 排序方式，`asc` 或 `desc` |

### 请求示例

```bash
curl -X POST "https://gitcode.com/api/v5/repos/{owner}/{repo}/pipelines/{pipeline_id}/pipeline-runs/{pipeline_run_id}/jobs/{job_run_id}/logs?access_token=YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline_detail": "{\"hook_id\":\"42205\",\"hook_type\":\"project\",\"project_id\":\"xxx\",\"pipeline_host\":\"https://cloudpipeline-ext.cn-north-4.myhuaweicloud.com\"}",
    "start_offset": "0",
    "limit": "100",
    "sort": "desc"
  }'
```

---

## 4. 流水线重试

**接口地址：** `POST /api/v5/repos/{owner}/{repo}/merge_requests/{merge_request_iid}/pipelines/retry`

### 路径参数

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| owner | string | 是 | 仓库所有者/组织名 |
| repo | string | 是 | 仓库名称 |
| merge_request_iid | string | 是 | PR/MR 的内部编号 |

### 查询参数

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| access_token | string | 是 | 用户授权码 |

### 请求体

| 参数名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| pipeline_detail | string | 是 | 接口 1 返回的 `pipeline_detail` 字段值（JSON 字符串） |
| pipeline_run_id | string | 否 | 流水线运行实例 ID |

### 请求示例

```bash
curl -X POST "https://gitcode.com/api/v5/repos/{owner}/{repo}/merge_requests/{merge_request_iid}/pipelines/retry?access_token=YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline_detail": "{\"id\":491278}"
  }'
```

### 响应示例

```json
{
  "success": true
}
```

---

## 调用流程

```
1. 查询流水线历史 (GET)
   └── 获取 pipeline_detail、pipeline_run_id
        │
        ├── 查询运行详情 (POST /pipeline-runs/detail)
        │    └── 传入 pipeline_detail + pipeline_run_id
        │
        ├── 查询任务日志 (POST /pipeline-runs/{run_id}/jobs/{job_id}/logs)
        │    └── 传入 pipeline_detail + 分页参数
        │
        └── 流水线重试 (POST /pipelines/retry)
             └── 传入 pipeline_detail
```
