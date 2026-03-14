# GitCode PR API 参考

## 创建 Pull Request

### 请求

```
POST https://api.gitcode.com/api/v5/repos/:owner/:repo/pulls
```

### 请求头

```
Authorization: Bearer <token>
Content-Type: application/json
```

### 请求体

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| title | string | 是 | PR 标题 |
| head | string | 是 | 源分支 (格式: "username:branch") |
| base | string | 是 | 目标分支 |
| body | string | 否 | PR 描述 |
| milestone_number | integer | 否 | 里程碑编号 |
| labels | string | 否 | 标签 |
| issue | string | 否 | 关联的 issue |
| assignees | string | 否 | 指定审查者 |
| testers | string | 否 | 指定测试者 |
| prune_source_branch | boolean | 否 | 合并后删除源分支 |
| draft | boolean | 否 | 是否为草稿 PR |
| squash | boolean | 否 | 是否使用 squash 合并 |
| squash_commit_message | string | 否 | squash 提交信息 |
| fork_path | string | 否 | fork 项目路径 |

### 响应

成功返回 200 或 201：

```json
{
  "id": 8330662,
  "iid": 82,
  "number": 82,
  "title": "PR 标题",
  "description": "PR 描述",
  "state": "opened",
  "web_url": "https://gitcode.com/owner/repo/merge_requests/82",
  "source_branch": "feature-branch",
  "target_branch": "develop"
}
```

## 用户信息获取

### 获取当前用户信息

```
GET https://api.gitcode.com/api/v5/user
```

## 分支操作

### 获取所有分支

```
GET https://api.gitcode.com/api/v5/repos/:owner/:repo/branches
```

## 注意事项

1. **Token 配置**: 默认 token 配置在脚本中，可通过 `--token` 参数覆盖
2. **分支格式**: head 参数必须使用 `username:branch` 格式
3. **响应状态码**: GitCode API 返回 200 或 201 都表示成功
4. **关联 Issue**: 在 body 中使用 `Closes #32` 可以在合并后自动关闭 issue

## 常见错误与解决方案

### 404 token not found

**错误原因**: Token 认证失败，token 格式不正确或已过期

**解决方案**:
1. 检查 token 是否正确
2. 确保使用正确的 token 格式（纯数字字符串）
3. 如果使用 git credentials，检查 `~/.git-credentials` 文件
4. 重新生成 Personal Access Token

**获取 Token 步骤**:
1. 登录 https://gitcode.com
2. 点击右上角头像 → 设置 → 访问令牌
3. 点击 "生成新令牌"
4. 设置名称和权限（至少需要 `repo` 权限）
5. 复制生成的 token

### 409 Another open merge request already exists

**错误原因**: 该源分支已存在一个开放的 PR

**解决方案**:
1. 检查是否已存在该分支的 PR
2. 如果需要更新，可以修改现有 PR
3. 或者删除现有 PR 后重新创建

### 404 Not Found (API endpoint)

**错误原因**: API 端点或基础 URL 错误

**解决方案**:
1. 确认使用正确的 API 基础 URL: `https://api.gitcode.com/api/v5`
2. 确认使用正确的端点: `/repos/:owner/:repo/pulls`
3. 不要使用 `merge_requests` 端点

## Token 配置最佳实践

### 方法 1: 使用命令行参数

```bash
python scripts/create_pr.py --token "your_token_here" ...
```

### 方法 2: 使用 git credentials

脚本会自动从 `~/.git-credentials` 获取 token，无需手动提供。

### 方法 3: 环境变量

```bash
export GITCODE_TOKEN="your_token_here"
python scripts/create_pr.py ...
```

## API 端点对比

| 功能 | 错误端点 | 正确端点 |
|------|---------|---------|
| 创建 PR | `/merge_requests` | `/pulls` |
| 基础 URL | `https://gitcode.com/api/v5` | `https://api.gitcode.com/api/v5` |

## 添加 PR 评论

### 请求

```
POST https://api.gitcode.com/api/v5/repos/:owner/:repo/pulls/:pr_number/comments
```

### 请求头

```
Authorization: Bearer <token>
Content-Type: application/json
```

### 请求体

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| body | string | 是 | 评论内容 |

### 响应

```json
{
  "id": "c2d7d137cdef0437805fd69821b3bc11b37f330f",
  "body": "/compile",
  "note_id": 165273340
}
```

### 获取 PR 评论列表

```
GET https://api.gitcode.com/api/v5/repos/:owner/:repo/pulls/:pr_number/comments
```

### 响应片断

```json
[
  {
    "id": 165271022,
    "discussion_id": "fee960693123203aecbc8a53d8d05e8c9d041d1c",
    "body": "评论内容",
    "created_at": "2026-03-14T15:56:29+08:00",
    "updated_at": "2026-03-14T16:09:23+08:00",
    "user": {
      "id": "673c1552584fe8295cfd4a13",
      "login": "cann-robot",
      "name": "CANN-robot"
    },
    "comment_type": "pr_comment"
  }
]
```

## 常用机器人命令

| 命令 | 说明 | 使用场景 |
|------|------|----------|
| /compile | 触发编译 | 代码变更后需要验证编译 |
| /approve | 批准 PR | 代码审查通过，同意合并 |
| /lgtm | 代码审查通过 | 代码质量认可 |
| /retest | 重新运行测试 | 测试失败后重试 |
| /close | 关闭 PR | 放弃当前 PR |
| /reopen | 重新打开 PR | 恢复已关闭的 PR |

### 机器人命令使用示例

```bash
# 触发编译
curl -X POST -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"body": "/compile"}' \
  https://api.gitcode.com/api/v5/repos/cann/ge/pulls/1172/comments

# 批准 PR
curl -X POST -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"body": "/approve"}' \
  https://api.gitcode.com/api/v5/repos/cann/ge/pulls/1172/comments

# 重新运行测试
curl -X POST -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"body": "/retest"}' \
  https://api.gitcode.com/api/v5/repos/cann/ge/pulls/1172/comments
```
