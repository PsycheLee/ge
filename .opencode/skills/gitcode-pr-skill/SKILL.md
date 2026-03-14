---
name: gitcode-pr-skill
description: 使用 GitCode API 创建 Pull Request。当用户需要创建 GitCode PR、提交代码到远程仓库、或使用标准的 PR 描述模板时使用此 skill。支持基于 origin/develop 分支创建 PR，推送代码到 origin 远程，使用标准 PR 模板格式化描述。
---

# GitCode PR Skill

为当前项目创建 GitCode Pull Request 的标准化流程。

## Quick Start

### 基本流程

1. 确认当前分支基于 `origin/develop`
2. 推送分支到 `origin`
3. 使用脚本创建 PR
4. 填充 PR 描述模板

### 执行命令

```bash
# 步骤 1: 检查当前状态
git status
git log origin/develop..HEAD --oneline

# 步骤 2: 推送到 origin
git push origin <branch-name> -u

# 步骤 3: 创建 PR
python scripts/create_pr.py \
    --title "docs: 描述(#32)" \
    --head "stevenaw0:fix/issue-32-update-docs" \
    --base "develop" \
    --issue "#32" \
    --body "# Pull Request\n\n## 描述\n<!-- 描述变更内容 -->\n\n## 变更类型\n请选择本次引入的变更类型：\n<!--  [x] 表示选中 -->\n- [ ] 🐛 Bug 修复\n- [ ] ✨ 新功能\n- [ ] 💄 代码风格更新（格式化，局部变量）\n- [ ] ♻️ 重构（既不修复错误也不增加功能的代码变动）\n- [ ] 📦 构建过程或辅助工具的变动\n- [x] 📝 文档内容更新\n\n## 关联的Issue\n<!-- 如果这个PR是为了解决特定的Issue，请在当前页面的右侧'关联Issue'部分添加相应Issue链接，并勾选'合并后关闭已关联的 Issue'选项。 -->\nCloses #32\n\n## 如何测试\n描述测试此变更的步骤和前提条件：\n<!-- 例如：已通过文档内容审查，修改符合issue要求 -->\n\n## 核对清单\n<!--  [x] 表示选中 -->\n- [x] 我的代码遵循了项目的代码风格\n- [x] 我已对代码进行了自测\n- [x] 我已更新了相关的文档\n- [x] 我在标题中使用了合适的类型标签（如：`feat:`, `fix:`）\n- [x] 我已经详细阅读了贡献指南（CONTRIBUTING.md），并遵守了其中的所有规定，包括但不限于commit message的格式、无效commit的合并等\n\n## 其他信息\n在此添加任何其他关于本次 PR 的说明。"
```

## PR 标题格式

遵循项目 Conventional Commits 规范：

```
<type>: <描述>(#issue_id)

# 类型:
- feat: 新功能
- fix: Bug 修复
- docs: 文档更新
- style: 代码风格
- refactor: 重构
- perf: 性能优化
- test: 测试相关
- chore: 构建/工具

# 示例:
docs: 优化docs/api/README.md中的ge命名空间描述(#32)
fix: 修复三库json下载安装问题
feat: 添加operator注册V2接口支持(#45)
```

## Resources

### scripts/create_pr.py

使用 GitCode API 创建 PR 的可执行脚本。

**关键参数:**
- `--title`: PR 标题（必填）
- `--head`: 源分支，格式 `username:branch`（必填）
- `--base`: 目标分支（默认: develop）
- `--issue`: 关联的 issue 编号（如: #32）
- `--description`: PR 描述摘要
- `--body`: 完整 PR 描述（覆盖模板）

### assets/pr_template.md

标准 PR 描述模板，包含：
- 描述区域
- 变更类型勾选
- 关联 Issue
- 测试步骤
- 核对清单

### references/gitcode_api.md

GitCode API 完整参考文档，用于：
- 了解 API 参数格式
- 查看响应结构
- 排查 API 调用问题

## 工作流程

1. **准备工作**
   - 确认分支名符合规范: `fix/issue-XX-description` 或 `feat/issue-XX-description`
   - 确保 commit message 格式正确

2. **验证变更**
   - `git diff origin/develop...HEAD` 查看变更内容
   - `git log origin/develop..HEAD --oneline` 确认提交

3. **推送代码**
   - `git push origin <branch> -u`

4. **创建 PR**
   - 使用脚本或 GitCode Web 界面
   - 填充模板内容
   - 关联对应 issue

5. **后续跟进**
    - 检查 CI/CD 运行结果
    - 回复审查者意见
    - 根据反馈更新

## 故障排查

### Token 认证失败 (404 token not found)

**症状**: 返回 `404 token not found` 错误

**原因**: Token 格式不正确或已过期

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

### PR 已存在 (409 Another open merge request already exists)

**症状**: 返回 `409 Another open merge request already exists` 错误

**原因**: 该源分支已存在一个开放的 PR

**解决方案**:
1. 检查是否已存在该分支的 PR
2. 如果需要更新，可以修改现有 PR
3. 或者删除现有 PR 后重新创建

### API 端点错误 (404 Not Found)

**症状**: 返回 `404 Not Found` 错误

**原因**: API 端点或基础 URL 错误

**解决方案**:
1. 确认使用正确的 API 基础 URL: `https://api.gitcode.com/api/v5`
2. 确认使用正确的端点: `/repos/:owner/:repo/pulls`
3. 不要使用 `merge_requests` 端点

## Token 配置最佳实践

### 方法 1: 使用命令行参数

```bash与其他方法相比，这种方法最直接，但不够安全。推荐在 CI/CD 环境中使用环境变量。
python scripts/create_pr.py --token "your_token_here" ...
```

### 方法 2: 使用 git credentials (推荐)

脚本会自动从 `~/.git-credentials` 获取 token，无需手动提供。这是最方便的方法。

### 方法 3: 环境变量

```bash
export GITCODE_TOKEN="your_token_here"
python scripts/create_pr.py ...
```

## 完整工作流程示例

```bash
# 1. 创建功能分支
git checkout -b docs/fix-security-md-markdown-links

# 2. 提交变更
git add SECURITY.md
git commit -m "docs: fix markdown link format in SECURITY.md"

# 3. 推送到 origin
git push origin docs/fix-security-md-markdown-links -u

# 4. 创建 PR (脚本会自动获取 token)
python .opencode/skills/gitcode-pr-skill/scripts/create_pr.py \
    --title "docs: fix markdown link format in SECURITY.md" \
    --head "yangyongqiang0606:docs/fix-security-md-markdown-links" \
    --base "develop" \
    --body "$(cat <<'EOF'
# Pull Request

## 描述
修复 SECURITY.md 中 pybind11 下载链接的 markdown 格式问题。

## 变更类型
- [x] 📝 文档内容更新

## 关联的Issue
无

## 如何测试
已验证 markdown 链接格式正确。

## 核对清单
- [x] 我的代码遵循了项目的代码风格
- [x] 我已对代码进行了自测
- [x] 我已更新了相关的文档
- [x] 我在标题中使用了合适的类型标签
- [x] 我已经详细阅读了贡献指南

## 其他信息
无
EOF
)"
```

## 触发编译

PR 创建成功后，可以通过添加 `/compile` 评论来触发编译流程。

### 方法 1: 使用 curl 命令

```bash
# 获取 token
TOKEN=$(grep -oP 'https://[^:]+:\K[^@]+(?=@gitcode.com)' ~/.git-credentials)

# 添加 /compile 评论
curl -s -X POST \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"body": "/compile"}' \
  https://api.gitcode.com/api/v5/repos/cann/ge/pulls/1172/comments
```

### 方法 2: 使用 GitCode Web 界面

1. 访问 PR 页面
2. 在评论框中输入 `/compile`
3. 提交评论

### 验证编译触发

```bash
# 查看评论列表
curl -s \
  -H "Authorization: Bearer $TOKEN" \
  https://api.gitcode.com/api/v5/repos/cann/ge/pulls/1172/comments | jq
```

### 常用机器人命令

| 命令 | 说明 |
|------|------|
| /compile | 触发编译 |
| /approve | 批准 PR（包含 lgtm 和 approve） |
| /lgtm | 代码审查通过 |
| /retest | 重新运行测试 |

### 完整工作流程（包含编译触发）

```bash
# 1. 创建功能分支
git checkout -b docs/fix-security-md-markdown-links

# 2. 提交变更
git add SECURITY.md
git commit -m "docs: fix markdown link format in SECURITY.md"

# 3. 推送到 origin
git push origin docs/fix-security-md-markdown-links -u

# 4. 创建 PR
PR_RESULT=$(python .opencode/skills/gitcode-pr-skill/scripts/create_pr.py \
    --title "docs: fix markdown link format in SECURITY.md" \
    --head "yangyongqiang0606:docs/fix-security-md-markdown-links" \
    --base "develop" \
    --body "$(cat <<'EOF'
# Pull Request

## 描述
修复 SECURITY.md 中 pybind11 下载链接的 markdown 格式问题。

## 变更类型
- [x] 📝 文档内容更新

## 关联的Issue
无

## 如何测试
已验证 markdown 链接格式正确。

## 核对清单
- [x] 我的代码遵循了项目的代码风格
- [x] 我已对代码进行了自测
- [x] 我已更新了相关的文档
- [x] 我在标题中使用了合适的类型标签
- [x] 我已经详细阅读了贡献指南

## 其他信息
无
EOF
)")

# 5. 提取 PR 编号
PR_NUMBER=$(echo "$PR_RESULT" | grep -oP '"number":\s*\K\d+')

# 6. 触发编译
TOKEN=$(grep -oP 'https://[^:]+:\K[^@]+(?=@gitcode.com)' ~/.git-credentials)
curl -s -X POST \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"body": "/compile"}' \
  https://api.gitcode.com/api/v5/repos/cann/ge/pulls/$PR_NUMBER/comments

echo "✅ PR #$PR_NUMBER 已创建并触发编译"
echo "🔗 PR 链接: https://gitcode.com/cann/ge/merge_requests/$PR_NUMBER"
```
