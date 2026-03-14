# 常用操作记录

## 把a目录修改拷贝到b目录

### 操作流程

1. 在源目录执行 `git diff` 获取未暂存的变更
2. 将diff保存到临时patch文件：`git diff --no-color > /tmp/ge_changes.patch`
3. 在目标目录执行 `git apply` 应用patch：`git apply /tmp/ge_changes.patch`

### 示例

```bash
# 在a目录获取变更
cd /path/to/a
git diff --no-color > /tmp/changes.patch

# 在b目录应用变更
cd /path/to/b
git apply /tmp/changes.patch
```

### 使用说明

当用户说"把a目录修改拷贝到b目录"时，按照上述流程操作：
- a目录：源目录，从中获取git diff
- b目录：目标目录，将patch应用到该目录
