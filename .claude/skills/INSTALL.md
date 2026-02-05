# 安装配置指南

本文档说明如何安装和配置这些 Skills。

## 前置要求

1. **Claude Code CLI** - 安装 [Claude Code](https://claude.com/claude-code)
2. **GE 项目** - 克隆 [GE](https://gitcode.com/cann/ge) 仓库
3. **Git** - 用于版本控制

## 安装步骤

### 方法 1: 手动安装

```bash
# 1. 克隆本仓库
git clone https://gitcode.com/gaoshuer913/claude-skills.git
cd claude-skills

# 2. 复制 skills 到 Claude 目录 或者本地ge的目录 /path/to/ge/.claude/skills/
cp -r ascir_dtype_register ~/.claude/skills/
cp -r end2end_st_generation ~/.claude/skills/
cp -r shared_resources ~/.claude/skills/
```

### 方法 2: 符号链接（推荐）

如果你希望技能文件的更新能自动同步，可以使用符号链接：

```bash
# 1. 克隆本仓库到一个固定位置
git clone https://gitcode.com/gaoshuer913/claude-skills.git ~/claude-skills

# 2. 创建符号链接
ln -s ~/claude-skills/ascir_dtype_register ~/.claude/skills/ascir_dtype_register
ln -s ~/claude-skills/end2end_st_generation ~/.claude/skills/end2end_st_generation
ln -s ~/claude-skills/shared_resources ~/.claude/skills/shared_resources
```

## 配置

### 配置项目路径（仅需配置一次）

编辑 skills 根目录的 `config.json` 文件：

**方法 1：手动指定路径（推荐）**
```json
{
  "project_root": "/home/user/code/ge"
}
```

**方法 2：自动检测（留空即可）**
```json
{
  "project_root": ""
}
```

如果留空，skills 会自动使用 `git rev-parse --show-toplevel` 检测当前 git 仓库根目录。

### 验证配置

启动 Claude Code 并测试 skill 是否可用：

```bash
cd /path/to/ge
claude
```

在 Claude Code 中执行：

```
/Ascir_dtype_register
```

如果能看到参数输入提示，说明安装成功。

## 目录结构说明

```
~/.claude/skills/
├── ascir_dtype_register/
│   ├── SKILL.md              # Skill 定义
│   ├── README.md             # 使用说明
│   └── reference/
│       └── graph.md          # 图结构说明
├── end2end_st_generation/
│   ├── SKILL.md              # Skill 定义
│   ├── README.md             # 使用说明
│   └── reference/
│       └── templates/        # 代码生成模板
├── config.json              # 项目路径配置
├── shared_resources/
│   ├── path.json            # 相对路径配置
│   ├── dtype.md             # 数据类型定义
│   └── graph.md             # 图结构说明
```
