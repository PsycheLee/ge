# Claude Skills for GE Framework

> 为 GE 图计算引擎定制的 Claude Code 自动化工具集

## 简介

针对 [GE](https://gitcode.com/cann/ge) 项目自动融合模块的 Claude Code Skills 集合，简化开发测试流程，自动化重复性任务。

遵循 [Claude Code 官方最佳实践](https://code.claude.com/docs/en/skills)。

## 可用 Skills

| Skill | 功能 | 命令 |
|-------|------|------|
| **ascir-dtype-register** | 注册 ASCIR 数据类型 | `/ascir-dtype-register <name> <dtype> <cast> [target]` |
| **end2end-st-generation** | 生成端到端 ST 测试 | `/end2end-st-generation <name> <dtype> [inputs] [ops]` |
| **graph-generation** | 生成 ShareGraph 函数 | `/graph-generation <ops> <inputs> <dtype> <name>` |

详细文档：
- [ascir-dtype-register README](./ascir-dtype-register/README.md)
- [end2end-st-generation README](./end2end-st-generation/README.md)
- [graph-generation README](./graph-generation/README.md)

## 快速开始

```bash
# 1. 配置路径
edit shared_resources/path.json

# 2. 使用 skill
/ascir-dtype-register Abs DT_FLOAT16 false
/end2end-st-generation add_abs_float DT_FLOAT 2 Add,Abs
/graph-generation Sqrt 1 DT_FLOAT sqrt_float
```

## 目录结构

```
claude-skills/
├── shared_resources/          # 共享资源
├── ascir-dtype-register/      # Skill 1
├── end2end-st-generation/     # Skill 2
└── graph-generation/          # Skill 3
```

## 安装

参阅 [INSTALL.md](./INSTALL.md)

---

**Note**: 原 skills 已备份至 `bak_*` 目录，验证后可删除。