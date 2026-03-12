# GitCode PR Field Guide

## Purpose
Map command-line inputs to `.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md` sections.

## Mapping
- `--title`: PR title and frontmatter `title`
- `--description`: `## 描述`
- `--change-type`: one checked item in `## 变更类型`
- `--issue`: `## 关联的Issue`
- `--test-step` (repeat): numbered list in `## 如何测试`
- `--extra-info`: `## 其他信息`
- `--docs-updated`: controls docs checkbox in `## 核对清单`

## Typical Commands
Dry-run:
```bash
python3 .codex-skills/gitcode-pr-flow/scripts/gitcode_pr_flow.py \
  --action full \
  --commit-message "fix: sample" \
  --title "fix: sample" \
  --description "修复内容说明" \
  --change-type bugfix \
  --test-step "bash tests/run_test.sh --ut=ge_common" \
  --dry-run --print-body
```

Manual PR page fallback:
```bash
python3 .codex-skills/gitcode-pr-flow/scripts/gitcode_pr_flow.py \
  --action render-body \
  --title "fix: sample" \
  --description "修复内容说明" \
  --change-type bugfix \
  --test-step "bash tests/run_test.sh --ut=ge_common" \
  --body-output /tmp/pr_body.md --print-body
```

Trigger compile for an existing PR:
```bash
python3 .codex-skills/gitcode-pr-flow/scripts/gitcode_pr_flow.py \
  --action trigger-compile \
  --project kobemini/ge_1226_open_source \
  --pr-number 123 \
  --compile-comment "/compile"
```
