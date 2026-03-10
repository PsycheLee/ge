# GitCode PR Field Guide

## Purpose
Map command-line inputs to `.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md` sections.

## Mapping
- `--title`: PR title and frontmatter `title`
- `--description`: `## 描述`
- `--label` (repeat): frontmatter `labels` list (default `enhancement`)
- `--assignee` (repeat): frontmatter `assignees` list (default current fork owner)
- `--change-type`: one checked item in `## 变更类型`
- `--issue`: `## 关联的Issue`
- `--test-step` (repeat): numbered list in `## 如何测试`
- `--extra-info`: `## 其他信息`
- `--docs-updated`: controls docs checkbox in `## 核对清单`
- `--project`: target repo (default `cann/ge`)
- `--base`: target branch (default `develop`)
- `--target-project-id`: target project id used in compare fallback URL (default `8824148` for `cann/ge`)
- `--compile-comment`: compile trigger comment (default `compile`)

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
  --project cann/ge \
  --base develop \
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
  --project cann/ge \
  --pr-number 123 \
  --compile-comment "compile"
```

## Cross-repo Note
- If target is `cann/ge` and source branch is in a fork (for example `kobemini:es_bugfix3`), API creation may fail depending on server capability.
- In that case, use compare page URL:
  `https://gitcode.com/cann/ge/pull/compare?originRepo=<fork/repo>&targetRepo=cann/ge&targetProjectId=8824148&originBranch=<branch>&targetBranch=develop`
