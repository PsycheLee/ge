# GitCode PR Field Guide

## Purpose
Map command-line inputs to `.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md` sections.

## Mapping
- `--title`: PR title
- `--description`: `## 描述`
- `--change-type`: one checked item in `## 变更类型`
- `--issue`: `## 关联的Issue`
- `--test-step` (repeat): numbered list in `## 如何测试`
- `--extra-info`: `## 其他信息`
- `--docs-updated`: controls docs checkbox in `## 核对清单`
- `--project`: target repo (default `cann/ge`)
- `--base`: target branch (default `develop`)
- `--target-project-id`: target project id used in compare fallback URL (default `8824148` for `cann/ge`)
- `--pr-number`: existing PR number used by `finalize-pr` and `trigger-compile`
- `--compile-comment`: compile trigger comment (default `compile`)
- `--no-amend`: disable default amend mode and create a normal commit
- Cross-repo create token: prefer env `GITCODE_ACCESS_TOKEN`, then fall back to `GITCODE_TOKEN`

## Typical Commands
Preferred one-stage dry-run:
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

Preferred one-stage execute:
```bash
python3 .codex-skills/gitcode-pr-flow/scripts/gitcode_pr_flow.py \
  --action full \
  --commit-message "fix: sample" \
  --title "fix: sample" \
  --description "修复内容说明" \
  --change-type bugfix \
  --test-step "bash tests/run_test.sh --ut=ge_common" \
  --project cann/ge \
  --base develop
```

Fallback stage-1 with non-amend commit (explicit):
```bash
python3 .codex-skills/gitcode-pr-flow/scripts/gitcode_pr_flow.py \
  --action prepare-manual-pr \
  --commit-message "fix: sample" \
  --no-amend \
  --title "fix: sample" \
  --description "修复内容说明" \
  --change-type bugfix \
  --test-step "bash tests/run_test.sh --ut=ge_common"
```

Fallback stage-2 execute (after manual PR creation):
```bash
python3 .codex-skills/gitcode-pr-flow/scripts/gitcode_pr_flow.py \
  --action finalize-pr \
  --title "fix: sample" \
  --description "修复内容说明" \
  --change-type bugfix \
  --test-step "bash tests/run_test.sh --ut=ge_common" \
  --project cann/ge \
  --pr-number 123 \
  --compile-comment "compile"
```

## Cross-repo Note
- If target is `cann/ge` and source branch is in a fork (for example `kobemini:es_bugfix3`), the script now first tries the web create API used by GitCode compare page.
- If that web API still fails, use compare page URL:
  `https://gitcode.com/cann/ge/pull/compare?originRepo=<fork/repo>&targetRepo=cann/ge&targetProjectId=8824148&originBranch=<branch>&targetBranch=develop`
