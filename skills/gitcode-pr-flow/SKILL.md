---
name: gitcode-pr-flow
description: Submit local code changes and create GitCode pull requests with template-aligned content, then trigger compile comments. Use when users ask to run git add/commit/push --force, fill content based on .gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md, open/create PR for the current branch, and send compile/lgtm comments on the PR.
---

# GitCode PR Flow

Automate the GE GitCode workflow in two stages:
1. Prepare stage: commit/push branch, render template-aligned PR body, print compare URL for manual PR creation.
2. Finalize stage: after user creates PR in web UI, update PR body by PR number and trigger compile comment through `lgtm`.

## Required Inputs
- `commit_message`: commit message (recommended to follow `feat:`, `fix:` and similar prefixes)
- `title`: PR title
- `description`: PR description paragraph
- `change_type`: one of `bugfix`, `feature`, `style`, `refactor`, `build`, `docs`
- `test_step`: one or more test steps
- Optional: `issue`, `extra_info`, `base`, `head`, `project`, `compile_comment`, `no_amend`
- Stage-2 required: `pr_number` (the PR created manually in web UI)
- Defaults:
  - target project: `cann/ge`
  - target base branch: `develop`
  - target project id (`cann/ge`): `8824148` (used for compare fallback URL)
  - cross-repo head: auto use `forkOwner:branch` when target is not origin repo
  - commit mode: `git commit --amend -m <message>` (unless `--no-amend`)
  - compile trigger comment: `compile`

Load [field-guide.md](references/field-guide.md) only when you need exact template field mapping and command examples.

## Workflow
1. Stage-1 (`prepare-manual-pr`): check branch, commit/push, render PR body, print manual compare URL.
2. User manually creates PR in compare page.
3. Stage-2 (`finalize-pr`): update PR body by `--pr-number`, then trigger compile comment.

## Commands
Stage-1 dry-run (prepare):

```bash
python3 .codex-skills/gitcode-pr-flow/scripts/gitcode_pr_flow.py \
  --action prepare-manual-pr \
  --commit-message "fix: update xxx" \
  --title "fix: update xxx" \
  --description "说明本次修改的核心内容和影响范围。" \
  --change-type bugfix \
  --test-step "bash tests/run_test.sh --ut=ge_common" \
  --project cann/ge \
  --base develop \
  --dry-run --print-body
```

Stage-1 execute (prepare and print compare URL):

```bash
python3 .codex-skills/gitcode-pr-flow/scripts/gitcode_pr_flow.py \
  --action prepare-manual-pr \
  --commit-message "fix: update xxx" \
  --title "fix: update xxx" \
  --description "说明本次修改的核心内容和影响范围。" \
  --change-type bugfix \
  --test-step "bash tests/run_test.sh --ut=ge_common" \
  --project cann/ge \
  --base develop
```

Stage-2 execute (after manual PR creation):

```bash
python3 .codex-skills/gitcode-pr-flow/scripts/gitcode_pr_flow.py \
  --action finalize-pr \
  --title "fix: update xxx" \
  --description "说明本次修改的核心内容和影响范围。" \
  --change-type bugfix \
  --test-step "bash tests/run_test.sh --ut=ge_common" \
  --project cann/ge \
  --pr-number 123 \
  --compile-comment "compile"
```

## Rules
- Keep PR body aligned with `.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md`.
- Keep generated body starting with `# Pull Request` (no content before it).
- Prefer `--dry-run` before any force-push operation.
- Avoid exposing tokens in logs or skill content.
- For GE mainline flow, prefer `--project cann/ge --base develop`.
