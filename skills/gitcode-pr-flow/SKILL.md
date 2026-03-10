---
name: gitcode-pr-flow
description: Submit local code changes and create GitCode pull requests with template-aligned content, then trigger compile comments. Use when users ask to run git add/commit/push --force, fill content based on .gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md, open/create PR for the current branch, and send compile/lgtm comments on the PR.
---

# GitCode PR Flow

Automate the GE GitCode workflow end-to-end: commit local branch changes, force-push, create PR content aligned to repository template, create PR through API when available, and trigger compile comment through `lgtm`.

## Required Inputs
- `commit_message`: commit message (recommended to follow `feat:`, `fix:` and similar prefixes)
- `title`: PR title
- `description`: PR description paragraph
- `change_type`: one of `bugfix`, `feature`, `style`, `refactor`, `build`, `docs`
- `test_step`: one or more test steps
- Optional: `issue`, `extra_info`, `base`, `head`, `project`, `compile_comment`
- Defaults:
  - target project: `cann/ge`
  - target base branch: `develop`
  - target project id (`cann/ge`): `8824148` (used for compare fallback URL)
  - cross-repo head: auto use `forkOwner:branch` when target is not origin repo
  - compile trigger comment: `compile`

Load [field-guide.md](references/field-guide.md) only when you need exact template field mapping and command examples.

## Workflow
1. Check branch and remote before operating.
2. Run script with `--dry-run` first.
3. Run full mode to stage, commit, push, render PR body, create PR, and trigger comment.
4. Fall back to manual page creation if API/token/network is unavailable, or API cannot create cross-repo PRs. Use compare URL (`.../pull/compare?...`) for cross-repo cases.
5. Comment on PR with compile trigger command.

## Commands
Dry-run full workflow:

```bash
python3 .codex-skills/gitcode-pr-flow/scripts/gitcode_pr_flow.py \
  --action full \
  --commit-message "fix: update xxx" \
  --title "fix: update xxx" \
  --description "说明本次修改的核心内容和影响范围。" \
  --change-type bugfix \
  --test-step "bash tests/run_test.sh --ut=ge_common" \
  --project cann/ge \
  --base develop \
  --dry-run --print-body
```

Execute full workflow:

```bash
python3 .codex-skills/gitcode-pr-flow/scripts/gitcode_pr_flow.py \
  --action full \
  --commit-message "fix: update xxx" \
  --title "fix: update xxx" \
  --description "说明本次修改的核心内容和影响范围。" \
  --change-type bugfix \
  --test-step "bash tests/run_test.sh --ut=ge_common" \
  --project cann/ge \
  --base develop
```

Only render PR body for manual page creation:

```bash
python3 .codex-skills/gitcode-pr-flow/scripts/gitcode_pr_flow.py \
  --action render-body \
  --title "fix: update xxx" \
  --description "说明本次修改的核心内容和影响范围。" \
  --change-type bugfix \
  --test-step "bash tests/run_test.sh --ut=ge_common" \
  --body-output /tmp/pr_body.md --print-body
```

## Rules
- Keep PR body aligned with `.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md`.
- Prefer `--dry-run` before any force-push operation.
- Avoid exposing tokens in logs or skill content.
- For GE mainline flow, prefer `--project cann/ge --base develop`.
