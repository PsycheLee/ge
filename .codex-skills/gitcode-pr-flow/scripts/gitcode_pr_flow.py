#!/usr/bin/env python3
"""
GitCode PR workflow helper.

Workflow:
1. git add/commit/push (optional)
2. render PR body aligned with repository template
3. create PR by GitCode API when token/network is available
4. trigger compile comment with lgtm on PR
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
from urllib import error as url_error
from urllib import request as url_request


CHANGE_TYPE_LABELS = {
    "bugfix": "🐛 Bug 修复",
    "feature": "✨ 新功能",
    "style": "💄 代码风格更新（格式化，局部变量）",
    "refactor": "♻️ 重构（既不修复错误也不增加功能的代码变动）",
    "build": "📦 构建过程或辅助工具的变动",
    "docs": "📝 文档内容更新",
}

VALID_TITLE_PREFIX = re.compile(r"^(feat|fix|docs|style|refactor|perf|test|chore|ci):\s*")


@dataclass
class PrCreateResult:
    number: Optional[int]
    html_url: Optional[str]
    created: bool
    message: str


def run_cmd(cmd: List[str], *, dry_run: bool, check: bool = True) -> subprocess.CompletedProcess:
    pretty = " ".join(shlex.quote(x) for x in cmd)
    print(f"$ {pretty}")
    if dry_run:
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return subprocess.run(cmd, check=check, text=True, capture_output=False)


def run_capture(cmd: List[str], *, check: bool = True) -> str:
    proc = subprocess.run(cmd, check=check, text=True, capture_output=True)
    return proc.stdout.strip()


def current_branch() -> str:
    return run_capture(["git", "branch", "--show-current"])


def default_base_branch() -> str:
    try:
        ref = run_capture(["git", "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD"])
        return ref.rsplit("/", 1)[-1]
    except subprocess.CalledProcessError:
        return "master"


def parse_origin_project() -> str:
    url = run_capture(["git", "remote", "get-url", "origin"])
    patterns = [
        r"^git@gitcode\.com:([^/]+)/(.+?)(?:\.git)?$",
        r"^https?://gitcode\.com/([^/]+)/(.+?)(?:\.git)?$",
    ]
    for pattern in patterns:
        m = re.match(pattern, url)
        if m:
            return f"{m.group(1)}/{m.group(2)}"
    raise ValueError(f"Cannot parse GitCode project from origin URL: {url}")


def has_staged_changes() -> bool:
    proc = subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        check=False,
    )
    return proc.returncode != 0


def render_test_steps(test_steps: List[str]) -> str:
    if not test_steps:
        return "1.\n2."
    return "\n".join(f"{idx}. {step}" for idx, step in enumerate(test_steps, 1))


def check_box(checked: bool) -> str:
    return "x" if checked else " "


def render_change_type_lines(change_type: str) -> str:
    lines = []
    for key, label in CHANGE_TYPE_LABELS.items():
        lines.append(f"- [{check_box(key == change_type)}] {label}")
    return "\n".join(lines)


def render_pr_body(args: argparse.Namespace) -> str:
    title_has_prefix = bool(VALID_TITLE_PREFIX.match(args.title))
    issue_text = args.issue.strip() if args.issue.strip() else (
        "<!-- 如果这个PR是为了解决特定的Issue，请在当前页面的右侧'关联Issue'部分添加相应Issue链接，并勾选'合并后关闭已关联的 Issue'选项。 -->"
    )
    extra_info = args.extra_info.strip()

    return (
        f"---\n"
        f"title: \"{args.title}\"\n"
        f"labels: [\"{args.label}\"]\n"
        f"assignees: '{args.assignee}'\n"
        f"---\n\n"
        f"# Pull Request\n\n"
        f"## 描述\n"
        f"{args.description.strip()}\n\n"
        f"## 变更类型\n"
        f"请选择本次引入的变更类型：\n"
        f"<!--  [x] 表示选中 -->\n"
        f"{render_change_type_lines(args.change_type)}\n\n"
        f"## 关联的Issue\n"
        f"{issue_text}\n\n"
        f"## 如何测试\n"
        f"描述测试此变更的步骤和前提条件：\n"
        f"{render_test_steps(args.test_step)}\n\n"
        f"## 核对清单\n"
        f"<!--  [x] 表示选中 -->\n"
        f"- [{check_box(not args.unchecked_code_style)}] 我的代码遵循了项目的代码风格\n"
        f"- [{check_box(not args.unchecked_self_test)}] 我已对代码进行了自测\n"
        f"- [{check_box(args.docs_updated)}] 我已更新了相关的文档\n"
        f"- [{check_box(title_has_prefix)}] 我在标题中使用了合适的类型标签（如：`feat:`, `fix:`）\n"
        f"- [{check_box(not args.unchecked_contributing)}] 我已经详细阅读了贡献指南（CONTRIBUTING.md），并遵守了其中的所有规定，包括但不限于commit message的格式、无效commit的合并等\n\n"
        f"## 其他信息\n"
        f"在此添加任何其他关于本次 PR 的说明。\n"
        f"{extra_info}\n"
    )


def maybe_write_file(path: str, content: str) -> None:
    if not path:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content)
    print(f"[OK] Wrote PR body: {output}")


def split_project(project: str) -> Tuple[str, str]:
    parts = project.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Invalid project format '{project}', expected owner/repo")
    return parts[0], parts[1]


def create_pr_via_api(
    *,
    api_base: str,
    project: str,
    token: str,
    title: str,
    body: str,
    head: str,
    base: str,
    dry_run: bool,
) -> PrCreateResult:
    owner, repo = split_project(project)
    url = f"{api_base.rstrip('/')}/repos/{owner}/{repo}/pulls"
    payload = {
        "title": title,
        "head": head,
        "base": base,
        "body": body,
    }
    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    print(f"[INFO] Create PR API: {url}")
    if dry_run:
        print("[DRY-RUN] Skip API call.")
        return PrCreateResult(None, None, False, "dry-run")

    req = url_request.Request(url=url, data=body_bytes, headers=headers, method="POST")
    try:
        with url_request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw) if raw else {}
        number = data.get("number")
        html_url = data.get("html_url")
        msg = f"created PR #{number}" if number is not None else "created PR"
        return PrCreateResult(number, html_url, True, msg)
    except url_error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return PrCreateResult(None, None, False, f"HTTP {exc.code}: {detail}")
    except Exception as exc:  # pylint: disable=broad-except
        return PrCreateResult(None, None, False, f"{type(exc).__name__}: {exc}")


def manual_pr_url(project: str) -> str:
    return f"https://gitcode.com/{project}/pull/new"


def do_commit_push(args: argparse.Namespace, head: str) -> None:
    if args.skip_commit and args.skip_push:
        return

    if not args.skip_commit:
        if not args.no_add_all:
            run_cmd(["git", "add", "-A"], dry_run=args.dry_run)
        if not args.commit_message:
            raise ValueError("--commit-message is required unless --skip-commit is used")
        if args.dry_run:
            run_cmd(["git", "commit", "-m", args.commit_message], dry_run=True)
        else:
            if has_staged_changes():
                run_cmd(["git", "commit", "-m", args.commit_message], dry_run=False)
            else:
                print("[INFO] No staged changes, skip commit.")

    if not args.skip_push:
        push_cmd = ["git", "push", "origin", head]
        if not args.no_force_push:
            push_cmd.append("--force")
        run_cmd(push_cmd, dry_run=args.dry_run)


def trigger_compile_comment(
    *,
    comment_tool: str,
    project: str,
    pr_number: int,
    comment: str,
    dry_run: bool,
) -> None:
    if not shutil.which(comment_tool):
        raise FileNotFoundError(f"Comment tool '{comment_tool}' not found in PATH")
    run_cmd(
        [comment_tool, "-p", project, str(pr_number), comment],
        dry_run=dry_run,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automate GitCode PR flow for GE repository.")
    parser.add_argument(
        "--action",
        choices=["full", "commit-push", "render-body", "create-pr", "trigger-compile"],
        default="full",
        help="Workflow action to run.",
    )
    parser.add_argument("--commit-message", default="", help="Commit message for git commit.")
    parser.add_argument("--title", default="", help="PR title.")
    parser.add_argument("--description", default="", help="PR description section.")
    parser.add_argument(
        "--change-type",
        choices=list(CHANGE_TYPE_LABELS.keys()),
        default="refactor",
        help="PR change type checkbox.",
    )
    parser.add_argument("--test-step", action="append", default=[], help="Repeatable test step line.")
    parser.add_argument("--issue", default="", help="Issue text in template.")
    parser.add_argument("--extra-info", default="", help="Additional PR info.")
    parser.add_argument("--label", default="enhancement", help="Template labels field.")
    parser.add_argument("--assignee", default="your-username", help="Template assignee field.")
    parser.add_argument(
        "--template-path",
        default=".gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md",
        help="Template file for existence check.",
    )
    parser.add_argument("--body-output", default="", help="Optional file path to write generated PR body.")
    parser.add_argument("--project", default="", help="GitCode project in owner/repo format.")
    parser.add_argument("--head", default="", help="Head branch, default current branch.")
    parser.add_argument("--base", default="", help="Base branch, default origin HEAD branch.")
    parser.add_argument("--api-base", default="https://api.gitcode.com/api/v5", help="GitCode API base URL.")
    parser.add_argument("--pr-number", type=int, default=0, help="Existing PR number for compile comment.")
    parser.add_argument("--compile-comment", default="/compile", help="Comment body to trigger compile.")
    parser.add_argument("--comment-tool", default="lgtm", help="Comment tool command.")
    parser.add_argument("--skip-create-pr", action="store_true", help="Skip API PR creation.")
    parser.add_argument("--skip-compile", action="store_true", help="Skip compile comment.")
    parser.add_argument("--skip-commit", action="store_true", help="Skip git commit phase.")
    parser.add_argument("--skip-push", action="store_true", help="Skip git push phase.")
    parser.add_argument("--no-force-push", action="store_true", help="Disable --force in git push.")
    parser.add_argument("--no-add-all", action="store_true", help="Disable automatic git add -A.")
    parser.add_argument("--docs-updated", action="store_true", help="Check docs updated item.")
    parser.add_argument("--unchecked-code-style", action="store_true", help="Uncheck code style item.")
    parser.add_argument("--unchecked-self-test", action="store_true", help="Uncheck self-test item.")
    parser.add_argument("--unchecked-contributing", action="store_true", help="Uncheck contributing item.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without side effects.")
    parser.add_argument("--print-body", action="store_true", help="Print generated PR body.")
    return parser


def ensure_required_text(args: argparse.Namespace, action: str) -> None:
    if action in ("full", "render-body", "create-pr"):
        if not args.title:
            if args.commit_message:
                args.title = args.commit_message
            else:
                raise ValueError("--title is required for this action")
        if not args.description:
            raise ValueError("--description is required for this action")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        ensure_required_text(args, args.action)
        head = args.head or current_branch()
        base = args.base or default_base_branch()
        project = args.project or parse_origin_project()
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] Initialization failed: {exc}")
        return 2

    template_path = Path(args.template_path)
    if template_path.exists():
        print(f"[INFO] Template found: {template_path}")
    else:
        print(f"[WARN] Template not found: {template_path}")

    print(f"[INFO] Project: {project}")
    print(f"[INFO] Head branch: {head}")
    print(f"[INFO] Base branch: {base}")

    body = ""
    if args.action in ("full", "render-body", "create-pr"):
        body = render_pr_body(args)
        maybe_write_file(args.body_output, body)
        if args.print_body or args.action == "render-body":
            print("----- PR BODY BEGIN -----")
            print(body)
            print("----- PR BODY END -----")
        if args.action == "render-body":
            return 0

    if args.action in ("full", "commit-push"):
        try:
            do_commit_push(args, head)
        except Exception as exc:  # pylint: disable=broad-except
            print(f"[ERROR] Commit/push failed: {exc}")
            return 3
        if args.action == "commit-push":
            return 0

    pr_result = PrCreateResult(number=None, html_url=None, created=False, message="not attempted")
    if args.action in ("full", "create-pr"):
        if args.skip_create_pr:
            print("[INFO] Skip PR creation by --skip-create-pr.")
        else:
            token = os.getenv("GITCODE_TOKEN", "").strip()
            if not token:
                if args.dry_run:
                    print("[INFO] Dry-run without GITCODE_TOKEN: skip API PR creation.")
                else:
                    print("[WARN] GITCODE_TOKEN not set, cannot create PR via API.")
            else:
                pr_result = create_pr_via_api(
                    api_base=args.api_base,
                    project=project,
                    token=token,
                    title=args.title,
                    body=body,
                    head=head,
                    base=base,
                    dry_run=args.dry_run,
                )
                if pr_result.created:
                    print(f"[OK] {pr_result.message}")
                    if pr_result.html_url:
                        print(f"[OK] PR URL: {pr_result.html_url}")
                elif pr_result.message == "dry-run":
                    print("[INFO] Dry-run mode: skip API PR creation.")
                else:
                    print(f"[WARN] Create PR failed: {pr_result.message}")

        if not pr_result.created:
            print(f"[INFO] Manual PR URL: {manual_pr_url(project)}")
            print("[INFO] Use the generated PR body to paste into the page.")

        if args.action == "create-pr":
            return 0

    if args.action in ("full", "trigger-compile"):
        if args.skip_compile:
            print("[INFO] Skip compile comment by --skip-compile.")
            return 0
        pr_number = args.pr_number or (pr_result.number or 0)
        if pr_number <= 0:
            print("[WARN] PR number is unknown. Use --pr-number to trigger compile comment.")
            return 0
        try:
            trigger_compile_comment(
                comment_tool=args.comment_tool,
                project=project,
                pr_number=pr_number,
                comment=args.compile_comment,
                dry_run=args.dry_run,
            )
            print("[OK] Compile comment command finished.")
        except Exception as exc:  # pylint: disable=broad-except
            print(f"[ERROR] Failed to trigger compile comment: {exc}")
            return 4

    return 0


if __name__ == "__main__":
    sys.exit(main())
