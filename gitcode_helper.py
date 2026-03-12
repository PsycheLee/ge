#!/usr/bin/env python3
"""
GitCode 合并请求快速审查工具
直接使用 GitCode API v5，无需 glab。
"""

import sys
import os
import json
import requests

# ============ 配置区域 ============
# 从环境变量读取令牌，更安全
GITCODE_TOKEN = os.getenv("GITCODE_TOKEN")
PROJECT_PATH = os.getenv("GITCODE_PROJECT", "cann/ge")  # 默认项目路径
# ================================================

API_BASE = "https://api.gitcode.com/api/v5"

def get_headers():
    """获取请求头，延迟读取 token"""
    if not GITCODE_TOKEN:
        return None
    return {"Authorization": f"Bearer {GITCODE_TOKEN}"}

def get_owner_repo():
    """解析项目路径为 owner 和 repo"""
    parts = PROJECT_PATH.split("/")
    if len(parts) != 2:
        print(f"❌ 项目路径格式错误，应为 'owner/repo'，当前为: {PROJECT_PATH}")
        sys.exit(1)
    return parts[0], parts[1]

def list_open_mrs(owner, repo):
    """列出所有打开的合并请求"""
    url = f"{API_BASE}/repos/{owner}/{repo}/pulls"
    params = {"state": "open", "page": 1, "per_page": 50}
    resp = requests.get(url, headers=get_headers(), params=params)
    if resp.status_code != 200:
        print(f"❌ 获取MR列表失败: {resp.status_code}")
        print(resp.text)
        return []
    return resp.json()

def list_issues(owner, repo, state="open"):
    """列出所有 issues"""
    url = f"{API_BASE}/repos/{owner}/{repo}/issues"
    params = {"state": state, "page": 1, "per_page": 50}
    resp = requests.get(url, headers=get_headers(), params=params)
    if resp.status_code != 200:
        print(f"❌ 获取Issue列表失败: {resp.status_code}")
        print(resp.text)
        return []
    return resp.json()

def add_comment(owner, repo, pr_number, comment):
    """为PR添加评论"""
    url = f"{API_BASE}/repos/{owner}/{repo}/pulls/{pr_number}/comments"
    data = {"body": comment}
    resp = requests.post(url, headers=get_headers(), json=data)
    return resp.status_code in [200, 201], resp.text

def approve_pr(owner, repo, pr_number):
    """批准PR（合并PR）"""
    url = f"{API_BASE}/repos/{owner}/{repo}/pulls/{pr_number}/merge"
    data = {"merge_method": "merge"}
    resp = requests.put(url, headers=get_headers(), json=data)
    return resp.status_code == 200, resp.text

def quick_approve(owner, repo, pr_number, comment="/lgtm"):
    """快速批准：添加评论并批准"""
    print(f"处理 PR #{pr_number}...")
    success, msg = add_comment(owner, repo, pr_number, comment)
    if not success:
        print(f"❌ 添加评论失败: {msg}")
        return False
    print("  ✓ 评论已添加")

    # success, msg = approve_pr(owner, repo, pr_number)
    # if not success:
    #     print(f"❌ 批准失败: {msg}")
    #     return False
    # print(f"  ✓ PR #{pr_number} 已批准")
    return True

def main():
    if not GITCODE_TOKEN:
        print("❌ 未设置 GITCODE_TOKEN 环境变量")
        print("\n请先设置环境变量：")
        print("  export GITCODE_TOKEN=your_token_here")
        print("\n或单次使用：")
        print("  GITCODE_TOKEN=your_token_here python3 gitcode_helper.py list")
        print("\n使用方式:")
        print("  python3 gitcode_helper.py list       # 列出所有打开的PR")
        print("  python3 gitcode_helper.py issues     # 列出所有打开的Issue")
        print("  python3 gitcode_helper.py issues all # 列出所有Issue（包括关闭的）")
        print("  python3 gitcode_helper.py 226        # 为PR #226添加评论")
        sys.exit(1)

    print("🔧 GitCode 快速审查工具")
    print("="*40)

    # 解析项目路径
    owner, repo = get_owner_repo()
    print(f"项目: {PROJECT_PATH}")

    if len(sys.argv) == 1:
        # 交互模式：列出PR供选择
        print("\n📋 打开的合并请求列表:")
        prs = list_open_mrs(owner, repo)
        if not prs:
            print("暂无打开的PR。")
            return

        for i, pr in enumerate(prs):
            print(f"{i+1}. #{pr['number']}: {pr['title'][:50]}... (由 {pr['user']['login']} 创建)")

        try:
            choice = input("\n请输入序号处理对应PR，或直接输入PR编号: ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(prs):
                pr_number = prs[int(choice)-1]["number"]
            else:
                pr_number = int(choice)
        except:
            print("输入无效。")
            return

        comment = input("评论内容 (直接回车使用 '/lgtm'): ").strip() or "/lgtm"
        quick_approve(owner, repo, pr_number, comment)

    elif len(sys.argv) == 2 and sys.argv[1] == "list":
        # 列出模式
        prs = list_open_mrs(owner, repo)
        for pr in prs:
            print(f"#{pr['number']:4} | {pr['title'][:60]:60} | {pr['html_url']}")

    elif len(sys.argv) >= 2 and sys.argv[1] == "issues":
        # 列出 issues
        state = sys.argv[2] if len(sys.argv) > 2 else "open"
        issues = list_issues(owner, repo, state)
        for issue in issues:
            print(f"#{issue['number']:4} | {issue['title'][:60]:60} | {issue['html_url']}")

    elif len(sys.argv) >= 2:
        # 命令模式: python gitcode_helper.py <pr_number> [comment]
        try:
            pr_number = int(sys.argv[1])
            comment = sys.argv[2] if len(sys.argv) > 2 else "/lgtm"
            quick_approve(owner, repo, pr_number, comment)
        except ValueError:
            print("❌ PR编号必须是数字")

if __name__ == "__main__":
    main()
