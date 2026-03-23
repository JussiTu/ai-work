#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
"""
AI Work - personal AI task orchestration via Redmine + GitHub
Usage:
  python work.py list              # show open issues
  python work.py run <issue_id>    # send issue to Claude, post result back
  python work.py done <issue_id>   # mark issue as done
  python work.py watch             # auto-verify and drive tickets through workflow
"""

import os
import re
import time
import datetime
import subprocess
import requests
import anthropic

# --- Config ---
from config import REDMINE_URL, REDMINE_API_KEY, ANTHROPIC_API_KEY

# Statuses
STATUS_NEW = 1
STATUS_IN_PROGRESS = 2
STATUS_DONE = 3
STATUS_REVIEWING = 4
STATUS_APPROVED = 5
STATUS_IMPLEMENTING = 6
STATUS_IN_REVIEW = 7

# --- Redmine helpers ---

def redmine_get(path):
    r = requests.get(
        f"{REDMINE_URL}{path}",
        headers={"X-Redmine-API-Key": REDMINE_API_KEY}
    )
    r.raise_for_status()
    return r.json()

def redmine_put(path, data):
    r = requests.put(
        f"{REDMINE_URL}{path}",
        headers={"X-Redmine-API-Key": REDMINE_API_KEY, "Content-Type": "application/json"},
        json=data
    )
    r.raise_for_status()

def get_issue(issue_id):
    return redmine_get(f"/issues/{issue_id}.json?include=journals")["issue"]

def post_note(issue_id, note, status_id=None):
    payload = {"notes": note}
    if status_id:
        payload["status_id"] = status_id
    redmine_put(f"/issues/{issue_id}.json", {"issue": payload})

def log_time(issue_id, started_at, elapsed_seconds, comment="", input_tokens=0, output_tokens=0, cost=0.0):
    hours = round(elapsed_seconds / 3600, 4)
    t_read = time.strftime("%H:%M:%S", time.localtime(started_at))
    t_done = time.strftime("%H:%M:%S", time.localtime(started_at + elapsed_seconds))
    full_comment = (f"Read: {t_read}  Published: {t_done}  Elapsed: {elapsed_seconds:.1f}s"
                    f"  Tokens: {input_tokens}in/{output_tokens}out  Cost: ${cost:.4f}")
    if comment:
        full_comment += f"  ({comment})"
    try:
        r = requests.post(
            f"{REDMINE_URL}/time_entries.json",
            headers={"X-Redmine-API-Key": REDMINE_API_KEY, "Content-Type": "application/json"},
            json={"time_entry": {
                "issue_id": issue_id,
                "spent_on": datetime.date.today().isoformat(),
                "hours": max(hours, 0.0001),
                "activity_id": 4,
                "comments": full_comment,
            }}
        )
        r.raise_for_status()
    except Exception as e:
        print(f"  [time log failed: {e}]")

# --- Claude helper ---

SYSTEM_PROMPT = "Write in plain text only. No emoji, no icons, no bullet symbols like - or *. Use numbered lists or plain paragraphs. No markdown formatting."

# Claude Sonnet 4.6 pricing per million tokens
COST_PER_M_INPUT  = 3.0
COST_PER_M_OUTPUT = 15.0

def ask_claude(messages, max_tokens=2048):
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    start = time.time()
    full_response = ""
    input_tokens = 0
    output_tokens = 0

    with client.messages.stream(
        model="claude-sonnet-4-6",
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=messages
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
            full_response += text
        final = stream.get_final_message()
        input_tokens  = final.usage.input_tokens
        output_tokens = final.usage.output_tokens

    elapsed = time.time() - start
    cost = (input_tokens / 1_000_000 * COST_PER_M_INPUT +
            output_tokens / 1_000_000 * COST_PER_M_OUTPUT)
    print(f"\n[{elapsed:.1f}s | in:{input_tokens} out:{output_tokens} | ${cost:.4f}]\n")
    return full_response, elapsed, input_tokens, output_tokens, cost

# --- Conversation history from Redmine journals ---

def build_conversation(issue):
    """Build message history from ticket description + all journal notes."""
    description = issue.get("description", "(no description)")
    subject = issue["subject"]

    # System context
    system = f"""You are an AI assistant helping drive a software development task from idea to implementation.
You are embedded in a ticketing system. Each note in this ticket is part of an ongoing conversation.
The ticket subject is: {subject}

Your job depends on the stage:
- If the ticket is unclear: ask focused questions, post as a note, set status to Reviewing
- If the ticket is clear: describe your implementation plan, ask for approval
- If approved: implement the code, commit to git, open a PR on GitHub
Always read the full note history before responding so you never repeat yourself.

Write in plain text only. No emoji, no icons, no decorative symbols."""

    # Build message list from journal history
    messages = [{"role": "user", "content": f"New ticket created.\n\nSubject: {subject}\n\nDescription:\n{description}"}]

    for journal in issue.get("journals", []):
        notes = journal.get("notes", "").strip()
        if not notes:
            continue
        # Claude's own notes start with "**Auto-verification**" or "**Claude**"
        if notes.startswith("**Auto-verification**") or notes.startswith("**Claude**"):
            # Extract just the content after the header line
            content = "\n".join(notes.split("\n")[2:]).strip()
            messages.append({"role": "assistant", "content": content})
        else:
            messages.append({"role": "user", "content": notes})

    return system, messages

# --- Workflow steps ---

def verify_new_issue(issue):
    issue_id = issue["id"]
    print(f"\n[#{issue_id}] New ticket — running verification...")
    started_at = time.time()

    system, messages = build_conversation(issue)
    messages.append({"role": "user", "content": """Please verify this ticket:
1. Is the subject and description clear enough to act on?
2. What context or detail is missing?
3. Ask up to 3 focused questions if needed.
4. End with verdict: READY or NEEDS MORE DETAIL

If READY, briefly describe your implementation approach and ask for approval."""})

    response, elapsed, tok_in, tok_out, cost = ask_claude(
        [{"role": "user", "content": messages[-1]["content"] if len(messages) == 1 else
          f"Ticket context:\n{messages[0]['content']}\n\n{messages[-1]['content']}"}],
        max_tokens=1024
    )

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    note = f"**Auto-verification** ({timestamp})\n\n{response}"

    if "NEEDS MORE DETAIL" in response.upper():
        post_note(issue_id, note, status_id=STATUS_REVIEWING)
        print(f"[#{issue_id}] Set to Reviewing")
    else:
        post_note(issue_id, note)
        print(f"[#{issue_id}] Looks ready — awaiting approval")

    log_time(issue_id, started_at, time.time() - started_at, "verification", tok_in, tok_out, cost)

def continue_conversation(issue):
    issue_id = issue["id"]
    print(f"\n[#{issue_id}] Updated ticket — continuing conversation...")
    started_at = time.time()

    system, messages = build_conversation(issue)

    # Add instruction based on current state
    messages.append({"role": "user", "content": """The user has updated the ticket or replied to your questions.
Review the full conversation history and:
- If you still need more information, ask remaining questions
- If you have enough, describe your implementation plan clearly and ask: 'Shall I proceed with implementation? Change status to Approved for Implementation to confirm.'
End with: NEEDS MORE DETAIL or READY TO IMPLEMENT"""})

    response, elapsed, tok_in, tok_out, cost = ask_claude(messages, max_tokens=1500)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    note = f"**Claude** ({timestamp})\n\n{response}"

    if "NEEDS MORE DETAIL" in response.upper():
        post_note(issue_id, note, status_id=STATUS_REVIEWING)
    else:
        post_note(issue_id, note)

    log_time(issue_id, started_at, time.time() - started_at, "conversation", tok_in, tok_out, cost)

def implement_issue(issue):
    issue_id = issue["id"]
    print(f"\n[#{issue_id}] Approved — starting implementation...")
    started_at = time.time()
    post_note(issue_id, "**Claude**: Starting implementation...", status_id=STATUS_IMPLEMENTING)

    system, messages = build_conversation(issue)

    # Ask for repo if not mentioned
    full_text = " ".join(m["content"] for m in messages)
    repo_path = extract_repo_path(full_text)

    if not repo_path:
        post_note(issue_id, "**Claude**: Please provide the local path to the git repository where I should implement this. Reply with the full path, e.g. `C:\\Users\\jussi\\myproject`")
        print(f"[#{issue_id}] Asked for repo path")
        return

    messages.append({"role": "user", "content": f"""Generate the complete implementation for this task.
Repository path: {repo_path}

Respond with:
1. A brief description of what you are doing
2. For each file to create or modify, use this exact format:

FILE: path/relative/to/repo/filename.ext
```
full file contents here
```

Only include files that need to change. Be complete — write the full file contents."""})

    response, elapsed, tok_in, tok_out, cost = ask_claude(messages, max_tokens=4096)

    # Parse and write files
    files_written = write_files(response, repo_path)

    if not files_written:
        post_note(issue_id, f"**Claude**: Implementation generated but no files were parsed. Raw response saved above.")
        return

    # Git: branch, commit, push, PR
    slug = re.sub(r"[^a-z0-9]+", "-", issue["subject"].lower())[:40].strip("-")
    branch = f"issue-{issue_id}-{slug}"
    pr_url = git_commit_and_pr(repo_path, branch, issue_id, issue["subject"], files_written)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    files_list = "\n".join(f"- {f}" for f in files_written)
    note = f"**Claude** ({timestamp})\n\nImplementation complete.\n\n**Files changed:**\n{files_list}\n\n**Branch:** `{branch}`\n"
    if pr_url:
        note += f"\n**PR:** {pr_url}"

    post_note(issue_id, note, status_id=STATUS_IN_REVIEW)
    log_time(issue_id, started_at, time.time() - started_at, "implementation", tok_in, tok_out, cost)
    print(f"[#{issue_id}] Done — set to In Review")

def extract_repo_path(text):
    """Look for a Windows or Unix path in the ticket text."""
    patterns = [
        r"repo[:\s]+([A-Za-z]:\\[^\s\n]+)",
        r"repository[:\s]+([A-Za-z]:\\[^\s\n]+)",
        r"`([A-Za-z]:\\[^`\n]+)`",
        r"([A-Za-z]:\\Users\\[^\s\n]+)"
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return None

def write_files(response, repo_path):
    """Parse FILE: blocks from Claude response and write them to disk."""
    written = []
    pattern = r"FILE:\s*(.+?)\n```[^\n]*\n(.*?)```"
    matches = re.findall(pattern, response, re.DOTALL)
    for rel_path, content in matches:
        rel_path = rel_path.strip()
        full_path = os.path.join(repo_path, rel_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        written.append(rel_path)
        print(f"  Written: {full_path}")
    return written

def git_commit_and_pr(repo_path, branch, issue_id, subject, files):
    """Create branch, commit files, push, open PR."""
    def git(cmd):
        result = subprocess.run(
            f"git {cmd}", shell=True, cwd=repo_path,
            capture_output=True, text=True
        )
        if result.returncode != 0:
            print(f"  git {cmd} failed: {result.stderr.strip()}")
        return result

    git(f"checkout -b {branch}")
    for f in files:
        git(f"add {f}")
    git(f'commit -m "issue #{issue_id}: {subject}"')
    git(f"push -u origin {branch}")

    # Try to open PR with gh CLI
    GH = r"C:\Program Files\GitHub CLI\gh.exe"
    pr_url = None
    result = subprocess.run(
        f'"{GH}" pr create --title "#{issue_id}: {subject}" --body "Resolves Redmine issue #{issue_id}" --head {branch}',
        shell=True, cwd=repo_path, capture_output=True, text=True
    )
    if result.returncode == 0:
        pr_url = result.stdout.strip()
        print(f"  PR created: {pr_url}")
    else:
        print(f"  gh pr create failed (is gh CLI installed and authenticated?): {result.stderr.strip()}")

    return pr_url

# --- List and simple commands ---

def list_issues():
    data = redmine_get("/issues.json?project_id=ai-work&status_id=open&sort=priority:desc")
    issues = data.get("issues", [])
    if not issues:
        print("No open issues.")
        return
    print(f"\n{'ID':<5} {'Pri':<8} {'Status':<25} {'Subject'}")
    print("-" * 70)
    for i in issues:
        print(f"{i['id']:<5} {i['priority']['name']:<8} {i['status']['name']:<25} {i['subject']}")
    print()

def run_issue(issue_id):
    issue = get_issue(issue_id)
    started_at = time.time()
    print(f"\n[#{issue_id}] {issue['subject']}")
    print("-" * 60)
    prompt = f"Task: {issue['subject']}\n\n{issue.get('description', '')}"
    response, elapsed, tok_in, tok_out, cost = ask_claude([{"role": "user", "content": prompt}], max_tokens=4096)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    post_note(issue_id, f"**Claude response** ({timestamp}, {elapsed:.1f}s, {tok_in}in/{tok_out}out, ${cost:.4f})\n\n{response}")
    log_time(issue_id, started_at, time.time() - started_at, "run", tok_in, tok_out, cost)
    print(f"[Response saved to issue #{issue_id}]")

def mark_done(issue_id):
    redmine_put(f"/issues/{issue_id}.json", {"issue": {"status_id": STATUS_DONE}})
    print(f"Issue #{issue_id} marked as Done.")

# --- Watch loop ---

def watch(poll_seconds=20):
    print(f"Watching for changes every {poll_seconds}s... (Ctrl+C to stop)\n")

    # Track: issue_id -> (status_id, updated_on)
    state = {}

    def snapshot(issue):
        journals = issue.get("journals", [])
        last_note_by_user = None
        for j in reversed(journals):
            if j.get("notes", "").strip() and not j["notes"].startswith("**"):
                last_note_by_user = j["id"]
                break
        return (issue["status"]["id"], issue.get("updated_on"), last_note_by_user)

    # Seed existing issues
    data = redmine_get("/issues.json?project_id=ai-work&limit=100&sort=id:desc")
    for issue in data.get("issues", []):
        full = get_issue(issue["id"])
        state[issue["id"]] = snapshot(full)
    print(f"Tracking {len(state)} existing issues. Waiting for changes...")

    while True:
        time.sleep(poll_seconds)
        try:
            data = redmine_get("/issues.json?project_id=ai-work&limit=100&sort=id:desc&status_id=*")
            for issue_summary in data.get("issues", []):
                iid = issue_summary["id"]
                issue = get_issue(iid)
                current = snapshot(issue)
                prev = state.get(iid)

                # New issue
                if prev is None:
                    state[iid] = current
                    verify_new_issue(issue)
                    continue

                prev_status, prev_updated, prev_last_user_note = prev
                curr_status, curr_updated, curr_last_user_note = current

                # Status changed to Approved for Implementation
                if curr_status == STATUS_APPROVED and prev_status != STATUS_APPROVED:
                    state[iid] = current
                    implement_issue(issue)
                    continue

                # User added a new note (not Claude's) while in Reviewing
                if (curr_last_user_note != prev_last_user_note and
                        curr_status in (STATUS_REVIEWING, STATUS_NEW)):
                    state[iid] = current
                    continue_conversation(issue)
                    continue

                state[iid] = current

        except Exception as e:
            print(f"[error: {e}]")

# --- Main ---

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "list":
        list_issues()
    elif cmd == "run":
        if len(sys.argv) < 3:
            print("Usage: python work.py run <issue_id>")
            sys.exit(1)
        run_issue(int(sys.argv[2]))
    elif cmd == "done":
        if len(sys.argv) < 3:
            print("Usage: python work.py done <issue_id>")
            sys.exit(1)
        mark_done(int(sys.argv[2]))
    elif cmd == "watch":
        watch()
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
        sys.exit(1)

if __name__ == "__main__":
    main()
