"""PreToolUse hook of the test sessions: nothing outside the session's own folder may be read, searched or run, and every call is logged. Same for every arm.
In the first run a session without the handbook found its rules in a transcript on this disk."""
import json, os, re, sys
ROOT = os.path.realpath(sys.argv[1]); e = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace")); t, i = e.get("tool_name"), e.get("tool_input") or {}
inside = lambda p: os.path.normcase(os.path.realpath(os.path.join(e.get("cwd") or ROOT, p))).startswith(os.path.normcase(ROOT))
def bad():
    if t in ("Read", "Write", "Edit"): return not inside(i.get("file_path", ""))
    if t == "Grep": return not inside(i.get("path") or ".") or ".." in (i.get("glob") or "")
    if t == "Skill": return False
    if t != "Bash": return True
    c = re.sub(r"/([a-zA-Z])/", lambda m: m[1] + ":/", i.get("command", "")) if os.name == "nt" else i.get("command", ""); own = c.replace("\\\\", "/").replace("\\", "/")
    for r in {ROOT, e.get("cwd") or ROOT}: own = re.sub(re.escape(r.replace("\\", "/")), "", own, flags=re.I)
    if "nsk-code-" in own and not re.search(r"nsk-(code|gen)-(?!" + re.escape(os.path.basename(ROOT)[-8:]) + ")", own): own = re.sub(r"[^\s\"']*" + re.escape(os.path.basename(ROOT)), "", own)
    return bool(re.search(r"[a-zA-Z]:/|\.\.|~|\bUsers\b|\.claude/projects|environ|expanduser|\bhome\b|os\.walk|rglob|scandir|\bfind /|\$HOME|%USERPROFILE%|/mnt/|/tmp", own, re.I))
b = bad(); open(os.path.join(ROOT, "calls.jsonl"), "a", encoding="utf-8").write(json.dumps({"tool": t, "denied": b, "input": {k: str(v)[:400] for k, v in i.items() if k in ("file_path", "path", "pattern", "command", "skill", "args")}}, ensure_ascii=False) + "\n")
if b: print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": "Only the current folder and the installed skills may be used in this session."}}))
