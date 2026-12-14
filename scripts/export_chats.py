"""Export Claude Code session logs (.jsonl) to readable Markdown: user messages and assistant replies only,
with system reminders, tool calls/outputs and thinking removed, and private details redacted."""
import json, os, re, sys

SRC, OUT = sys.argv[1], sys.argv[2]
# Private words to redact (one per line, e.g. an employer name or a work e-mail domain) are read from a file kept
# outside the repository: ~/.mslm_redact.txt. E-mail addresses on those domains become "[work email removed]".
PRIVATE = [w.strip() for w in open(os.path.expanduser("~/.mslm_redact.txt"), encoding="utf-8") if w.strip()]     if os.path.exists(os.path.expanduser("~/.mslm_redact.txt")) else []
REDACT = [(re.compile(r"[A-Za-z0-9._%+-]+@" + re.escape(w) + r"\.[a-z.]+", re.I), "[work email removed]") for w in PRIVATE] +          [(re.compile(re.escape(w), re.I), "[employer removed]") for w in PRIVATE] + [
    (re.compile(r"\b(KGAT_[A-Za-z0-9]{8,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9-]{20,})\b"), "[secret removed]"),
    (re.compile(r'("key"\s*:\s*")[0-9a-f]{32}(")'), r"\1[secret removed]\2"),
]
STRIP = [re.compile(r"<system-reminder>.*?</system-reminder>", re.S), re.compile(r"<command-[a-z-]+>.*?</command-[a-z-]+>", re.S),
         re.compile(r"<local-command-[a-z-]+>.*?</local-command-[a-z-]+>", re.S)]


def clean(t):
    for p in STRIP:
        t = p.sub("", t)
    for p, r in REDACT:
        t = p.sub(r, t)
    return t.strip()


def texts(content, role):
    if isinstance(content, str):
        return [content]
    out = []
    for b in content or []:
        if b.get("type") == "text":
            out.append(b["text"])
        elif b.get("type") == "image" and role == "user":
            out.append("[image attached]")
    return out


os.makedirs(OUT, exist_ok=True)
index = []
for fn in sorted(os.listdir(SRC)):
    if not fn.endswith(".jsonl"):
        continue
    msgs = []
    for line in open(os.path.join(SRC, fn), encoding="utf-8"):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") not in ("user", "assistant") or e.get("isMeta") or e.get("isSidechain"):
            continue
        m = e.get("message") or {}
        role = m.get("role")
        if role == "user" and isinstance(m.get("content"), list) and any(b.get("type") == "tool_result" for b in m["content"]):
            continue
        body = clean("\n\n".join(texts(m.get("content"), role)))
        if not body or body in ("Tool loaded.",):
            continue
        ts = (e.get("timestamp") or "")[:16].replace("T", " ")
        if msgs and msgs[-1][0] == role and role == "assistant":
            msgs[-1][2] += "\n\n" + body
        else:
            msgs.append([role, ts, body])
    if not msgs:
        continue
    start = msgs[0][1][:10]
    name = f"{start}_{fn[:8]}.md"
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(f"# Session {fn[:8]} ({msgs[0][1]} to {msgs[-1][1]} UTC)\n\n")
        for role, ts, body in msgs:
            f.write(f"## {'Haris' if role == 'user' else 'Claude'} · {ts}\n\n{body}\n\n")
    index.append((name, msgs[0][1], msgs[-1][1], sum(r == "user" for r, _, _ in msgs)))
with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
    f.write("# Working sessions\n\nTranscripts of the Claude Code working sessions for this thesis: messages and replies only "
            "(tool calls, tool output and system text removed; private details redacted).\n\n| File | From (UTC) | To (UTC) | Messages from Haris |\n|---|---|---|---|\n")
    for n, a, b, k in index:
        f.write(f"| [{n}]({n}) | {a} | {b} | {k} |\n")
print(index)
