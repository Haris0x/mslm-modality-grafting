---
name: kaggle-secrets-and-autonomy
description: Kaggle HF_TOKEN secret only reaches editor-started runs; user lets Claude drive Kaggle via Claude in Chrome and work unattended
metadata:
  node_type: memory
  type: feedback
  originSessionId: a25c06b1-4d23-4804-8c33-a9220a2d8566
  modified: 2026-10-25T17:45:08.140Z
---

- `kaggle kernels push` runs do NOT receive Kaggle Secrets (HF_TOKEN read fails with "Connection error trying to communicate with service"), even when the secret is ticked in the editor. Gated models (PaliGemma 2) need a run started from the editor: Save Version → Save & Run All (Commit). The editor Secrets list can take ~10 s to render in the automated tab; an empty list right after opening is not proof the secret is gone (user confirmed HF_TOKEN exists, 2026-10-25).
- User said "you can use Claude MCP" → use Claude in Chrome (their logged-in Chrome) for Kaggle UI steps (attach secrets, Save Version, stop sessions via the active-events panel bottom-left).
- 2026-10-25: user went out and asked Claude to act as an automated agent needing no input — continue multi-step work (run, fix, rerun, commit locally) without stopping for confirmation; still never type tokens or push to remotes.

**Why:** Avoids repeated failed CLI runs and unnecessary questions while the user is away.
**How to apply:** Kaggle runs for [[mslm-thesis-project]]; see [[kaggle-cli-setup]].
