---
name: kaggle-cli-setup
description: "How the Kaggle CLI is installed and authenticated on the user's Windows machine"
metadata:
  node_type: memory
  type: reference
  originSessionId: a25c06b1-4d23-4804-8c33-a9220a2d8566
  modified: 2026-10-24T20:59:06.253Z
---

Kaggle CLI 2.2.5 installed with `pip --user` under Python 3.11; exe is `C:\Users\<user>\AppData\Roaming\Python\Python311\Scripts\kaggle.exe` (not on PATH — call by full path). The bare `python` on PATH is a Microsoft Store stub; use `C:\Program Files\Python311\python.exe`.

Auth: the user's key is a new-style `KGAT_` token; CLI 2.x reads it from `~/.kaggle/access_token` (not `kaggle.json`). Both files exist. Never print the token.

Verified 2026-10-25: `kernels list --mine` shows all six MSLM notebooks (Cycle0 01–04, Cycle1 05–06) under account muhammadharissaeed.

Related: [[mslm-thesis-project]]
