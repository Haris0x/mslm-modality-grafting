---
name: commit-identity
description: Personal project - commits/PRs only as Haris <chhipaharis@gmail.com>; never the work address or Claude attribution
metadata:
  type: feedback
---

MSLM is a personal project. Commits use Haris <chhipaharis@gmail.com> (set in the repo's local git config; the machine's global git email is the user's work address and must not be used here). Never put Claude's name on commits or PRs: no "Co-Authored-By: Claude" trailer, no "Generated with Claude Code" line.

**Why:** the user said (2026-11-28) commits and PRs must use their identity, never Claude's, and that this personal project "should never contain my work address or anything that is related". History was rewritten on 2026-11-28 (trailers removed, emails changed) and force-pushed to Haris0x/mslm-modality-grafting (private).

**How to apply:** before committing in any new clone or repo for this project, check `git config user.email` is the personal address. Don't add work-related names, emails or paths to files. See [[mslm-conventions]].
