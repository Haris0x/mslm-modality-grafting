---
name: mslm-conventions
description: Notebook/report style and Kaggle run rules the user requires for MSLM thesis work
metadata:
  node_type: memory
  type: feedback
  originSessionId: a25c06b1-4d23-4804-8c33-a9220a2d8566
  modified: 2026-10-24T20:44:34.997Z
---

- Notebook comments/markdown must be neutral: never "you/your", never read as assistant-written.
- Kaggle titles "MSLM Cycle<N> <NN> - <Title>"; local files cycle<N>_<NN>_<slug>.ipynb. Start with an intro markdown cell (Objective, Reference/Candidates, Setup/Method, Acceptance criterion, Procedure, Runtime configuration, Persistence); end with an "Observations" cell with blank prompts.
- Kaggle: quick small-subset check before any long run; long runs (>~15 min) as background Save & Run All; always save version with outputs; always stop GPU session.
- Create new thesis notebooks proactively when needed.
- Word reports: Calibri 11, A4, 1" margins, headings #1F3864 / H2 #2E5597, table header fill #DCE6F1, grey borders, page-number footer; built with docx-js.
- User sometimes wants Roman Urdu + English mixed text (e.g. voice-note scripts for supervisors).

**Why:** Stated preferences carried over from the claude.ai project session.
**How to apply:** Any notebook, report, or Kaggle run for [[mslm-thesis-project]].
