# Session log
<!-- last_commit: 3f8ce4b727b1f8a45c8f1f642274c09dec1689cc -->

Append-only. One entry per work session, newest at the bottom. This exists
because work on this project happens across different machines, IDEs, and
tool sessions that don't share memory with each other -- this file is the
one thing that does.

**Mode: solo.** Just your own running notes -- first person, informal is fine.

---
## 2026-11-16

<!-- TODO: what happened, what was decided, what's unresolved/next. -->

Commits since last entry:
```
3f8ce4b 2026-09-24 Add BLEU, ROUGE-L and F1 for the generated answers, scored against context
60e3ea6 2026-09-23 Measure the fine-tuned retriever: wins in-domain, loses on Set B
2dcf5a6 2026-09-23 Fine-tune the dense retriever on Set A's own train split, plus a live demo
4aec055 2026-09-17 Run the test suite in CI
b4ceb93 2026-08-16 Measure the generation layer: it loses, so the baseline stays the default
8da1736 2026-08-16 README: replace the illustrative ask --json sample with real output
2b06bcb 2026-08-16 Fix a bug in the rewrite: closing punctuation fell between sentence spans
bd33c6e 2026-08-16 Make every published number runnable from a committed script
1c91312 2026-08-16 Rebuild the RAG pipeline around a verbatim-citation invariant
```

---

## 2026-12-02

Engineering loop run by Claude (standard depth: baseline tests, UI and backend start check, ruff bug-class lint, passive secrets scan).

- Tests: **PASS** `pytest` - 23 passed, 8 warnings in 18.65s
- UI/backend: PASS: starts through the launcher and renders (ZERO spec)
- Changed: 
  - removed unused module-level imports in `eval/run_eval.py` (tests re-run, passing)
- Nothing committed. Report: `C:\Projects\engineering\projects\local-pdf-rag.md`

---
