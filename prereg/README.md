# Pre-registration log

`log_zh.md` is the log referred to in Appendix H of the paper. It was kept in Chinese while the study ran; each test's
setup and support/refutation criteria were written into it before the corresponding runs, and results were appended afterwards.
Entries are in chronological order and carry their dates (Dec 25-30, 2026; some with UTC times).

Changes for the anonymous release (marked in the text where content was removed):
- the person who chose between candidate methods is written as "作者" (the authors);
- two clauses that excluded methods used in an earlier, unrelated project of the authors are replaced by a bracketed note;
- one line about drafting the paper was removed, and references to local folders were replaced by the paths in this repository.
Nothing else was changed; in particular no criterion, number or timestamp was edited.

How the log maps to the paper:

| Log | Paper |
|---|---|
| 第 1 份 (2406.00120) | Noisy RMs / TDM (Li et al., 2024) |
| 第 2 份 (Prob-IRM) | Prob-IRM (Parać et al., 2024), incl. the noise analysis (Appendix F.3) |
| 第 3 份 (Ground-Compose-Reinforce) | GCR (Li et al., 2025) |
| 第 4 份 (NUDGE) | Fourth, post-hoc re-examination (Appendix F.7) |
| 命题 1 (coverage-only) and 命题 1′ (with J_E) | Theorem 1, Section 6.1 |
| 命题 2, 定理 2′, shaping check (塑形检验), 检验 A | Theorem 3 (progress signal), Section 6.2 |
| 命题 3 | Theorem 2 (state information), Section 6.3 |
| 检验 B (two mechanisms) | Dissociation test, Section 6.4 |

Paths mentioned in the log: `noise/noise.jsonl` → `results/rm/noise.jsonl`; `noise/author-code/` → `results/authors_code/`;
`results/` → `results/rm/`; NUDGE logs → `results/nudge/`.
