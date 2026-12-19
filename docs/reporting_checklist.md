# Reporting checklist for benchmarks built on curated data (C5; proposed D74, accepted D75; item 10 added D76)

Status: **accepted by the author as proposed, 2026-12-16 (D75 item 3); item 10 (look-ahead in fills) added by the
author, 2026-12-17 (D76 item 2)**; proposed by the agent under D74 (guide C5: "an evaluation and reporting
protocol for energy forecasting benchmarks that takes the provenance mask into account, as a short checklist").
Supplementary Table S13 (S17 before the D75 renumbering) is generated from the table below by `tools/make_nb7_supplement.py`; §7 keeps a short
numbered list. Each item names the finding that motivates it; no number appears here that is not in
`docs/results_summary.md`.

| # | Who | Item | Why (finding) |
|---|---|---|---|
| 1 | Dataset authors | Release the raw files with the cleaned files, and a cell-level provenance mask (measured, filled, replaced, deleted, placeholder). | Without the raw files the curated cells cannot be recovered: a pattern rule reaches a precision of 0.08–0.53 (F10); with them every cell can be labelled exactly (F01, F12). |
| 2 | Dataset authors | Report how many valid readings the cleaning replaced or deleted, per variable, not only how many gaps it filled. | Replaced valid readings are 62.9 % of the filled building cells; 294,712 positive readings were deleted to the placeholder (F03–F05, F55). |
| 3 | Dataset authors | Guard robust-scale outlier rules against a zero scale: in mostly-zero columns, check the scale before flagging, and report removals of a column's highest readings. | In both pipelines the scale collapses to 0 in mostly-zero columns, so every positive reading (HEEW) or the highest 2 % (S-H-ESD) is removed (F29). |
| 4 | Dataset authors | Test a cleaner on gaps injected where the truth is known, by gap length, and report its valid-reading removal rate. | The HEEW cleaning is below a seasonal-naive fill up to 24 h but has no consistent advantage beyond, and changes 2.16 % of BDG2's valid chilled-water readings (F32, F42). |
| 5 | Benchmark users | Report the curated share of the evaluation period per series and level. | Filled cells are 0.24–2.31 % of the scored building cells (F56); aggregates sum curated members (F07). |
| 6 | Benchmark users | Score on measured cells as well as on all published cells, and report the inflation index I. | I is small for buildings (+0.08 % and +0.27 %) but +8.9 % and +11.9 % for the aggregates (F48). |
| 7 | Benchmark users | Score replaced and deleted readings against the raw value, and report the series a version cannot forecast. | Models trained on the published files under-predict the replaced readings far more (F45); 31 building series are absent from them (F53). |
| 8 | Benchmark users | Report ranking stability between scoring conditions: Kendall's τ_b and significant reversals. | Rankings are stable (37 of 6,830 and 110 of 6,967 pair tests reverse significantly), which a reader can only know if it is reported (F46, F50). |
| 9 | Benchmark users | When comparing data versions, separate the training effect from the input effect with swapped inputs. | The input part is a median 81–95 % of the version effect on the replaced readings (F51). |
| 10 | Dataset authors and benchmark users | Flag published fills that interpolate from later values (t+1, t+24, t+168 or t+720 h): they put future information into the published series. Users should not feed such fills to a model as inputs in a forecasting evaluation without saying so. | One hour ahead, a lag input holds a fill made from a value after the issue hour in 0.21–0.99 % of the measured test cells and 57–77 % of the replaced readings; in 0.14–0.77 % of the measured cells that later value is the target itself (F57). |
