# Frozen revised selection rule on 50 fresh positions — December 8, 2026

**The revised planner captured at 43/50 positions (86%), versus 40/50 (80%) for the current planner: three gains, no losses.** Mean full planning time increased from **11.20 to 12.64 seconds**. The live planner remains unchanged.

[Protocol](../../sircus/mjlab/REVISED_RULE_COMPARISON.md) · [Audited summary and all 50 outcomes](summary.json) · [Draft PR #181](https://github.com/kadiru/sircus/pull/181), stacked on #180 · UI `#revisedRuleComparison`

## What was tested

Both methods used the same frozen neural checkpoint and the same 50 new bucket positions, excluded from prior recorded targets by at least 5 mm. Each method had at most one drop per position at **64 substeps**. All choices were frozen before any test drop; outcomes could not change later choices.

The current planner supplies its usual checked shot. The revised method preserves that exact shot, also obtains an expanded-library candidate, and applies the already frozen prediction rule. The forecast includes up to two board contacts and one table contact. When both forecasts are supported, the alternative must have positive margin and improve it by more than **5 mm**. When the baseline forecast is incomplete, a supported alternative may replace it if its absolute predicted margin exceeds **5 mm**. No model, threshold or forecast was fitted in this comparison.

Capture requires the first rebound to be on the board, followed by one continuous second with the whole ball inside the bucket. Later board, table, rim and robot contacts remain allowed. Invalid physics never counts as capture.

## Results

| Metric | Current | Revised |
|---|---:|---:|
| Captures / 50 positions | **40 (80%)** | **43 (86%)** |
| Direct captures | 31 | 33 |
| Table-assisted captures | 9 | 10 |
| Balls released | 49 | 49 |
| Valid released misses | 8 | 5 |
| Setup declines | 1 | 1 |
| Invalid-physics releases | 1 | 1 |
| Mean full planning request | 11.2025 s | 12.6388 s |
| Median full planning request | 6.082 s | 8.288 s |
| 90th-percentile full planning request | 30.052 s | 30.145 s |

Both captured at 40 positions; only the revised method captured at three; neither captured at seven. The revised method retained **43 exact current commands**, with identical outcomes in all 43, and chose six expanded commands. Three expanded choices added captures; the other three retained captures. Both methods declined the same remaining setup.

All three gains used the rule that permits a supported alternative when the baseline forecast is incomplete:

| Bucket X, Y (mm) | Current | Revised |
|---|---|---|
| 724.702, −141.841 | Miss | Direct capture |
| 702.568, −80.623 | Miss | Direct capture |
| 1138.658, −134.124 | Miss | Table-assisted capture |

The shared invalid release was at **(581.024, −291.807) mm**. The unchanged physics guard flagged `through_wall_after_entry`; both releases retained the ball for at most **0.0861 s**. They remain failures in both /50 scores, not accepted captures.

## Planning-time interpretation

Two persistent CPU searches ran concurrently, each with a **30-second decision budget**. The current comparison reuses the same current-planner lane used by the revised method. Revised full-request time is measured from paired search start through selection completion; it includes selection once. Request time can exceed 30 seconds because the decision budget excludes result/receipt overhead.

This is **not an equal-CPU-cost comparison or independent timing trials**. The revised method runs two searches and waits for both. Mean selection overhead was **0.051 s**; mean sum of the two request durations was **22.81 s**, which is not a measurement of CPU execution time. Worker initialization, simulation, browser/HTTP and GPU queue wait are excluded. The observed tradeoff is three additional first-drop captures for about **1.44 seconds** more mean planning wait.

## Evidence and limits

- **116 native64 releases:** 98 test drops plus **18 controls**, all controls passing their expected positive/negative outcomes.
- Independent preflight/final audits passed **156,682 / 177,186 checks**, binding source, frozen choices, full proof dependencies, native identities and independent scoring.
- Exclusive 4090 lease: **393.368 seconds**, then released. The 4070 workload and Isaac setup were untouched.
- Frozen producer: `a4b438766287d2ca85a25926de35fdf395dc1b76`; source archive SHA-256: `fc6c239878229858c09960541cb2772805aa810bcc061545d63362d06a6814a8`.
- **96 focused Python tests, 16 JavaScript tests and producer [GitHub CI](https://github.com/kadiru/sircus/actions/runs/48225503680) passed.** Results are published, API-verified and visually verified at `#revisedRuleComparison`. All prior fields and 17 videos remain; no service restart or live-planner promotion.

This is first-drop evidence at 50 fresh positions, with simulated arms held at checked endpoints. It does not establish repeatability at every position, continuous driven-arm execution, perception or real-world performance. The revised method still has **five flight misses, one setup decline and one invalid-physics release**. No retraining, automatic next experiment or default switch was performed. Review those remaining failures and the additional planning cost before deciding whether to promote the revised selector.
