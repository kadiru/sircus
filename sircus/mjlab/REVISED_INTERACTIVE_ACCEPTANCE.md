# Revised planner: HTTP acceptance

The acceptance exercises the same Plan → preview → Drop endpoints used by the UI.
It compares `hybrid` (the current checked planner) with `revised` (current and
expanded searches followed by the frozen revised selection rule).

- Freeze ten new bucket placements with seed `2026120911`: four interior, four
  perimeter and two near fixed bases, each at least 5 mm from archived placements.
  Include the prior 50-position comparison and all supplied interactive history.
- Freeze computational source, audited model/configuration, scoring, coordinates
  and alternating method order before any drop. No fitting or outcome-based tuning.
- Each method independently plans through the HTTP endpoint, presents both arm
  poses, then executes that exact saved request once. Revised uses two parallel
  CPU searches; these are **not** equal CPU budgets or shared paired current lanes.
- Persist intent before POST/drop. Resume only the saved job; an ambiguous POST
  is never repeated. Exercise stale-token rejection and duplicate-drop rejection.
- Bound the comparison to 20 releases at 64 substeps. A setup decline remains in
  the ten-position denominator. Later robot/table contacts are allowed after the
  first board bounce; capture requires whole-ball entry and one second retained.
- Independently verify selected commands, recursive approach/IK proof files,
  measured starting poses, native options, source hashes and dense trace scoring.
  The prior comparison's 18 controls are inherited evidence, **not fresh controls**.
- Report HTTP planning wall time separately from native simulation time. Retain
  failures and invalid physics. Do not promote a planner based on partial results.

Run on the service host against a dedicated staging instance first:

```sh
python -m sircus.mjlab.revised_interactive_check freeze \
  --base-url http://127.0.0.1:18783 \
  --comparison-study <audited-revised-rule-comparison> \
  --comparison-audit <independent-comparison-audit.json> \
  --evidence-root <staging-planner-evidence> \
  --history-evidence <previous-live-planner-evidence> \
  --assets <pinned-robot-assets> --output <new-acceptance-output>
```

Use the same arguments with `run` to send the bounded HTTP requests; `audit`
performs only read-only evidence checks and writes its separate audit receipt.
The staging service owns each 4090 lease. Neither the runner nor auditor stops
other workloads, touches the 4070, changes Isaac or invokes physical hardware.
