/** Two-step simulation workflow. No robot, policy, or playback side effects. */
const vector = (v, n) => Array.isArray(v) && v.length === n && v.every(Number.isFinite);
const sameXY = (a, b) => vector(a, 2) && vector(b, 2) && a.every((v, i) => Math.abs(v - b[i]) < 1e-9);
const states = new Set(['queued', 'planning', 'ready', 'no_setup', 'running', 'completed', 'failed', 'expired']);
const terminal = new Set(['ready', 'no_setup', 'completed', 'failed', 'expired']);
export function hasNativePreview(preview) {
  const c = preview?.configuration;
  return preview?.status === 'feasible' && vector(c?.board_center_m, 3) && vector(c?.release_center_m, 3)
    && vector(c?.board_quaternion_wxyz, 4) && c.board_quaternion_wxyz.some(v => v !== 0)
    && ['link_positions10', 'link_positions14'].every(key => Array.isArray(c[key]) && c[key].length >= 2 && c[key].every(p => vector(p, 3)))
    && ['q10', 'q14'].every(key => Array.isArray(c[key]) && c[key].length > 0 && c[key].every(Number.isFinite));
}
export function physicsViewerResult(value, id) {
  const c = value?.configuration || {};
  return { ...value, request_id: id, method: 'interactive_physics', success: value?.capture === true,
    configuration: { ...c, board_center: c.board_center_m, release_center: c.release_center_m },
    metrics: { tilt_deg: c.tilt_deg, retention_s: value?.retention_s },
    trajectory: value?.status === 'completed' && Array.isArray(value.trajectory) ? value.trajectory : [] };
}
export function physicsProgress(snapshot) {
  const p = snapshot?.progress || {}, parts = [];
  if (Number.isInteger(p.proposed) && p.proposed >= 0) parts.push(`${p.proposed} candidates`);
  if (Number.isFinite(p.wait_s) && p.wait_s >= 0) parts.push(`Waiting ${Math.floor(p.wait_s)} s`);
  const elapsed = snapshot?.planning_elapsed_s ?? p.elapsed_s;
  if (Number.isFinite(elapsed) && elapsed >= 0) parts.push(`Elapsed ${Math.floor(elapsed)} s`);
  return parts.join(' · ');
}
/** Read saved native results without planning, simulation, or reconstructing flight. */
export function savedPhysicsRecordings(study) {
  const section = study?.interactive_recordings;
  if (section?.version !== 'sircus-interactive-recordings-v1' || !Array.isArray(section.recordings)) return [];
  const ids = new Set();
  return section.recordings.filter(row => {
    const r = row?.result, trace = r?.trajectory;
    if (typeof row?.id !== 'string' || !row.id || ids.has(row.id) || typeof row.label !== 'string'
        || r?.status !== 'completed' || !vector(r.bucket_xy_m, 2)
        || !hasNativePreview({ ...r, status: 'feasible' }) || typeof r.capture !== 'boolean'
        || r.provenance?.substeps !== 64 || typeof r.provenance?.native_release_id !== 'string'
        || !r.provenance.native_release_id || !/^[a-f0-9]{64}$/i.test(r.provenance?.native_cache_sha256 || '')
        || r.scalar_score_audit_passed !== true || !Array.isArray(trace) || trace.length < 2
        || !trace.every((p, i) => Number.isFinite(p.time) && p.time >= 0 && vector(p.ball, 3)
          && (i === 0 || p.time > trace[i - 1].time))) return false;
    ids.add(row.id); return true;
  }).map(row => ({
    ...row, explanation: typeof row.explanation === 'string' ? row.explanation : '',
    markers: (Array.isArray(row.markers) ? row.markers : []).filter(marker =>
      Number.isFinite(marker?.time) && typeof marker.label === 'string'
      && marker.time >= row.result.trajectory[0].time && marker.time <= row.result.trajectory.at(-1).time),
  }));
}
/** Display only reported measurements; incomplete or inconsistent totals stay pending. */
export function clearanceExpansionSummary(study) {
  const section = study?.clearance_expansion_study;
  if (!section || typeof section !== 'object' || Array.isArray(section)) return null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const seconds = value => Number.isFinite(value) && value >= 0 ? value : null;
  const total = count(section.total_positions);
  const labels = { current_planner: 'Current planner', clearance_expansion: 'Wider clearance search' };
  const methods = Object.entries(labels).map(([id, label]) => {
    const raw = section.comparison?.methods?.[id] || {};
    const values = Object.fromEntries(['positions', 'admitted', 'released', 'captures', 'unresolved', 'flight_misses', 'robot_contacts'].map(key => [key, count(raw[key])]));
    const complete = total > 0 && Object.values(values).every(value => value !== null)
      && values.positions === total && values.captures <= values.released && values.released <= values.admitted
      && values.admitted <= total && values.unresolved === total - values.admitted
      && values.flight_misses <= values.released - values.captures && values.robot_contacts <= values.released;
    const timing = section.comparison?.latency?.[id] || {};
    return { id, label, ...values, complete, median_s: seconds(timing.median_s), max_s: seconds(timing.max_s) };
  });
  const rawPair = section.comparison?.paired || {};
  const paired = Object.fromEntries(['gained', 'lost', 'both', 'neither', 'changed_positions'].map(key => [key, count(rawPair[key])]));
  const pairComplete = ['gained', 'lost', 'both', 'neither'].every(key => paired[key] !== null)
    && paired.gained + paired.lost + paired.both + paired.neither === total
    && paired.both + paired.lost === methods[0].captures && paired.both + paired.gained === methods[1].captures;
  const status = typeof section.status === 'string' ? section.status : 'unknown';
  return {
    status, phase: typeof section.phase === 'string' ? section.phase : '', total,
    prepared: count(section.prepared_positions), completed: count(section.completed_releases), planned: count(section.planned_releases),
    methods, paired: pairComplete ? paired : null,
    complete: status === 'completed' && methods.every(row => row.complete),
    audit: typeof section.audit_status === 'string' ? section.audit_status : null,
    scope: typeof section.scope === 'string' ? section.scope : '',
    next: typeof section.next === 'string' ? section.next : '',
    source: typeof section.source === 'string' ? section.source : '',
  };
}
/** Neural-study progress is evidence-only; final scores require the completed audit. */
export function neuralShotSummary(study) {
  const section = study?.neural_shot_study;
  if (!section || typeof section !== 'object' || Array.isArray(section)) return null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const seconds = value => Number.isFinite(value) && value >= 0 ? value : null;
  const splits = Object.entries({ train: 'Training', validation: 'Validation', test: 'Final test' }).map(([id, label]) => {
    const progress = section.progress?.[id] || {};
    const positions = count(section.split_positions?.[id]);
    const prepared = count(progress.prepared_positions);
    const released = count(progress.completed_releases), planned = count(progress.planned_releases);
    return { id, label, positions, prepared: prepared !== null && (positions === null || prepared <= positions) ? prepared : null,
      released, planned: planned !== null && (released === null || planned >= released) ? planned : null,
      baseline_prepared: count(progress.baseline_prepared_positions), neural_prepared: count(progress.neural_prepared_positions) };
  });
  const total = splits.find(row => row.id === 'test').positions;
  const labels = { current_planner: 'Current planner', clearance_expansion: 'Wider search', neural_selector: 'Learned selector' };
  const methods = Object.entries(labels).map(([id, label]) => {
    const raw = section.comparison?.methods?.[id] || {};
    const values = Object.fromEntries(['positions', 'admitted', 'released', 'captures', 'unresolved', 'robot_contacts'].map(key => [key, count(raw[key])]));
    const timing = section.comparison?.latency?.[id] || {};
    const median = seconds(timing.median_s), p90 = seconds(timing.p90_s);
    return { id, label, ...values, median_s: median, p90_s: p90 !== null && (median === null || p90 >= median) ? p90 : null,
      valid: total > 0 && Object.values(values).every(value => value !== null) && values.positions === total
        && values.captures <= values.released && values.released <= values.admitted && values.admitted <= total
        && values.unresolved === total - values.admitted && values.robot_contacts <= values.released };
  });
  const status = typeof section.status === 'string' ? section.status : 'unknown';
  const audit = typeof section.audit_status === 'string' ? section.audit_status : null;
  const complete = status === 'completed' && audit === 'passed' && methods.every(row => row.valid);
  return { status, phase: typeof section.phase === 'string' ? section.phase : '', audit, splits, methods, total, complete,
    next: typeof section.next === 'string' ? section.next : '',
    error: typeof section.error === 'string' ? section.error : '',
    gpu_seconds: seconds(section.gpu_lease_s), gpu_budget_seconds: seconds(section.gpu_cap_s) };
}
/** Planning deadlines are separate from native flight outcomes; audited totals only. */
export function planningBudgetSummary(study) {
  const section = study?.planning_budget_study;
  if (!section || typeof section !== 'object' || Array.isArray(section)) return null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const seconds = value => Number.isFinite(value) && value >= 0 ? value : null;
  const total = count(section.budgets?.positions), budget = seconds(section.budgets?.planning_s);
  const progress = section.progress || {};
  const prepared = count(progress.prepared), planned = count(progress.planned);
  const releases = count(progress.completed_releases), plannedReleases = count(progress.planned_releases);
  const labels = { current_planner: 'Current planner', neural_selector: 'Learned selector' };
  const methods = Object.entries(labels).map(([id, label]) => {
    const raw = section.comparison?.methods?.[id] || {};
    const values = Object.fromEntries(['attempts', 'releases', 'captures', 'deadline_reached', 'no_candidate', 'robot_contacts'].map(key => [key, count(raw[key])]));
    const timing = section.comparison?.latency?.[id] || {};
    const median = seconds(timing.median_s), p90 = seconds(timing.p90_s), maximum = seconds(timing.max_s);
    const lifecycle = section.comparison?.timing?.[id] || {};
    const matchingRate = (value, numerator) => Number.isFinite(value) && total > 0 && numerator !== null
      && Math.abs(value - numerator / total) < 1e-9;
    return { id, label, ...values, median_s: median,
      startup_median_s: seconds(lifecycle.startup?.median_s),
      end_to_end_median_s: seconds(lifecycle.end_to_end?.median_s),
      p90_s: p90 !== null && (median === null || p90 >= median) ? p90 : null,
      max_s: maximum !== null && (p90 === null || maximum >= p90) && (median === null || maximum >= median) ? maximum : null,
      valid: total > 0 && Object.values(values).every(value => value !== null)
        && values.attempts === total && values.captures <= values.releases && values.releases <= total
        && values.releases + values.no_candidate === total && values.deadline_reached <= total
        && values.robot_contacts <= values.releases
        && matchingRate(raw.capture_rate, values.captures) && matchingRate(raw.setup_rate, values.releases) };
  });
  const rawPair = section.comparison?.paired || {};
  const paired = Object.fromEntries(['gained', 'lost', 'both', 'neither'].map(key => [key, count(rawPair[key])]));
  const pairValid = total > 0 && Object.values(paired).every(value => value !== null)
    && paired.gained + paired.lost + paired.both + paired.neither === total
    && paired.both + paired.lost === methods[0].captures && paired.both + paired.gained === methods[1].captures;
  const status = typeof section.status === 'string' ? section.status : 'unknown';
  const audit = typeof section.audit_status === 'string' ? section.audit_status : null;
  return { status, phase: typeof section.phase === 'string' ? section.phase : '', audit, total, budget,
    prepared: prepared !== null && (planned === null || prepared <= planned) ? prepared : null,
    planned: planned !== null && (total === null || planned === total * methods.length) ? planned : null,
    releases, planned_releases: plannedReleases !== null && (releases === null || plannedReleases >= releases)
      && (total === null || plannedReleases <= total * methods.length) ? plannedReleases : null,
    methods, paired: pairValid ? paired : null,
    complete: status === 'completed' && audit === 'passed' && budget > 0 && methods.every(row => row.valid) && pairValid,
    next: typeof section.next === 'string' ? section.next : '', error: typeof section.error === 'string' ? section.error : '' };
}
/** Read-only worker comparison. Predictions and partial runs are never capture evidence. */
export function fastPlanningSummary(study) {
  const section = study?.fast_planning_study;
  if (!section || typeof section !== 'object' || Array.isArray(section)) return null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const seconds = value => Number.isFinite(value) && value >= 0 ? value : null;
  const stats = (raw = {}) => {
    raw = raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {};
    const mean = seconds(raw.mean_s), median = seconds(raw.median_s), p90 = seconds(raw.p90_s), maximum = seconds(raw.max_s);
    return { mean_s: mean !== null && (maximum === null || mean <= maximum) ? mean : null, median_s: median,
      p90_s: p90 !== null && (median === null || p90 >= median) ? p90 : null,
      max_s: maximum !== null && (median === null || maximum >= median) && (p90 === null || maximum >= p90) ? maximum : null,
      aggregate_s: seconds(raw.aggregate_s) };
  };
  const total = count(section.budgets?.positions), budget = seconds(section.budgets?.planning_s);
  const comparison = section.comparison || {};
  const labels = { cold_30: 'Fresh worker · 30s', warm_30: 'Reused worker · 30s', warm_early: 'Reused worker · early return' };
  const stageLabels = { menu: 'Proposing shots', neural_order: 'Neural ranking', arm_setup_checks: 'Checking arm poses and paths',
    physics_ranking: 'Predicting ball flight', evidence_publication: 'Recording checked choices', other: 'Other planner work' };
  const methods = Object.entries(labels).map(([id, label]) => {
    const raw = comparison.methods?.[id] || {};
    const values = Object.fromEntries(['attempts', 'releases', 'captures', 'no_candidate', 'deadline_reached',
      'deadline_with_candidate', 'deadline_no_candidate', 'flight_misses', 'robot_contacts', 'early_return'].map(key => [key, count(raw[key])]));
    const rateMatches = (value, numerator) => Number.isFinite(value) && total > 0 && numerator !== null
      && Math.abs(value - numerator / total) < 1e-9;
    const profile = comparison.profile?.[id] || {};
    const stages = Object.entries(stageLabels).map(([key, name]) => {
      const stage = profile.stages?.[key] || {};
      return { id: key, label: name, aggregate_s: seconds(stage.aggregate_s), mean_s: seconds(stage.mean_s),
        fraction: Number.isFinite(stage.fraction) && stage.fraction >= 0 && stage.fraction <= 1 ? stage.fraction : null };
    });
    const workers = Object.fromEntries(['cold_starts', 'reused_requests', 'restarts'].map(key => [key, count(comparison.workers?.[id]?.[key])]));
    // Missing optional profiler measurements remain unknown; they cannot fabricate a faster result.
    const workersValid = Object.values(workers).every(value => value !== null)
      && workers.cold_starts + workers.reused_requests === total && workers.restarts <= workers.cold_starts;
    return { id, label, ...values, decision: stats(comparison.latency?.[id]),
      request: stats(comparison.timing?.[id]?.request), startup: stats(comparison.timing?.[id]?.startup),
      stages, workers: workersValid ? workers : null,
      valid: total > 0 && Object.values(values).every(value => value !== null)
        && values.attempts === total && values.captures <= values.releases && values.releases <= total
        && values.releases + values.no_candidate === total
        && values.deadline_with_candidate + values.deadline_no_candidate === values.deadline_reached
        && values.deadline_with_candidate <= values.releases && values.deadline_no_candidate <= values.no_candidate
        && values.flight_misses <= values.releases - values.captures && values.robot_contacts <= values.releases
        && values.early_return <= values.releases && values.early_return + values.deadline_with_candidate <= values.releases
        && rateMatches(raw.capture_rate, values.captures) && rateMatches(raw.setup_rate, values.releases) };
  });
  const paired = Object.entries({ warm_vs_cold: [0, 1], early_vs_warm: [1, 2], early_vs_cold: [0, 2] }).map(([id, [base, alternative]]) => {
    const raw = comparison.paired?.[id] || {};
    const values = Object.fromEntries(['both', 'gained', 'lost', 'neither'].map(key => [key, count(raw[key])]));
    const valid = total > 0 && Object.values(values).every(value => value !== null)
      && Object.values(values).reduce((sum, value) => sum + value, 0) === total
      && values.both + values.lost === methods[base].captures && values.both + values.gained === methods[alternative].captures;
    return { id, base: methods[base].label, alternative: methods[alternative].label, ...(valid ? values : {}), valid };
  });
  const progress = section.progress || {};
  const rawPlanned = count(progress.planned), rawPrepared = count(progress.prepared);
  const rawReleases = count(progress.completed_releases), rawPlannedReleases = count(progress.planned_releases);
  const maximum = total === null ? null : total * methods.length;
  const planned = rawPlanned !== null && (maximum === null || rawPlanned === maximum) ? rawPlanned : null;
  const prepared = rawPrepared !== null && (maximum === null || rawPrepared <= maximum)
    && (planned === null || rawPrepared <= planned) ? rawPrepared : null;
  const releases = rawReleases !== null && (maximum === null || rawReleases <= maximum) ? rawReleases : null;
  const plannedReleases = rawPlannedReleases !== null && (maximum === null || rawPlannedReleases <= maximum)
    && (releases === null || rawPlannedReleases >= releases) ? rawPlannedReleases : null;
  const status = typeof section.status === 'string' ? section.status : 'unknown';
  const audit = typeof section.audit_status === 'string' ? section.audit_status : null;
  const accountingValid = methods.every(row => row.valid) && prepared === maximum && planned === maximum
    && releases === methods.reduce((sum, row) => sum + row.releases, 0) && plannedReleases === releases;
  return { status, phase: typeof section.phase === 'string' ? section.phase : '', audit, total, budget,
    prepared, planned, releases, planned_releases: plannedReleases, methods, paired, accounting_valid: accountingValid,
    complete: status === 'completed' && audit === 'passed' && budget > 0 && accountingValid,
    next: typeof section.next === 'string' ? section.next : '', error: typeof section.error === 'string' ? section.error : '' };
}
/** Live API acceptance is separate from the earlier offline planning comparison. */
export function interactiveFastAcceptanceSummary(study) {
  const section = study?.interactive_fast_acceptance;
  if (!section || section.version !== 'sircus-interactive-fast-acceptance-v1') return null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const seconds = value => Number.isFinite(value) && value >= 0 ? value : null;
  const methods = Object.entries({ fast: 'Faster planner', classic: 'Original planner' }).map(([id, label]) => {
    const raw = section.comparison?.[id] || {};
    const values = Object.fromEntries(['positions', 'captures', 'releases', 'no_setup', 'failed', 'worker_reused'].map(key => [key, count(raw[key])]));
    return { id, label, ...values, planning_samples: count(raw.planning?.samples),
      planning: Object.fromEntries(['mean_s', 'median_s', 'p90_s', 'max_s'].map(key => [key, seconds(raw.planning?.[key])])),
      backend_request: Object.fromEntries(['mean_s', 'median_s', 'p90_s', 'max_s'].map(key => [key, seconds(raw.backend_request?.[key])])),
      valid: values.positions > 0 && ['captures', 'releases', 'no_setup', 'failed'].every(key => values[key] !== null)
        && values.captures <= values.releases && values.releases + values.no_setup + values.failed === values.positions };
  });
  const paired = Object.fromEntries(['both', 'gained', 'lost', 'neither'].map(key => [key, count(section.paired?.[key])]));
  const total = methods[0].positions;
  const completed = count(section.progress?.completed), planned = count(section.progress?.planned);
  const accountingValid = methods.every(row => row.valid && row.positions === total)
    && planned === total * 2 && completed === planned
    && Object.values(paired).every(value => value !== null)
    && paired.both + paired.gained + paired.lost + paired.neither === total
    && paired.both + paired.gained === methods[0].captures && paired.both + paired.lost === methods[1].captures;
  const complete = section.status === 'completed' && section.audit_status === 'passed' && accountingValid;
  const active = !complete && Array.isArray(section.positions) ? section.positions.find(row =>
    ['plan_intent', 'queued', 'planning', 'ready', 'drop_intent', 'running'].includes(row?.state)
    && methods.some(method => method.id === row.planner)
    && (typeof row.case === 'string' || Number.isInteger(row.case))
    && typeof row.message === 'string' && row.message.trim()) : null;
  const next = active ? `${active.case} · ${methods.find(method => method.id === active.planner).label}: ${active.message.trim()}`
    : typeof section.next === 'string' ? section.next : '';
  return { status: section.status, audit: section.audit_status, methods, paired, total, completed, planned,
    accounting_valid: accountingValid, complete,
    gpu_wait_expired: section.status === 'failed' && typeof section.error === 'string'
      && section.error.includes('4090 remains occupied; saved ready plan can resume without replanning'),
    scope: typeof section.scope === 'string' ? section.scope : '', next,
    error: typeof section.error === 'string' ? section.error : '' };
}
/** Compare equivalent arm checkers; only complete, audited accounting exposes scores. */
export function armCheckSpeedSummary(study) {
  const section = study?.arm_check_speed_study;
  if (section?.version !== 'sircus-arm-check-speed-study-v1') return null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const seconds = value => Number.isFinite(value) && value >= 0 ? value : null;
  const total = count(section.budgets?.positions), budget = seconds(section.budgets?.planning_s);
  const comparison = section.comparison || {}, maximum = total === null ? null : total * 2;
  const methods = Object.entries({ baseline: 'Current arm checks', optimized: 'Faster arm checks' }).map(([id, label]) => {
    const raw = comparison.methods?.[id] || {}, stats = comparison.latency?.[id] || {};
    const values = Object.fromEntries(['positions', 'admitted', 'captures', 'flight_misses', 'no_candidate'].map(key => [key, count(raw[key])]));
    const timing = Object.fromEntries(['mean_s', 'median_s', 'p90_s', 'max_s'].map(key => [key, seconds(stats[key])]));
    const validTiming = Object.values(timing).every(value => value !== null) && timing.mean_s <= timing.max_s
      && timing.median_s <= timing.p90_s && timing.p90_s <= timing.max_s;
    return { id, label, ...values, timing: validTiming ? timing : Object.fromEntries(Object.keys(timing).map(key => [key, null])),
      valid: total > 0 && Object.values(values).every(value => value !== null) && values.positions === total
        && values.admitted + values.no_candidate === total && values.captures <= values.admitted
        && values.flight_misses <= values.admitted - values.captures };
  });
  const paired = Object.fromEntries(['both', 'gained', 'lost', 'neither'].map(key => [key, count(comparison.paired?.[key])]));
  const pairValid = Object.values(paired).every(value => value !== null)
    && paired.both + paired.gained + paired.lost + paired.neither === total
    && paired.both + paired.lost === methods[0].captures && paired.both + paired.gained === methods[1].captures;
  const progress = section.progress || {};
  const bounded = value => { const n = count(value); return n !== null && (maximum === null || n <= maximum) ? n : null; };
  const prepared = bounded(progress.prepared), planned = bounded(progress.planned), releases = bounded(progress.completed_releases), plannedReleases = bounded(progress.planned_releases);
  const positions = Array.isArray(comparison.positions) ? comparison.positions : [];
  const captures = new Set(['direct', 'table', 'unclassified_capture']);
  const knownOutcomes = new Set([...captures, 'setup_rejected', 'flight_miss', 'invalid_physics', 'arm_assisted_capture']);
  const positionRowsValid = positions.length === total && new Set(positions.map(row => row?.id)).size === total
    && new Set(positions.map(row => JSON.stringify(row?.bucket_xy_m))).size === total
    && positions.every(row => typeof row?.id === 'string' && row.id && vector(row.bucket_xy_m, 2)
      && methods.every(method => knownOutcomes.has(row.outcomes?.[method.id])));
  const observedPair = { both: 0, gained: 0, lost: 0, neither: 0 };
  if (positionRowsValid) for (const row of positions) {
    const before = captures.has(row.outcomes.baseline), after = captures.has(row.outcomes.optimized);
    observedPair[before && after ? 'both' : before ? 'lost' : after ? 'gained' : 'neither']++;
  }
  const positionsValid = positionRowsValid && Object.keys(observedPair).every(key => observedPair[key] === paired[key])
    && methods.every(method => positions.filter(row => captures.has(row.outcomes[method.id])).length === method.captures
      && positions.filter(row => row.outcomes[method.id] === 'setup_rejected').length === method.no_candidate
      && positions.filter(row => row.outcomes[method.id] === 'flight_miss').length === method.flight_misses);
  const accountingValid = total > 0 && methods.every(method => method.valid) && pairValid
    && prepared === maximum && planned === maximum && plannedReleases === releases
    && releases === methods.reduce((sum, method) => sum + method.admitted, 0) && positionsValid;
  return { total, budget, methods, paired, prepared, planned, releases, planned_releases: plannedReleases,
    positions: positionsValid ? positions : [], status: section.status, phase: section.phase, audit: section.audit_status,
    accounting_valid: accountingValid, complete: section.status === 'completed' && section.audit_status === 'passed' && budget > 0 && accountingValid,
    next: typeof section.next === 'string' ? section.next : '', error: typeof section.error === 'string' ? section.error : '' };
}
/** Compare direct-path-first planning against the same optimized arm checks; only complete, audited accounting exposes scores. */
export function directPathFirstSummary(study) {
  const section = study?.direct_path_first_study;
  if (section?.version !== 'sircus-direct-path-first-study-v1') return null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const seconds = value => Number.isFinite(value) && value >= 0 ? value : null;
  const total = count(section.budgets?.positions), budget = seconds(section.budgets?.planning_s);
  const comparison = section.comparison || {}, maximum = total === null ? null : total * 2;
  const methods = Object.entries({ baseline: 'Reference path first', direct_first: 'Candidate path first' }).map(([id, label]) => {
    const raw = comparison.methods?.[id] || {}, stats = comparison.latency?.[id] || {};
    const values = Object.fromEntries(['positions', 'admitted', 'captures', 'flight_misses', 'no_candidate'].map(key => [key, count(raw[key])]));
    const timing = Object.fromEntries(['mean_s', 'median_s', 'p90_s', 'max_s'].map(key => [key, seconds(stats[key])]));
    const validTiming = Object.values(timing).every(value => value !== null) && timing.mean_s <= timing.max_s
      && timing.median_s <= timing.p90_s && timing.p90_s <= timing.max_s;
    return { id, label, ...values, timing: validTiming ? timing : Object.fromEntries(Object.keys(timing).map(key => [key, null])),
      valid: total > 0 && Object.values(values).every(value => value !== null) && values.positions === total
        && values.admitted + values.no_candidate === total && values.captures <= values.admitted
        && values.flight_misses <= values.admitted - values.captures };
  });
  const paired = Object.fromEntries(['both', 'gained', 'lost', 'neither'].map(key => [key, count(comparison.paired?.[key])]));
  const pairValid = Object.values(paired).every(value => value !== null)
    && paired.both + paired.gained + paired.lost + paired.neither === total
    && paired.both + paired.lost === methods[0].captures && paired.both + paired.gained === methods[1].captures;
  const progress = section.progress || {};
  const bounded = value => { const n = count(value); return n !== null && (maximum === null || n <= maximum) ? n : null; };
  const prepared = bounded(progress.prepared), planned = bounded(progress.planned), releases = bounded(progress.completed_releases), plannedReleases = bounded(progress.planned_releases);
  const positions = Array.isArray(comparison.positions) ? comparison.positions : [];
  const captures = new Set(['direct', 'table', 'unclassified_capture']);
  const knownOutcomes = new Set([...captures, 'setup_rejected', 'flight_miss', 'invalid_physics', 'arm_assisted_capture']);
  const positionRowsValid = positions.length === total && new Set(positions.map(row => row?.id)).size === total
    && new Set(positions.map(row => JSON.stringify(row?.bucket_xy_m))).size === total
    && positions.every(row => typeof row?.id === 'string' && row.id && vector(row.bucket_xy_m, 2)
      && methods.every(method => knownOutcomes.has(row.outcomes?.[method.id])));
  const observedPair = { both: 0, gained: 0, lost: 0, neither: 0 };
  if (positionRowsValid) for (const row of positions) {
    const before = captures.has(row.outcomes.baseline), after = captures.has(row.outcomes.direct_first);
    observedPair[before && after ? 'both' : before ? 'lost' : after ? 'gained' : 'neither']++;
  }
  const positionsValid = positionRowsValid && Object.keys(observedPair).every(key => observedPair[key] === paired[key])
    && methods.every(method => positions.filter(row => captures.has(row.outcomes[method.id])).length === method.captures
      && positions.filter(row => row.outcomes[method.id] === 'setup_rejected').length === method.no_candidate
      && positions.filter(row => row.outcomes[method.id] === 'flight_miss').length === method.flight_misses);
  const accountingValid = total > 0 && methods.every(method => method.valid) && pairValid
    && prepared === maximum && planned === maximum && plannedReleases === releases
    && releases === methods.reduce((sum, method) => sum + method.admitted, 0) && positionsValid;
  const diagnostic = section.diagnostic;
  const diagnosticMethods = methods.map(method => {
    const row = diagnostic?.methods?.[method.id];
    const outcome = row?.outcome === null || knownOutcomes.has(row?.outcome) ? row.outcome : undefined;
    return { id: method.id, label: method.label, checked_shot: row?.checked_shot,
      planning_s: seconds(row?.planning_s), outcome };
  });
  const diagnosticValid = vector(diagnostic?.bucket_xy_m, 2) && diagnosticMethods.every(row =>
    typeof row.checked_shot === 'boolean' && row.planning_s !== null && row.outcome !== undefined
    && (row.checked_shot ? row.outcome !== 'setup_rejected' : row.outcome === null || row.outcome === 'setup_rejected'));
  return { diagnostic: diagnosticValid ? { bucket_xy_m: diagnostic.bucket_xy_m, methods: diagnosticMethods } : null, total, budget, methods, paired, prepared, planned, releases, planned_releases: plannedReleases,
    positions: positionsValid ? positions : [], status: section.status, phase: section.phase, audit: section.audit_status,
    accounting_valid: accountingValid, complete: section.status === 'completed' && section.audit_status === 'passed' && budget > 0 && accountingValid,
    next: typeof section.next === 'string' ? section.next : '', error: typeof section.error === 'string' ? section.error : '' };
}
export function stalledReferenceSummary(study) {
  const section = study?.stalled_reference_study;
  if (section?.version !== 'sircus-stalled-reference-study-v1') return null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const seconds = value => Number.isFinite(value) && value >= 0 ? value : null;
  const total = count(section.budgets?.positions), budget = seconds(section.budgets?.planning_s);
  const comparison = section.comparison || {}, maximum = total === null ? null : total * 2;
  const methods = Object.entries({ baseline: 'Current arm checks', hybrid: 'Fallback after stalled reference' }).map(([id, label]) => {
    const raw = comparison.methods?.[id] || {}, stats = comparison.latency?.[id] || {};
    const values = Object.fromEntries(['positions', 'admitted', 'captures', 'flight_misses', 'no_candidate'].map(key => [key, count(raw[key])]));
    const timing = Object.fromEntries(['mean_s', 'median_s', 'p90_s', 'max_s'].map(key => [key, seconds(stats[key])]));
    const validTiming = Object.values(timing).every(value => value !== null) && timing.mean_s <= timing.max_s
      && timing.median_s <= timing.p90_s && timing.p90_s <= timing.max_s;
    return { id, label, ...values, timing: validTiming ? timing : Object.fromEntries(Object.keys(timing).map(key => [key, null])),
      valid: total > 0 && Object.values(values).every(value => value !== null) && values.positions === total
        && values.admitted + values.no_candidate === total && values.captures <= values.admitted
        && values.flight_misses <= values.admitted - values.captures };
  });
  const paired = Object.fromEntries(['both', 'gained', 'lost', 'neither'].map(key => [key, count(comparison.paired?.[key])]));
  const pairValid = Object.values(paired).every(value => value !== null)
    && paired.both + paired.gained + paired.lost + paired.neither === total
    && paired.both + paired.lost === methods[0].captures && paired.both + paired.gained === methods[1].captures;
  const progress = section.progress || {};
  const bounded = value => { const n = count(value); return n !== null && (maximum === null || n <= maximum) ? n : null; };
  const prepared = bounded(progress.prepared), planned = bounded(progress.planned), releases = bounded(progress.completed_releases), plannedReleases = bounded(progress.planned_releases);
  const positions = Array.isArray(comparison.positions) ? comparison.positions : [];
  const captures = new Set(['direct', 'table', 'unclassified_capture']);
  const knownOutcomes = new Set([...captures, 'setup_rejected', 'flight_miss', 'invalid_physics', 'arm_assisted_capture']);
  const positionRowsValid = positions.length === total && new Set(positions.map(row => row?.id)).size === total
    && new Set(positions.map(row => JSON.stringify(row?.bucket_xy_m))).size === total
    && positions.every(row => typeof row?.id === 'string' && row.id && vector(row.bucket_xy_m, 2)
      && methods.every(method => knownOutcomes.has(row.outcomes?.[method.id])));
  const observedPair = { both: 0, gained: 0, lost: 0, neither: 0 };
  if (positionRowsValid) for (const row of positions) {
    const before = captures.has(row.outcomes.baseline), after = captures.has(row.outcomes.hybrid);
    observedPair[before && after ? 'both' : before ? 'lost' : after ? 'gained' : 'neither']++;
  }
  const positionsValid = positionRowsValid && Object.keys(observedPair).every(key => observedPair[key] === paired[key])
    && methods.every(method => positions.filter(row => captures.has(row.outcomes[method.id])).length === method.captures
      && positions.filter(row => row.outcomes[method.id] === 'setup_rejected').length === method.no_candidate
      && positions.filter(row => row.outcomes[method.id] === 'flight_miss').length === method.flight_misses);
  const accountingValid = total > 0 && methods.every(method => method.valid) && pairValid
    && prepared === maximum && planned === maximum && plannedReleases === releases
    && releases === methods.reduce((sum, method) => sum + method.admitted, 0) && positionsValid;
  const diagnostic = section.diagnostic;
  const diagnosticMethods = methods.map(method => {
    const row = diagnostic?.methods?.[method.id];
    const outcome = row?.outcome === null || knownOutcomes.has(row?.outcome) ? row.outcome : undefined;
    return { id: method.id, label: method.label, checked_shot: row?.checked_shot,
      planning_s: seconds(row?.planning_s), outcome };
  });
  const diagnosticValid = vector(diagnostic?.bucket_xy_m, 2) && diagnosticMethods.every(row =>
    typeof row.checked_shot === 'boolean' && row.planning_s !== null && row.outcome !== undefined
    && (row.checked_shot ? row.outcome !== 'setup_rejected' : row.outcome === null || row.outcome === 'setup_rejected'));
  const finalEvidence = section.status === 'completed' && section.audit_status === 'passed' && budget > 0 && accountingValid;
  const promotionEligible = finalEvidence && diagnosticValid && captures.has(diagnosticMethods[1].outcome)
    && methods[1].captures >= methods[0].captures && methods[0].timing.mean_s !== null
    && methods[1].timing.mean_s !== null && methods[1].timing.mean_s <= methods[0].timing.mean_s * 1.10;
  return { promotion_eligible: promotionEligible, reference_path_s: seconds(section.budgets?.reference_path_s), diagnostic: diagnosticValid ? { bucket_xy_m: diagnostic.bucket_xy_m, methods: diagnosticMethods } : null, total, budget, methods, paired, prepared, planned, releases, planned_releases: plannedReleases,
    positions: positionsValid ? positions : [], status: section.status, phase: section.phase, audit: section.audit_status,
    accounting_valid: accountingValid, complete: section.status === 'completed' && section.audit_status === 'passed' && budget > 0 && accountingValid,
    next: typeof section.next === 'string' ? section.next : '', error: typeof section.error === 'string' ? section.error : '' };
}
/** Capability-gated choice: older servers keep their exact original request shape. */
export function boardFallbackSummary(study) {
  const raw = study?.board_fallback_study;
  if (raw?.version !== 'sircus-board-fallback-study-v1') return null;
  const c = raw.comparison || {};
  const translated = { ...raw, version: 'sircus-stalled-reference-study-v1', comparison: { ...c,
    methods: { baseline: c.methods?.baseline, hybrid: c.methods?.fallback },
    latency: { baseline: c.latency?.baseline, hybrid: c.latency?.fallback },
    positions: Array.isArray(c.positions) ? c.positions.map(row => ({ ...row,
      outcomes: { baseline: row.outcomes?.baseline, hybrid: row.outcomes?.fallback } })) : [],
  } };
  const view = stalledReferenceSummary({ stalled_reference_study: translated });
  view.methods[0].label = 'Current planner'; view.methods[1].label = 'Board-pose fallback';
  view.complete = view.complete && raw.physics_substeps === 64 && view.total === 50
    && ['controls_pre', 'controls_post'].every(key => raw.controls?.[key]?.status === 'passed');
  view.complete = Boolean(view.complete);
  view.promotion_eligible = false;
  view.controls_passed = ['controls_pre', 'controls_post'].every(key => raw.controls?.[key]?.status === 'passed');
  const n = value => Number.isInteger(value) && value >= 0 ? value : null;
  view.fallback = Object.fromEntries(['activated', 'changed_choice'].map(key => [key,
    n(raw.fallback?.[key]) !== null && raw.fallback[key] <= view.total ? raw.fallback[key] : null]));
  const d = raw.heading_diagnostic;
  const result = value => value && ['released', 'captures', 'arm_assisted'].every(key => n(value[key]) !== null)
    && value.captures + value.arm_assisted <= value.released;
  view.diagnostic = d?.status === 'completed' && d.audit_status === 'passed' && d.physics_substeps === 64
    && vector(d.bucket_xy_m, 2) && ['original', 'search', 'repeat'].every(key => result(d[key]))
    && n(d.confirmed_settings) !== null && d.confirmed_settings <= d.search.captures
    && d.confirmed_settings * 3 <= d.repeat.captures
    && d.search.captures * 3 === d.repeat.released ? d : null;
  return view;
}

/** Separate guarded experiment; historical fallback evidence and live choices stay unchanged. */
export function guardedBoardFallbackSummary(study) {
  const raw = study?.guarded_board_fallback_study;
  if (raw?.version !== 'sircus-guarded-board-fallback-study-v1') return null;
  const comparison = raw.comparison || {};
  const translated = { ...raw, version: 'sircus-stalled-reference-study-v1', diagnostic: undefined,
    comparison: { ...comparison,
      methods: { baseline: comparison.methods?.baseline, hybrid: comparison.methods?.guarded },
      latency: { baseline: comparison.latency?.baseline, hybrid: comparison.latency?.guarded },
      positions: Array.isArray(comparison.positions) ? comparison.positions.map(row => ({ ...row,
        outcomes: { baseline: row?.outcomes?.baseline, hybrid: row?.outcomes?.guarded } })) : [],
    } };
  const view = stalledReferenceSummary({ stalled_reference_study: translated });
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const methods = [{ id: 'baseline', label: 'Current planner' }, { id: 'guarded', label: 'Guarded board fallback' }];
  view.methods = view.methods.map((method, index) => ({ ...method, ...methods[index] }));
  view.controls_passed = ['controls_pre', 'controls_post'].every(key => {
    const gate = raw.controls?.[key];
    return gate?.status === 'passed' && gate.direct_captures === 3
      && gate.table_assisted_captures === 3 && gate.negative_captures === 0;
  });
  view.fallback = Object.fromEntries(['activated', 'changed_choice'].map(key => [key, count(raw.fallback?.[key])]));
  const fallbackValid = view.fallback.activated !== null && view.fallback.changed_choice !== null
    && view.fallback.changed_choice <= view.fallback.activated && view.fallback.activated <= 20;
  const captures = new Set(['direct', 'table', 'unclassified_capture']);
  const outcomes = new Set([...captures, 'flight_miss', 'invalid_physics', 'arm_assisted_capture']);
  const diagnostic = raw.diagnostic;
  const diagnosticMethods = methods.map(method => {
    const row = diagnostic?.methods?.[method.id] || {};
    const labels = Array.isArray(row.outcomes) ? row.outcomes : [];
    const requested = count(row.requested), released = count(row.released), captured = count(row.captures);
    return { ...method, requested, released, captures: captured,
      direct: labels.filter(label => label === 'direct').length,
      table: labels.filter(label => label === 'table').length,
      arm_assisted: labels.filter(label => label === 'arm_assisted_capture').length,
      valid: requested === 3 && [0, 3].includes(released) && captured !== null && captured <= released
        && Array.isArray(row.outcomes) && labels.length === released && labels.every(label => outcomes.has(label))
        && labels.filter(label => captures.has(label)).length === captured
        && (row.checked_shot === undefined || row.checked_shot === (released === 3)) };
  });
  const diagnosticValid = vector(diagnostic?.bucket_xy_m, 2) && diagnosticMethods.every(method => method.valid)
    && !view.positions.some(row => row.bucket_xy_m.every((value, index) => value === diagnostic.bucket_xy_m[index]));
  const timingValid = view.methods.every(method => Object.values(method.timing).every(value => value !== null));
  view.complete = Boolean(view.complete && raw.phase === 'completed' && raw.physics_substeps === 64
    && view.total === 20 && view.budget === 30 && view.controls_passed && fallbackValid && diagnosticValid && timingValid);
  view.promotion_eligible = false;
  view.positions = view.complete ? comparison.positions : [];
  view.diagnostic = view.complete ? { bucket_xy_m: diagnostic.bucket_xy_m, methods: diagnosticMethods } : null;
  return view;
}

/** Selected development targets and repeated frozen commands, never a fresh-position policy score. */
export function clearShotRangeSummary(study) {
  const raw=study?.clear_shot_range;
  if(raw?.version!=='sircus-clear-shot-range-v1')return null;
  const count=value=>Number.isInteger(value)&&value>=0?value:null;
  const text=value=>typeof value==='string'?value:'';
  const hash=value=>typeof value==='string'&&/^[a-f0-9]{64}$/.test(value);
  const same=(a,b)=>Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<1e-8;
  const source=raw.source_summary||{},case_=raw.cases?.[0]||{};
  const sourceValid=source.id==='parallel-board-miss-09-clearance-0016-b0'&&vector(source.values,5)
    &&vector(source.bucket_xy_m,2)&&sameXY(source.bucket_xy_m,case_.bucket_xy_m)
    &&Number.isFinite(source.board_heading_offset_deg)&&same(source.board_twist_deg,135)
    &&vector(source.selected_q10,6)&&vector(source.selected_q14,6)&&source.prior_no_robot_contact===true;
  const allowed=new Set(['direct','table','flight_miss','invalid_physics','arm_assisted_capture']);
  const result=group=>{
    const row=Object.fromEntries(['requested','completed','released','captures','direct','table','robot_contacts'].map(key=>[key,count(group?.[key])]));
    const outcomes=Array.isArray(group?.outcomes)?group.outcomes:[];
    row.arm_assisted=outcomes.filter(value=>value==='arm_assisted_capture').length;
    row.valid=Object.values(row).every(value=>value!==null)&&row.requested===row.completed&&row.released===row.completed
      &&row.captures===row.direct+row.table&&row.captures<=row.released&&row.robot_contacts<=row.released&&row.arm_assisted<=row.robot_contacts
      &&outcomes.length===row.completed&&outcomes.every(value=>allowed.has(value))
      &&row.direct===outcomes.filter(value=>value==='direct').length&&row.table===outcomes.filter(value=>value==='table').length;
    return row;
  };
  const results=Object.fromEntries(['original','search','repeat'].map(key=>[key,result(case_.results?.[key])]));
  const grid=Array.isArray(case_.grid)?case_.grid:[];
  const gaps=[0,.02,.04,.06,.08,.10,.13,.16,.20,.24],tilts=[0,-3,3,-6,6];
  const coordinateKeys=new Set();
  const gridValid=grid.length===49&&grid.every(row=>{
    const key=JSON.stringify([row.gap_delta_m,row.tilt_delta_deg]);
    const unique=!coordinateKeys.has(key);coordinateKeys.add(key);
    const admitted=row.setup_status==='admitted',unreleased=['rejected','not_checked'].includes(row.setup_status);
    return unique&&Boolean(text(row.proposal_id))&&gaps.some(value=>same(value,row.gap_delta_m))&&tilts.includes(row.tilt_delta_deg)
      &&!(same(row.gap_delta_m,0)&&row.tilt_delta_deg===0)&&same(row.tilt_deg,source.values?.[3]+row.tilt_delta_deg)
      &&same(row.drop_gap_m,source.values?.[4]+row.gap_delta_m)
      &&(admitted ? Boolean(text(row.candidate_id))&&allowed.has(row.initial_outcome)&&typeof row.robot_contact==='boolean'
        &&row.initial_capture===['direct','table'].includes(row.initial_outcome)
        &&count(row.repeat_completed)!==null&&count(row.repeat_captures)!==null&&row.repeat_captures<=row.repeat_completed
        &&row.repeat_completed===(row.initial_capture?3:0)&&row.confirmed===(row.repeat_completed===3&&row.repeat_captures===3)
        :unreleased&&row.candidate_id===null&&row.initial_outcome===null&&row.initial_capture===null&&row.robot_contact===null
          &&row.repeat_completed===0&&row.repeat_captures===0&&row.confirmed===false);
  });
  const repeated=Array.isArray(case_.repeated_settings)?case_.repeated_settings:[];
  const confirmed=repeated.filter(row=>row.repeat_completed===3&&row.repeat_captures===3);
  const repeatValid=repeated.length===results.search.captures&&repeated.every(row=>{
    const request=row.request||{},match=grid.find(item=>item.candidate_id===row.candidate_id);
    return Boolean(match?.initial_capture)&&request.id===row.candidate_id&&request.context_id===case_.id
      &&sameXY(request.bucket_xy_m,case_.bucket_xy_m)&&vector(request.values,5)
      &&same(request.values[0],source.values?.[0])&&same(request.values[1],source.values?.[1])&&same(request.values[2],source.values?.[2])
      &&same(request.values[3],match.tilt_deg)&&same(request.values[4],match.drop_gap_m)
      &&same(request.board_heading_offset_deg,source.board_heading_offset_deg)&&same(request.board_twist_deg,source.board_twist_deg)
      &&vector(request.selected_q10,6)&&vector(request.selected_q14,6)&&row.repeat_completed===match.repeat_completed&&row.repeat_captures===match.repeat_captures;
  })&&new Set(repeated.map(row=>row.candidate_id)).size===repeated.length
    &&JSON.stringify(case_.confirmed_settings)===JSON.stringify(confirmed);
  const admitted=grid.filter(row=>row.setup_status==='admitted');
  const accounting=Array.isArray(raw.cases)&&raw.cases.length===1&&case_.id==='parallel-board-miss-09'&&sourceValid&&gridValid&&repeatValid
    &&Object.values(results).every(row=>row.valid)&&results.original.requested===3&&results.search.requested===admitted.length
    &&case_.selected===admitted.length&&case_.proposed===49&&new Set(admitted.map(row=>row.candidate_id)).size===admitted.length
    &&results.search.captures===admitted.filter(row=>row.initial_capture).length
    &&results.search.robot_contacts===admitted.filter(row=>row.robot_contact).length
    &&results.search.direct===admitted.filter(row=>row.initial_outcome==='direct').length&&results.search.table===admitted.filter(row=>row.initial_outcome==='table').length
    &&results.repeat.released===3*results.search.captures&&results.repeat.captures===grid.reduce((sum,row)=>sum+row.repeat_captures,0)
    &&raw.initial_requests===3+admitted.length&&raw.confirmation_requests===results.repeat.released
    &&raw.progress?.completed===raw.progress?.planned&&raw.progress.completed===raw.initial_requests+raw.confirmation_requests
    &&raw.native_releases===raw.progress.completed+27&&raw.native_releases<=226;
  const controls=['controls_pre','controls_post'].every(key=>raw.controls?.[key]?.status==='passed'&&raw.controls[key].direct_captures===3
    &&raw.controls[key].table_assisted_captures===3&&raw.controls[key].negative_captures===0);
  const preserved=raw.preserved_shots||{},provenance=raw.published_provenance||{};
  const proof=['report_sha256','audit_sha256','evidence_manifest_sha256','plan_sha256','contract_sha256','source_bank_sha256'].every(key=>hash(provenance[key]))
    &&provenance.evidence_manifest_sha256===raw.evidence_manifest_sha256;
  const complete=Boolean(raw.status==='completed'&&raw.phase==='completed'&&raw.audit_status==='passed'&&raw.scope==='development'
    &&raw.physics_substeps===64&&controls&&preserved.requested===9&&preserved.completed===9&&preserved.captures===9&&preserved.passed===true&&proof&&accounting);
  return {complete,accounting_valid:accounting,promotion_eligible:false,status:raw.status,phase:raw.phase,audit:raw.audit_status,
    completed:count(raw.progress?.completed),planned:count(raw.progress?.planned),source:complete?source:null,results:complete?results:null,
    grid:complete?grid:[],confirmed:complete?confirmed:[],native_releases:complete?raw.native_releases:null,next:text(raw.next),error:text(raw.error)};
}

export function remainingLinkClearanceSummary(study) {
  const raw = study?.remaining_link_clearance;
  if (raw?.version !== 'sircus-link-clearance-study-v1') return null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const text = value => typeof value === 'string' ? value : '';
  const hash = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
  const expected = ['parallel-board-miss-09', 'parallel-board-miss-19'];
  const allowed = new Set(['direct', 'table', 'flight_miss', 'invalid_physics', 'arm_assisted_capture']);
  const result = source => {
    const row = Object.fromEntries(['requested', 'completed', 'released', 'captures', 'direct', 'table', 'robot_contacts'].map(key => [key, count(source?.[key])]));
    const outcomes = Array.isArray(source?.outcomes) ? source.outcomes : [];
    row.arm_assisted = outcomes.filter(value => value === 'arm_assisted_capture').length;
    row.valid = Object.values(row).every(value => value !== null) && row.completed === row.requested
      && row.released === row.completed && row.robot_contacts <= row.released && row.arm_assisted <= row.robot_contacts
      && row.captures === row.direct + row.table && row.captures <= row.released
      && Array.isArray(source?.outcomes) && outcomes.length === row.completed && outcomes.every(value => allowed.has(value))
      && row.direct === outcomes.filter(value => value === 'direct').length && row.table === outcomes.filter(value => value === 'table').length;
    return row;
  };
  const cases = (Array.isArray(raw.cases) ? raw.cases : []).map(source => {
    const preparation = Object.fromEntries(['proposed', 'checked', 'admitted', 'selected'].map(key => [key, count(source?.[key])]));
    const results = Object.fromEntries(['original', 'search', 'repeat'].map(key => [key, result(source?.results?.[key])]));
    const supplied = Array.isArray(source?.repeated_settings) ? source.repeated_settings : [];
    const repeated = supplied.map(row => {
      const request = row?.request || {}, captures = count(row?.repeat_captures), completed = count(row?.repeat_completed);
      return {candidate_id:text(row?.candidate_id), values:request.values, heading:request.board_heading_offset_deg,
        twist:request.board_twist_deg, q10:request.selected_q10, q14:request.selected_q14, captures, completed,
        valid:Boolean(text(row?.candidate_id)) && row.candidate_id === request.id && request.context_id === source.id
          && captures !== null && captures <= 3 && completed === 3 && vector(request.values, 5) && request.values[4] > 0
          && sameXY(request.bucket_xy_m, source.bucket_xy_m) && vector(request.selected_q10, 6) && vector(request.selected_q14, 6)
          && Number.isFinite(request.board_heading_offset_deg) && Number.isFinite(request.board_twist_deg)};
    });
    const confirmed = repeated.filter(row => row.captures === 3);
    const confirmationsValid = Array.isArray(source?.repeated_settings) && repeated.length === results.search.captures
      && repeated.every(row => row.valid) && new Set(repeated.map(row => row.candidate_id)).size === repeated.length
      && results.repeat.requested === 3 * repeated.length && results.repeat.captures === repeated.reduce((sum,row) => sum + row.captures, 0)
      && Array.isArray(source?.confirmed_settings) && JSON.stringify(source.confirmed_settings) === JSON.stringify(supplied.filter(row => row.repeat_captures === 3 && row.repeat_completed === 3));
    return {id:source?.id,bucket_xy_m:source?.bucket_xy_m,preparation,results,confirmed,
      valid:expected.includes(source?.id) && vector(source.bucket_xy_m,2) && Object.values(preparation).every(value => value !== null)
        && preparation.selected <= preparation.admitted && preparation.selected <= preparation.proposed && preparation.selected <= 32
        && Object.values(results).every(row => row.valid) && results.original.requested === 3
        && results.search.requested === preparation.selected && confirmationsValid};
  });
  const diagnosis = (Array.isArray(raw.diagnosis_rows) ? raw.diagnosis_rows : []).map(row => {
    const counts = row?.first_contact_link_counts || {}, times = row?.first_contact_time_s || {};
    return {id:row?.id,bucket_xy_m:row?.bucket_xy_m,trials:count(row?.trials),robot_contacts:count(row?.robot_contacts),
      links:Object.entries(counts).map(([name,total]) => ({name,total})),time_min:times.min,time_max:times.max,
      valid:expected.includes(row?.id) && vector(row?.bucket_xy_m,2) && row.trials === 20 && row.robot_contacts === 20
        && row.method === 'native_force_cpu_reconstruction' && typeof counts === 'object' && !Array.isArray(counts)
        && Object.entries(counts).every(([name,total]) => Boolean(text(name)) && count(total) !== null)
        && Object.values(counts).reduce((sum,total) => sum + total,0) === row.robot_contacts
        && Number.isFinite(times.min) && times.min >= 0 && Number.isFinite(times.max) && times.max >= times.min};
  });
  const progress = raw.progress || {}, completed=count(progress.completed), planned=count(progress.planned);
  const initial=count(raw.initial_requests), confirmations=count(raw.confirmation_requests), releases=count(raw.native_releases);
  const preserved=raw.preserved_shots || {};
  const preservationValid=preserved.requested === 9 && preserved.completed === 9 && preserved.captures === 9 && preserved.passed === true;
  const controlsPassed=['controls_pre','controls_post'].every(key => raw.controls?.[key]?.status === 'passed'
    && raw.controls[key].direct_captures === 3 && raw.controls[key].table_assisted_captures === 3 && raw.controls[key].negative_captures === 0);
  const provenance=raw.published_provenance || {};
  const provenanceValid=['report_sha256','audit_sha256','evidence_manifest_sha256','plan_sha256','source_bank_sha256','contract_sha256','diagnosis_sha256'].every(key => hash(provenance[key]))
    && provenance.evidence_manifest_sha256 === raw.evidence_manifest_sha256;
  const accounting=cases.length === 2 && cases.every(row => row.valid) && expected.every((id,i) => cases[i].id === id)
    && new Set(cases.map(row => JSON.stringify(row.bucket_xy_m))).size === 2
    && initial === cases.reduce((sum,row) => sum + row.results.original.released + row.results.search.released,0)
    && confirmations === cases.reduce((sum,row) => sum + row.results.repeat.released,0)
    && completed === planned && completed === initial + confirmations && releases === completed + 27 && releases <= 289
    && diagnosis.length === 2 && diagnosis.every((row,i) => row.valid && row.id === cases[i].id && sameXY(row.bucket_xy_m,cases[i].bucket_xy_m));
  const complete=Boolean(raw.status === 'completed' && raw.phase === 'completed' && raw.audit_status === 'passed'
    && raw.scope === 'development' && raw.physics_substeps === 64 && controlsPassed && preservationValid && provenanceValid && accounting);
  return {complete,accounting_valid:accounting,promotion_eligible:false,status:raw.status,phase:raw.phase,audit:raw.audit_status,
    completed,planned,native_releases:complete?releases:null,cases:complete?cases:[],diagnosis:complete?diagnosis:[],
    next:text(raw.next),error:text(raw.error)};
}

export function nearbyShotTransferSummary(study) {
  const raw = study?.nearby_shot_transfer;
  if (raw?.version !== 'sircus-nearby-transfer-study-v1') return null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const number = value => Number.isFinite(value) && value >= 0 ? value : null;
  const text = value => typeof value === 'string' ? value : '';
  const hash = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
  const same = (a, b) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= 1e-8 * Math.max(1, Math.abs(a), Math.abs(b));
  const expected = ['03', '09', '13', '15', '19'].map(id => `parallel-board-miss-${id}`);
  const allowed = new Set(['direct', 'table', 'flight_miss', 'invalid_physics', 'arm_assisted_capture']);
  const result = source => {
    const row = Object.fromEntries(['requested', 'completed', 'released', 'captures', 'direct', 'table', 'robot_contacts'].map(key => [key, count(source?.[key])]));
    const outcomes = Array.isArray(source?.outcomes) ? source.outcomes : [];
    row.arm_assisted = outcomes.filter(value => value === 'arm_assisted_capture').length;
    row.valid = Object.values(row).every(value => value !== null) && row.completed === row.requested
      && row.released === row.completed && row.robot_contacts <= row.released
      && row.captures === row.direct + row.table && row.captures <= row.released
      && Array.isArray(source?.outcomes) && outcomes.length === row.completed && outcomes.every(value => allowed.has(value))
      && row.direct === outcomes.filter(value => value === 'direct').length && row.table === outcomes.filter(value => value === 'table').length;
    return row;
  };
  const bank = raw.source_bank_summary || {};
  const studyNames = { recovery: 'Board-position recovery', parallel: 'Parallel-search control', guarded: 'Guarded-search comparison' };
  const sources = (Array.isArray(bank.sources) ? bank.sources : []).map((source, index) => ({
    id: text(source?.id), label: `S${String(index + 1).padStart(2, '0')}`, bucket_xy_m: source?.bucket_xy_m,
    study: studyNames[source?.study_key] || '', study_key: source?.study_key,
    strength: source?.strength === 'confirmed_3_of_3' ? '3 / 3 prior repeats' : 'One prior capture · not repeated',
    report_sha256: source?.report_sha256, audit_sha256: source?.audit_sha256,
    valid: Boolean(text(source?.id)) && vector(source?.bucket_xy_m, 2) && Object.hasOwn(studyNames, source?.study_key)
      && hash(source?.report_sha256) && hash(source?.audit_sha256) && vector(source?.values, 5)
      && Number.isFinite(source?.board_heading_offset_deg) && Number.isFinite(source?.board_twist_deg)
      && (source?.strength === 'confirmed_3_of_3' ? source.repeat_captures === 3 && source.repeat_completed === 3
        : source?.strength === 'single_capture' && source.repeat_captures === 1 && source.repeat_completed === 1),
  }));
  const bankValid = bank.settings === sources.length && bank.confirmed_settings === 8 && bank.single_capture_settings === 15
    && sources.length === 23 && sources.filter(row => row.study_key === 'recovery').length === 7
    && sources.filter(row => row.study_key === 'parallel').length === 1 && sources.filter(row => row.study_key === 'guarded').length === 15
    && bank.sources.filter(row => row.strength === 'confirmed_3_of_3').length === bank.confirmed_settings
    && bank.sources.filter(row => row.strength === 'single_capture').length === bank.single_capture_settings;
  const bySource = new Map(sources.map(row => [row.id, row]));
  const cases = (Array.isArray(raw.cases) ? raw.cases : []).map(source => {
    const preparation = Object.fromEntries(['proposed', 'checked', 'admitted', 'selected'].map(key => [key, count(source?.[key])]));
    const results = Object.fromEntries(['original', 'search', 'repeat'].map(key => [key, result(source?.results?.[key])]));
    const repeatRows = Array.isArray(source?.repeated_settings) ? source.repeated_settings : [];
    const repeated = repeatRows.map(row => {
      const request = row?.request || {}, seed = bySource.get(request.source_bank_id);
      const distance = vector(source?.bucket_xy_m, 2) && seed ? Math.hypot(...source.bucket_xy_m.map((value, i) => value - seed.bucket_xy_m[i])) : null;
      const captures = count(row?.repeat_captures), completed = count(row?.repeat_completed);
      return { candidate_id: text(row?.candidate_id), source_id: text(request.source_bank_id), source_label: seed?.label || '', captures, completed,
        values: request.values, heading: request.board_heading_offset_deg, twist: request.board_twist_deg,
        valid: Boolean(text(row?.candidate_id)) && row.candidate_id === request.id && request.context_id === source.id && Boolean(seed?.valid)
          && same(request.source_distance_m, distance) && captures !== null && captures <= 3 && completed === 3
          && vector(request.values, 5) && request.values[4] > 0 && sameXY(request.bucket_xy_m, source.bucket_xy_m)
          && vector(request.selected_q10, 6) && vector(request.selected_q14, 6)
          && Number.isFinite(request.board_heading_offset_deg) && Number.isFinite(request.board_twist_deg) };
    });
    const confirmed = repeated.filter(row => row.captures === 3);
    const suppliedConfirmed = Array.isArray(source?.confirmed_settings) ? source.confirmed_settings : [];
    const expectedConfirmed = repeatRows.filter(row => row?.repeat_captures === 3 && row?.repeat_completed === 3);
    const confirmationsValid = Array.isArray(source?.repeated_settings) && repeated.length === results.search.captures
      && repeated.every(row => row.valid) && new Set(repeated.map(row => row.candidate_id)).size === repeated.length
      && results.repeat.requested === 3 * repeated.length && results.repeat.captures === repeated.reduce((sum, row) => sum + row.captures, 0)
      && Array.isArray(source?.confirmed_settings) && JSON.stringify(suppliedConfirmed) === JSON.stringify(expectedConfirmed);
    const distances = vector(source?.bucket_xy_m, 2) ? sources.map(seed => ({ seed, distance: Math.hypot(...source.bucket_xy_m.map((value, i) => value - seed.bucket_xy_m[i])) })) : [];
    distances.sort((a, b) => a.distance - b.distance || a.seed.id.localeCompare(b.seed.id));
    const nearest = distances[0];
    const sourceCounts = source?.source_counts || {};
    const selectedSources = Object.keys(sourceCounts).filter(key => count(sourceCounts[key]) > 0);
    const sourceCountsValid = typeof sourceCounts === 'object' && !Array.isArray(sourceCounts)
      && Object.entries(sourceCounts).every(([id, value]) => bySource.has(id) && count(value) !== null)
      && Object.values(sourceCounts).reduce((sum, value) => sum + value, 0) === preparation.selected
      && repeated.every(row => sourceCounts[row.source_id] > 0);
    return { id: source?.id, bucket_xy_m: source?.bucket_xy_m, preparation, results, confirmed,
      nearest_source_id: nearest?.seed.id || '', nearest_source_label: nearest?.seed.label || '', nearest_seed_distance_m: number(source?.nearest_seed_distance_m),
      selected_sources: selectedSources, selected_source_labels: selectedSources.map(id => bySource.get(id)?.label || id),
      valid: expected.includes(source?.id) && vector(source.bucket_xy_m, 2)
        && Object.values(preparation).every(value => value !== null)
        && preparation.selected <= preparation.admitted && preparation.selected <= preparation.proposed && preparation.selected <= 20
        && Object.values(results).every(row => row.valid) && results.original.requested === 3 && results.search.requested === preparation.selected
        && confirmationsValid && sourceCountsValid && Boolean(nearest) && same(source.nearest_seed_distance_m, nearest.distance) };
  });
  const progress = raw.progress || {}, completed = count(progress.completed), planned = count(progress.planned);
  const nativeReleases = count(raw.native_releases), initial = count(raw.initial_requests), confirmations = count(raw.confirmation_requests);
  const controlsPassed = ['controls_pre', 'controls_post'].every(key => raw.controls?.[key]?.status === 'passed'
    && raw.controls[key].direct_captures === 3 && raw.controls[key].table_assisted_captures === 3 && raw.controls[key].negative_captures === 0);
  const provenance = raw.published_provenance || {};
  const provenanceValid = ['report_sha256', 'audit_sha256', 'evidence_manifest_sha256', 'plan_sha256', 'source_bank_sha256', 'contract_sha256'].every(key => hash(provenance[key]))
    && provenance.evidence_manifest_sha256 === raw.evidence_manifest_sha256;
  const accounting = cases.length === 5 && cases.every(row => row.valid) && expected.every((id, index) => cases[index].id === id)
    && new Set(cases.map(row => JSON.stringify(row.bucket_xy_m))).size === 5 && bankValid && sources.every(row => row.valid)
    && new Set(sources.map(row => row.id)).size === sources.length
    && initial === cases.reduce((sum, row) => sum + row.results.original.released + row.results.search.released, 0)
    && confirmations === cases.reduce((sum, row) => sum + row.results.repeat.released, 0)
    && completed === planned && completed === initial + confirmations && nativeReleases === completed + 18 && nativeReleases <= 433;
  const complete = Boolean(raw.status === 'completed' && raw.phase === 'completed' && raw.audit_status === 'passed'
    && raw.scope === 'development' && raw.physics_substeps === 64 && controlsPassed && provenanceValid && accounting);
  return { complete, accounting_valid: accounting, promotion_eligible: false, status: raw.status, phase: raw.phase, audit: raw.audit_status,
    completed, planned, native_releases: complete ? nativeReleases : null, cases: complete ? cases : [], sources: complete ? sources : [],
    next: text(raw.next), error: text(raw.error) };
}

export function parallelBoardSummary(study) {
  const raw = study?.parallel_board_study;
  if (raw?.version !== 'sircus-parallel-board-study-v1') return null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const seconds = value => Number.isFinite(value) && value >= 0 ? value : null;
  const near = (a, b) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= 1e-7 * Math.max(1, Math.abs(a), Math.abs(b));
  const methodNames = { baseline: 'Current planner', parallel: 'Parallel board search' };
  const captures = new Set(['direct', 'table', 'unclassified_capture']);
  const outcomes = new Set([...captures, 'flight_miss', 'invalid_physics', 'arm_assisted_capture']);
  const source = raw.comparison || {}, positions = Array.isArray(source.positions) ? source.positions : [];
  const rows = positions.map(row => {
    const methods = Object.entries(methodNames).map(([id, label]) => {
      const value = row?.methods?.[id] || {}, labels = Array.isArray(value.outcomes) ? value.outcomes : [];
      const requested = count(value.requested), released = count(value.released), captured = count(value.captures);
      const wall = seconds(value.request_wall_s), decision = seconds(value.decision_latency_s);
      return { id, label, requested, released, captures: captured, checked_shot: value.checked_shot,
        outcomes: labels, request_wall_s: wall, decision_latency_s: decision,
        direct: labels.filter(v => v === 'direct').length, table: labels.filter(v => v === 'table').length,
        arm_assisted: labels.filter(v => v === 'arm_assisted_capture').length,
        valid: requested === 3 && typeof value.checked_shot === 'boolean'
          && released === (value.checked_shot ? 3 : 0) && Array.isArray(value.outcomes)
          && labels.length === released && labels.every(v => outcomes.has(v))
          && captured !== null && captured === labels.filter(v => captures.has(v)).length
          && wall !== null && decision !== null && decision <= 30 && decision <= wall + 1e-7 };
    });
    const lane = row?.parallel_lane || {};
    const checked = count(lane.checked_candidates), admitted = count(lane.admitted_candidates);
    const laneValid = typeof lane.triggered === 'boolean' && typeof lane.changed_choice === 'boolean'
      && checked !== null && admitted !== null && admitted <= checked
      && (!lane.changed_choice || (lane.triggered && admitted > 0 && methods[1].checked_shot))
      && (lane.triggered || (checked === 0 && admitted === 0 && !lane.changed_choice));
    return { id: row?.id, source_id: row?.source_id, bucket_xy_m: row?.bucket_xy_m, role: row?.role, methods,
      lane: { triggered: lane.triggered, changed_choice: lane.changed_choice, checked_candidates: checked, admitted_candidates: admitted },
      valid: typeof row?.id === 'string' && Boolean(row.id) && typeof row?.source_id === 'string' && Boolean(row.source_id)
        && vector(row.bucket_xy_m, 2) && ['previous_miss', 'known_regression'].includes(row.role)
        && methods.every(method => method.valid) && laneValid };
  });
  const positionsValid = rows.length === 6 && rows.every(row => row.valid)
    && new Set(rows.map(row => row.id)).size === 6 && new Set(rows.map(row => row.source_id)).size === 6
    && new Set(rows.map(row => JSON.stringify(row.bucket_xy_m))).size === 6
    && rows.filter(row => row.role === 'previous_miss').length === 5
    && rows.filter(row => row.role === 'known_regression').length === 1;
  const methods = Object.entries(methodNames).map(([id, label], index) => {
    const value = source.methods?.[id] || {};
    const totals = Object.fromEntries(['positions', 'requested', 'checked_positions', 'releases', 'captures', 'reliable_positions']
      .map(key => [key, count(value[key])]));
    const observed = rows.map(row => row.methods[index]);
    const timing = Object.fromEntries(['mean_s', 'median_s', 'p90_s', 'max_s', 'aggregate_s'].map(key => [key, seconds(source.latency?.[id]?.[key])]));
    const times = observed.map(row => row.request_wall_s).sort((a, b) => a - b);
    const aggregate = times.reduce((a, b) => a + b, 0);
    const timingValid = observed.length === 6 && observed.every(row => row.request_wall_s !== null)
      && source.latency?.[id]?.positions === 6 && Object.values(timing).every(value => value !== null)
      && near(timing.aggregate_s, aggregate) && near(timing.mean_s, aggregate / 6)
      && near(timing.median_s, (times[2] + times[3]) / 2) && near(timing.p90_s, times[5]) && near(timing.max_s, times[5]);
    return { id, label, ...totals, timing, direct: observed.reduce((n, row) => n + row.direct, 0),
      table: observed.reduce((n, row) => n + row.table, 0), arm_assisted: observed.reduce((n, row) => n + row.arm_assisted, 0),
      valid: totals.positions === 6 && totals.requested === 18 && Object.values(totals).every(n => n !== null)
        && totals.checked_positions === observed.filter(row => row.checked_shot).length
        && totals.releases === observed.reduce((n, row) => n + row.released, 0)
        && totals.captures === observed.reduce((n, row) => n + row.captures, 0)
        && totals.reliable_positions === observed.filter(row => row.captures === 3).length && timingValid };
  });
  const progress = raw.progress || {};
  const bounded = (value, limit) => { const n = count(value); return n !== null && n <= limit ? n : null; };
  const prepared = bounded(progress.prepared, 12), planned = bounded(progress.planned, 12);
  const released = bounded(progress.completed_releases, 36), plannedReleases = bounded(progress.planned_releases, 36);
  const lane = { activated: count(raw.parallel?.activated), changed_choice: count(raw.parallel?.changed_choice) };
  const laneValid = lane.activated !== null && lane.changed_choice !== null
    && lane.activated === rows.filter(row => row.lane.triggered).length
    && lane.changed_choice === rows.filter(row => row.lane.changed_choice).length;
  const controlsPassed = ['controls_pre', 'controls_post'].every(key => raw.controls?.[key]?.status === 'passed'
    && raw.controls[key].direct_captures === 3 && raw.controls[key].table_assisted_captures === 3 && raw.controls[key].negative_captures === 0);
  const provenance = raw.published_provenance || {};
  const hashesValid = ['report_sha256', 'audit_sha256', 'evidence_manifest_sha256']
    .every(key => /^[a-f0-9]{64}$/.test(provenance[key] || ''))
    && provenance.evidence_manifest_sha256 === raw.evidence_manifest_sha256;
  const accountingValid = positionsValid && methods.every(method => method.valid) && laneValid
    && prepared === 12 && planned === 12 && released === plannedReleases
    && released === methods.reduce((sum, method) => sum + method.releases, 0);
  const complete = Boolean(raw.status === 'completed' && raw.phase === 'completed' && raw.audit_status === 'passed'
    && raw.scope === 'development' && raw.physics_substeps === 64 && raw.budgets?.positions === 6
    && raw.budgets?.repeats === 3 && raw.budgets?.planning_s === 30 && controlsPassed && hashesValid && accountingValid);
  return { complete, promotion_eligible: false, accounting_valid: accountingValid, status: raw.status, phase: raw.phase,
    prepared, planned, released, planned_releases: plannedReleases, methods: complete ? methods : [],
    positions: complete ? rows : [], parallel: complete ? lane : null,
    next: typeof raw.next === 'string' ? raw.next : '', error: typeof raw.error === 'string' ? raw.error : '' };
}

export function physicsPlanners(capabilities) {
  const labels = { motion: 'Motion-aware · confirmed moving-arm shots', revised: 'Revised planner · recommended', hybrid: 'Current planner · manual fallback', fast: 'Faster planner · ~30 s decision budget', classic: 'Original planner · explicit fallback' };
  const ids = Array.isArray(capabilities?.planners)
    ? [...new Set(capabilities.planners.map(row => row?.id).filter(id => Object.hasOwn(labels, id)))] : [];
  const choices = (ids.length ? ids : ['classic']).map(id => ({ id, label: labels[id] }));
  const defaultPlanner = ids.includes(capabilities?.default_planner) ? capabilities.default_planner
    : choices.some(row => row.id === 'classic') ? 'classic' : choices[0].id;
  return { choices, defaultPlanner, advertised: ids.length > 0 };
}
/** Human-readable planning guidance. These messages never submit a request. */
export function physicsPlannerHelp(planner, advertised = true) {
  if (!advertised) return 'This server offers the original planner. Other planning methods are not configured here.';
  const help = {
    motion: 'Adds three settings confirmed after simulated arm motion to the expanded shot library, while preserving the current checked-shot fallback. This is a planner update, not new model training. Choose Plan shot, inspect both arms, then Run one drop. The motion selector still controls held versus driven execution.',
    revised: 'Checks the current shot and an expanded-library alternative, then predicts which flight to use. The current checked shot remains a fallback. Each search has a 30-second decision budget; startup and waiting can take longer. To use the current planner alone, select Current planner · manual fallback, then press Plan shot.',
    hybrid: 'Runs the current checked planner alone. This is the manual fallback. Select it, press Plan shot, review both arm poses, then press Run one drop.',
    fast: 'Returns a checked shot early when possible. The ~30 s decision budget excludes worker startup, queue waits and result checks. No automatic fallback.',
    classic: 'Original wider search. It can take longer. It runs only when you select it and press Plan shot.',
  };
  return help[planner] || 'Select an available planner, then press Plan shot.';
}
export function physicsPreviewExplanation(snapshot) {
  if (!['ready', 'completed'].includes(snapshot?.state)) return '';
  const value = snapshot.state === 'ready' ? snapshot.preview : snapshot.result;
  if (!['revised','motion'].includes(snapshot.planner) && !['revised','motion'].includes(value?.planner)) return '';
  const plannerName=snapshot.planner==='motion'||value?.planner==='motion'?'Motion-aware planner':'Revised planner';
  const selection = value?.selection || snapshot.preview?.selection;
  if (!selection) return `${plannerName}. The server did not report which checked shot was selected.`;
  if (plannerName === 'Motion-aware planner' && selection.source === 'confirmed_motion_exact' && selection.reason === 'exact_confirmed_position_rechecked') {
    return 'This exact bucket position has a previously confirmed moving-arm shot. Its complete approach path and final arm poses were checked again before preview. This preview is not a new drop result or evidence for other bucket positions.';
  }
  const reasons = {
    supported_challenger_margin_exceeds_threshold_with_unknown_baseline: 'The current shot’s flight prediction was unresolved; the alternative has a supported prediction with more than 5 mm clearance.',
    positive_corrected_margin_exceeds_checked_baseline: 'The alternative’s positive predicted clearance exceeds the current shot by more than 5 mm.',
    preserved_baseline_unknown_prediction: 'The flight comparison was unresolved, so the current checked shot was kept.',
    preserved_baseline_nonpositive_challenger: 'The alternative did not have positive predicted clearance, so the current checked shot was kept.',
    preserved_baseline_tie_or_insufficient_improvement: 'The alternative did not improve predicted clearance by more than 5 mm, so the current checked shot was kept.',
    only_current_checked: 'Only the current search produced a checked shot.',
    only_expanded_checked: 'Only the expanded search produced a checked shot.',
    expanded_error_current_fallback: 'The expanded search was unavailable, so the current checked shot was kept.',
    selection_error_current_fallback: 'The flight comparison was unavailable, so the current checked shot was kept.',
  };
  const source = selection.source === 'current' ? 'Current checked shot retained.'
    : selection.source === 'expanded' ? 'Expanded-library checked shot selected.' : 'Shot source not reported.';
  const reason = reasons[selection.reason] || 'The server reported a selection without a recognized explanation.';
  return `${source} ${reason} Preview is a checked pose and flight estimate, not a confirmed capture.`;
}
export class InteractivePhysics {
  constructor({
    fetcher = (...args) => globalThis.fetch(...args),
    onChange = () => {},
    schedule = (callback, delay) => globalThis.setTimeout(callback, delay),
    cancel = timer => globalThis.clearTimeout(timer),
  } = {}) {
    this.fetcher = fetcher; this.onChange = onChange; this.schedule = schedule; this.cancel = cancel;
    this.epoch = 0; this.timer = null; this.capabilities = null; this.planner = 'classic'; this.motionMode = 'held';
    this.snapshot = { state: 'unavailable', message: 'Physics planner unavailable.' };
  }
  get plannerOptions() { return physicsPlanners(this.capabilities); }
  get motionOptions() {
    const advertised=Array.isArray(this.capabilities?.motion_modes);
    const ids=advertised?this.capabilities.motion_modes.filter(id=>['held','driven'].includes(id)):['held'];
    return {advertised,choices:[...new Set(ids)],defaultMode:ids.includes(this.capabilities?.default_motion_mode)?this.capabilities.default_motion_mode:ids.includes('held')?'held':ids[0]||'held'};
  }
  selectMotionMode(id) {
    if(!this.available||this.busy||!this.motionOptions.choices.includes(id))return false;
    this.motionMode=id;this.onChange(this.snapshot);return true;
  }
  selectPlanner(id) {
    if (!this.available || this.busy || !this.plannerOptions.choices.some(row => row.id === id)) return false;
    if (id !== this.planner) { this.planner = id; this.invalidate('Planner changed. Plan a new shot.'); }
    return true;
  }
  get available() { return this.capabilities?.enabled === true; }
  get busy() { return ['submitting', 'submitting_drop', 'queued', 'planning', 'running'].includes(this.snapshot.state); }
  get canDrop() { return this.available && this.snapshot.state === 'ready' && hasNativePreview(this.snapshot.preview); }
  publish(value) { this.snapshot = value; this.onChange(value); }
  async initialize() {
    try {
      const response = await this.fetcher('/api/interactive-physics', { cache: 'no-store' });
      if (!response.ok) return false;
      const data = await response.json();
      if (data.enabled !== true) return false;
      this.capabilities = data;
      this.planner = this.plannerOptions.defaultPlanner;
      this.motionMode = this.motionOptions.defaultMode;
      this.publish({ state: 'idle', message: 'Place the bucket, then plan a shot.' });
      return true;
    } catch { return false; } // An older viewer remains usable without this optional API.
  }
  invalidate(message = 'Scene changed. Plan a new shot.') {
    ++this.epoch;
    if (this.timer !== null) this.cancel(this.timer);
    this.timer = null;
    this.publish({ state: this.available ? 'stale' : 'unavailable', message });
  }
  async json(url, options = {}) {
    const response = await this.fetcher(url, { cache: 'no-store', ...options });
    const data = await response.json();
    if (!response.ok) throw Error(data.error || data.message || `HTTP ${response.status}`);
    return data;
  }
  async plan(xy) {
    if (!this.available || this.busy) return false;
    if (!vector(xy, 2)) { this.publish({ state: 'failed', message: 'Enter a valid bucket X and Y.' }); return false; }
    const bounds = this.capabilities.bucket_bounds;
    if (bounds && ['x', 'y'].some((axis, i) => vector(bounds[axis], 2) && (xy[i] < bounds[axis][0] || xy[i] > bounds[axis][1]))) {
      this.publish({ state: 'failed', message: 'Bucket is outside the physics planner bounds.' }); return false;
    }
    const epoch = ++this.epoch, target = xy.slice(), planner = this.planner;
    const payload = { bucket_xy_m: target, ...(this.plannerOptions.advertised ? { planner } : {}) };
    if (this.timer !== null) this.cancel(this.timer);
    this.timer = null;
    this.publish({ state: 'submitting', bucket_xy_m: target, planner, message: 'Submitting shot plan…' });
    try {
      const job = await this.json('/api/interactive-physics/plan', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      if (epoch !== this.epoch) return false;
      if (typeof job.id !== 'string' || !job.id) throw Error('Planner did not return a job ID.');
      if (job.planner && job.planner !== planner) throw Error('Planner response belongs to another selected planner.');
      this.publish({ ...job, state: 'queued', bucket_xy_m: target, planner, message: 'Planning geometry and both arm poses…' });
      void this.poll(epoch, job.id, target);
      return true;
    } catch (error) { if (epoch === this.epoch) this.publish({ state: 'failed', message: error.message }); return false; }
  }
  async drop() {
    if (!this.canDrop) return false;
    const before = this.snapshot, epoch = this.epoch, motionMode = this.motionMode;
    // Synchronous state change prevents a second click from submitting another drop.
    this.publish({ ...before, state: 'submitting_drop', message: 'Starting one native simulated drop…' });
    try {
      const job = await this.json(`/api/interactive-physics/${encodeURIComponent(before.id)}/drop`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(this.motionOptions.advertised ? {motion_mode:motionMode} : {}) });
      if (epoch !== this.epoch) return false;
      if (job.id !== before.id) throw Error('Drop response belongs to another plan.');
      if(job.motion_mode && job.motion_mode!==motionMode)throw Error('Drop response belongs to another motion mode.');
      this.publish({ ...before, ...job, state: 'running', message: 'Running one native simulated drop…' });
      void this.poll(epoch, before.id, before.bucket_xy_m);
      return true;
    } catch (error) { if (epoch === this.epoch) this.publish({ ...before, state: 'failed', message: error.message }); return false; }
  }
  async poll(epoch, id, xy) {
    try {
      const job = await this.json(`/api/interactive-physics/${encodeURIComponent(id)}`);
      if (epoch !== this.epoch) return;
      if (job.id !== id || !sameXY(job.bucket_xy_m, xy)) throw Error('Planner response does not match this target.');
      if (!states.has(job.state)) throw Error('Unknown planner state.');
      if (job.planner && job.planner !== this.planner) throw Error('Planner response belongs to another selected planner.');
      if (job.preview?.planner && job.preview.planner !== this.planner) throw Error('Preview belongs to another selected planner.');
      if (job.state === 'ready' && (!hasNativePreview(job.preview) || !sameXY(job.preview.bucket_xy_m, xy))) throw Error('Plan has no complete native arm-pose preview.');
      if (job.state === 'completed' && (!job.result || !sameXY(job.result.bucket_xy_m, xy))) throw Error('Drop result does not match this target.');
      this.publish(job);
      if (!terminal.has(job.state)) this.timer = this.schedule(() => { this.timer = null; void this.poll(epoch, id, xy); }, 700);
    } catch (error) { if (epoch === this.epoch) this.publish({ state: 'failed', id, bucket_xy_m: xy, message: error.message }); }
  }
}

/** Audited local development comparison; never promotes a planner or starts a drop. */
export function hybridMissCorrectionSummary(study, videoAssets = {}) {
  const section = study?.hybrid_miss_correction;
  if (section?.version !== 'sircus-hybrid-miss-correction-v1') return null;
  const number = value => Number.isFinite(value) ? value : null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const text = value => typeof value === 'string' ? value : '';
  const hash = value => /^[a-f0-9]{64}$/i.test(value || '');
  const methods = ['original', 'corrected'];
  const outcomes = new Set(['direct', 'table', 'flight_miss', 'setup_rejected', 'invalid_physics', 'arm_assisted_capture']);
  const settings = raw => raw && typeof raw === 'object' ? {
    board_xy_m: vector(raw.board_xy_m, 2) ? raw.board_xy_m : null,
    board_height_m: number(raw.board_height_m), tilt_deg: number(raw.tilt_deg), drop_gap_m: number(raw.drop_gap_m),
    q10: vector(raw.q10, 6) ? raw.q10 : null, q14: vector(raw.q14, 6) ? raw.q14 : null,
    description: text(raw.description),
  } : null;
  const result = raw => {
    if (!raw || typeof raw !== 'object') return null;
    const row = Object.fromEntries(['requested', 'completed', 'released', 'captures', 'direct', 'table', 'robot_contacts'].map(key => [key, count(raw[key])]));
    const recorded = Array.isArray(raw.outcomes) ? raw.outcomes : [];
    row.valid = Object.values(row).every(value => value !== null) && row.requested > 0
      && row.completed === row.requested && row.released <= row.completed && row.robot_contacts <= row.released
      && row.captures === row.direct + row.table && row.captures <= row.released
      && recorded.length === row.completed && recorded.every(value => outcomes.has(value))
      && recorded.filter(value => value === 'direct').length === row.direct
      && recorded.filter(value => value === 'table').length === row.table
      && recorded.filter(value => value !== 'setup_rejected').length === row.released;
    row.rejected = row.completed === null || row.released === null ? null : row.completed - row.released;
    row.outcomes = recorded.filter(value => outcomes.has(value));
    return row;
  };
  const video = raw => {
    if (!raw || typeof raw.asset_id !== 'string' || !hash(raw.trace_sha256)) return null;
    const asset = videoAssets?.[raw.asset_id];
    if (!asset || asset.trace_sha256 !== raw.trace_sha256 || typeof asset.url !== 'string'
        || asset.url.length > 14 * 1024 * 1024 || !/^data:video\/mp4;base64,[A-Za-z0-9+/]+={0,2}$/.test(asset.url)) return null;
    return { asset_id: raw.asset_id, url: asset.url, trace_sha256: raw.trace_sha256, label: text(raw.label) };
  };
  const seen = new Set(), xy = new Set();
  let unique = true;
  const cases = (Array.isArray(section.cases) ? section.cases : []).flatMap(raw => {
    if (typeof raw?.id !== 'string' || !raw.id || !vector(raw.bucket_xy_m, 2)) { unique = false; return []; }
    const coord = JSON.stringify(raw.bucket_xy_m);
    if (seen.has(raw.id) || xy.has(coord)) unique = false;
    seen.add(raw.id); xy.add(coord);
    const d = raw.diagnosis;
    const diagnosis = hash(d?.evidence_sha256) ? {
      summary: text(d.summary), evidence_sha256: d.evidence_sha256,
      events: (Array.isArray(d.events) ? d.events : []).filter(e => Number.isFinite(e?.time_s) && e.time_s >= 0 && typeof e.label === 'string'),
    } : null;
    return [{ id: raw.id, bucket_xy_m: raw.bucket_xy_m, diagnosis,
      settings: Object.fromEntries(methods.map(key => [key, settings(raw.settings?.[key])])),
      results: Object.fromEntries(methods.map(key => [key, result(raw.results?.[key])])),
      videos: Object.fromEntries(methods.map(key => [key, video(raw.videos?.[key])])),
      modification: text(raw.modification),
    }];
  });
  const controls = { status: text(section.controls?.status), completed: count(section.controls?.completed), planned: count(section.controls?.planned) };
  const accounting = unique && cases.length === 3 && cases.every(row => methods.every(key => row.results[key]?.valid)
    && row.results.original.requested === row.results.corrected.requested);
  const complete = section.status === 'completed' && section.audit_status === 'passed' && section.physics_substeps === 64
    && controls.status === 'passed' && controls.planned > 0 && controls.completed === controls.planned && accounting;
  return { complete, accounting, status: text(section.status), phase: text(section.phase), audit: text(section.audit_status),
    completed: count(section.progress?.completed), planned: count(section.progress?.planned), controls,
    correction: { parameter: text(section.correction?.parameter), label: text(section.correction?.label), description: text(section.correction?.description) },
    cases, next: text(section.next), error: text(section.error), substeps: number(section.physics_substeps),
  };
}

/** Development search: preparation, first tries and fresh repeats stay separate. */
export function boardPoseRecoverySummary(study, videoAssets = {}) {
  const section = study?.board_pose_recovery;
  if (section?.version !== 'sircus-board-pose-recovery-v1') return null;
  const number = value => Number.isFinite(value) ? value : null;
  const count = value => Number.isInteger(value) && value >= 0 ? value : null;
  const text = value => typeof value === 'string' ? value : '';
  const hash = value => /^[a-f0-9]{64}$/i.test(value || '');
  const methods = ['original', 'search', 'repeat'];
  const allowed = new Set(['direct', 'table', 'flight_miss', 'setup_rejected', 'invalid_physics', 'arm_assisted_capture']);
  const result = raw => {
    if (!raw) return null;
    const row = Object.fromEntries(['requested', 'completed', 'released', 'captures', 'direct', 'table', 'arm_assisted', 'robot_contacts'].map(k => [k, count(raw[k])]));
    const outcomes = Array.isArray(raw.outcomes) ? raw.outcomes : [];
    row.valid = Object.values(row).every(x => x !== null) && row.completed === row.requested && row.released <= row.completed
      && row.robot_contacts <= row.released && row.captures === row.direct + row.table && row.captures <= row.released
      && outcomes.length === row.completed && outcomes.every(x => allowed.has(x))
      && outcomes.filter(x => x === 'direct').length === row.direct && outcomes.filter(x => x === 'table').length === row.table
      && outcomes.filter(x => x === 'arm_assisted_capture').length === row.arm_assisted
      && outcomes.filter(x => x !== 'setup_rejected').length === row.released;
    return row;
  };
  const settings = raw => raw ? { board_xy_m: vector(raw.board_xy_m, 2) ? raw.board_xy_m : null,
    board_height_m: number(raw.board_height_m), tilt_deg: number(raw.tilt_deg), drop_gap_m: number(raw.drop_gap_m),
    heading_offset_deg: number(raw.heading_offset_deg), twist_deg: number(raw.twist_deg),
    q10: vector(raw.q10, 6) ? raw.q10 : null, q14: vector(raw.q14, 6) ? raw.q14 : null } : null;
  const video = raw => {
    const asset = videoAssets?.[raw?.asset_id];
    return hash(raw?.trace_sha256) && asset?.trace_sha256 === raw.trace_sha256 && typeof asset.url === 'string'
      && asset.url.length <= 14 * 1024 * 1024 && /^data:video\/mp4;base64,[A-Za-z0-9+/]+={0,2}$/.test(asset.url)
      ? { url: asset.url, trace_sha256: raw.trace_sha256, label: text(raw.label) } : null;
  };
  const seen = new Set(), coordinates = new Set(); let valid = true;
  const cases = (Array.isArray(section.cases) ? section.cases : []).flatMap(raw => {
    if (!text(raw?.id) || !vector(raw.bucket_xy_m, 2)) { valid = false; return []; }
    const xy = JSON.stringify(raw.bucket_xy_m);
    if (seen.has(raw.id) || coordinates.has(xy)) valid = false;
    seen.add(raw.id); coordinates.add(xy);
    const preparation = Object.fromEntries(['proposed', 'checked', 'admitted', 'selected'].map(k => [k, count(raw.preparation?.[k])]));
    if (Object.values(preparation).some(x => x === null) || preparation.selected > preparation.admitted || preparation.selected > preparation.proposed) valid = false;
    const confirmed = (Array.isArray(raw.confirmed_settings) ? raw.confirmed_settings : []).map(r => ({
      candidate_id: text(r.candidate_id), captures: count(r.repeat_captures), completed: count(r.repeat_completed), settings: settings(r.settings),
    }));
    if (confirmed.some(r => !r.candidate_id || r.completed !== 3 || r.captures !== 3)
        || new Set(confirmed.map(r => r.candidate_id)).size !== confirmed.length) valid = false;
    return [{ id: raw.id, bucket_xy_m: raw.bucket_xy_m, preparation, confirmed,
      results: Object.fromEntries(methods.map(k => [k, result(raw.results?.[k])])),
      settings: Object.fromEntries(['original', 'selected'].map(k => [k, settings(raw.settings?.[k])])),
      videos: Object.fromEntries(['original', 'selected', 'closest'].map(k => [k, video(raw.videos?.[k])])),
    }];
  });
  const controls = { status: text(section.controls?.status), completed: count(section.controls?.completed), planned: count(section.controls?.planned) };
  const accounting = valid && cases.length === 3 && cases.every(r => methods.every(k => r.results[k]?.valid)
    && r.results.original.requested === 3 && r.results.search.requested === r.preparation.selected
    && r.confirmed.length * 3 <= r.results.repeat.captures);
  const complete = section.status === 'completed' && section.audit_status === 'passed' && section.physics_substeps === 64
    && controls.status === 'passed' && controls.completed === 18 && controls.planned === 18 && accounting;
  return { complete, accounting, cases, controls, status: text(section.status), phase: text(section.phase), audit: text(section.audit_status),
    completed: count(section.progress?.completed), planned: count(section.progress?.planned), substeps: number(section.physics_substeps),
    next: text(section.next), error: text(section.error) };
}


// The existing server serves this module; no new endpoint or restart is needed.
export const { boardFirstValidCounts, boardFirstRescoreReady, boardFirstComparisonReady, renderBoardFirst } = (() => {
// Read-only view. Audited historical relabeling is separate from new test drops.
const VERSION = 'sircus-board-first-display-v1';
const integer = n => Number.isInteger(n) && n >= 0;
const hash = h => typeof h === 'string' && /^[a-f0-9]{64}$/.test(h);
function validCounts(c) {
  return !!c && ['scorable_native','old_captures','new_captures','gained','lost','unchanged_captures','unchanged_misses','invalid_native'].every(k => integer(c[k]))
    && c.old_captures === c.unchanged_captures + c.lost
    && c.new_captures === c.unchanged_captures + c.gained
    && c.scorable_native === c.unchanged_captures + c.gained + c.lost + c.unchanged_misses + c.invalid_native;
}
const audited = x => x?.status === 'completed' && x.audit_status === 'passed'
  && hash(x.provenance?.report_sha256) && hash(x.provenance?.audit_sha256);
function rescoreReady(x) {
  if (!audited(x) || !validCounts(x.counts) || !Array.isArray(x.positions)) return false;
  const keys = new Set();
  for (const p of x.positions) {
    if (!Array.isArray(p.bucket_xy_m) || p.bucket_xy_m.length !== 2 || !p.bucket_xy_m.every(Number.isFinite) || !validCounts(p.counts)) return false;
    const key = JSON.stringify(p.bucket_xy_m); if (keys.has(key)) return false; keys.add(key);
  }
  return ['scorable_native','old_captures','new_captures','gained','lost','unchanged_captures','unchanged_misses','invalid_native'].every(k => x.positions.reduce((a,p)=>a+p.counts[k],0) === x.counts[k]);
}
function comparisonReady(x) {
  return audited(x) && x.physics_substeps === 64 && x.positions === 50 && x.frozen_before_test === true
    && Array.isArray(x.methods) && x.methods.length === 2 && new Set(x.methods.map(m=>m.id)).size === 2
    && x.methods.every(m => hash(m.checkpoint_sha256) && m.attempts === 50
      && ['captures','setup_rejections','released_misses','invalid_physics'].every(k=>integer(m[k]))
      && m.captures + m.setup_rejections + m.released_misses + m.invalid_physics === 50);
}
function table(root, id, headings, rows) {
  const node = root.querySelector(`[data-board-first="${id}"]`); node.replaceChildren();
  if (!rows.length) return;
  const doc = root.ownerDocument, tab = doc.createElement('table'), head = doc.createElement('thead'), body = doc.createElement('tbody');
  const line = (values, tag) => { const tr=doc.createElement('tr'); for(const value of values){const td=doc.createElement(tag);td.textContent=String(value);tr.append(td);}return tr; };
  head.append(line(headings,'th')); for(const row of rows)body.append(line(row,'td'));
  tab.append(head,body);node.append(tab);
}
function renderBoardFirst(root, raw) {
  root.hidden = raw?.version !== VERSION; if(root.hidden)return;
  const text = (id,value) => {root.querySelector(`[data-board-first="${id}"]`).textContent=value;};
  const r=raw.rescore, c=raw.comparison, ready=rescoreReady(r), tested=comparisonReady(c);
  text('status', ready ? 'Saved-shot rescoring complete · original labels preserved' : 'Checking saved trajectories · final counts await the independent audit');
  text('scope', raw.scope ?? 'Simulation only. Historical relabeling creates no new drops.');
  table(root,'counts',['Saved drops scored','Previously accepted','Accepted under board-first rule','Newly accepted','No longer accepted'],ready?[[r.counts.scorable_native,r.counts.old_captures,r.counts.new_captures,r.counts.gained,r.counts.lost]]:[]);
  text('changes',ready?`${r.counts.gained} saved captures are newly accepted; ${r.counts.lost} are not confirmed under the board-first evidence rule. ${r.counts.invalid_native} invalid-physics traces remain excluded. Contact presence does not prove that the contact caused a bounce.`:'No new capture total is claimed yet.');
  const changed=ready?r.positions.filter(p=>p.counts.gained||p.counts.lost).sort((a,b)=>b.counts.gained-a.counts.gained||b.counts.lost-a.counts.lost):[];
  table(root,'positions',['Bucket X, Y (mm)','Saved drops','Old captures','New captures','Gained / lost'],changed.map(p=>[p.bucket_xy_m.map(v=>(1000*v).toFixed(1)).join(', '),p.counts.scorable_native,p.counts.old_captures,p.counts.new_captures,`${p.counts.gained} / ${p.counts.lost}`]));
  text('training',raw.training_text??'The same small network ranks proposed shots. It is retrained on corrected TRAIN labels, selected using validation data, then frozen before new test drops.');
  text('test-status',tested?'Fresh 50-position comparison complete · both checkpoints frozen':`Fresh 50-position comparison: ${c?.phase??'pending'}. Results appear after the independent audit.`);
  table(root,'comparison',['Frozen selector','Captures / 50','Setup refused','Released misses','Invalid physics','Mean decision time (s)'],tested?c.methods.map(m=>[m.label,`${m.captures} / 50`,m.setup_rejections,m.released_misses,m.invalid_physics,Number.isFinite(m.mean_planning_s)?m.mean_planning_s.toFixed(2):'—']):[]);
  text('conclusion',tested?c.conclusion:'Re-scoring alone is not evidence that a newly trained model generalizes better.');
  text('proof',ready?`Rescore report SHA-256: ${r.provenance.report_sha256}. Independent audit: ${r.provenance.audit_sha256}.`:'');
}

return { boardFirstValidCounts:validCounts, boardFirstRescoreReady:rescoreReady, boardFirstComparisonReady:comparisonReady, renderBoardFirst };
})();

export const { expandedSelectorReady, renderExpandedSelector } = (() => {
const VERSION = 'sircus-expanded-selector-display-v1';
const integer = n => Number.isInteger(n) && n >= 0;
const hash = h => typeof h === 'string' && /^[a-f0-9]{64}$/.test(h);
const outcomes = new Set(['capture','setup refused','flight miss','invalid physics']);
function ready(x) {
  if (x?.version !== VERSION || x.status !== 'completed' || x.audit_status !== 'passed'
    || x.positions !== 50 || x.physics_substeps !== 64 || x.frozen_before_test !== true
    || !hash(x.provenance?.report_sha256) || !hash(x.provenance?.audit_sha256)
    || !Array.isArray(x.methods) || x.methods.length !== 2
    || x.methods.map(m=>m.id).sort().join(',') !== 'current,expanded') return false;
  if (!x.methods.every(m => m.attempts === 50 && hash(m.checkpoint_sha256)
    && ['captures','setup_rejections','released_misses','invalid_physics'].every(k=>integer(m[k]))
    && m.captures+m.setup_rejections+m.released_misses+m.invalid_physics === 50
    && Number.isFinite(m.mean_decision_s) && m.mean_decision_s >= 0
    && Number.isFinite(m.mean_request_s) && m.mean_request_s >= m.mean_decision_s)) return false;
  if (!Array.isArray(x.library_rows) || x.library_rows.length !== 2
    || !x.library_rows.every(r=>typeof r.label==='string' && ['positions','settings','capturing_settings'].every(k=>integer(r[k])) && r.capturing_settings<=r.settings)
    || !Array.isArray(x.results) || x.results.length !== 50) return false;
  const positions = new Set();
  for (const row of x.results) {
    if (!Array.isArray(row.bucket_xy_m) || row.bucket_xy_m.length !== 2 || !row.bucket_xy_m.every(Number.isFinite)
      || !outcomes.has(row.current) || !outcomes.has(row.expanded)) return false;
    const key = JSON.stringify(row.bucket_xy_m); if (positions.has(key)) return false; positions.add(key);
  }
  return x.methods.every(m => [['captures','capture'],['setup_rejections','setup refused'],['released_misses','flight miss'],['invalid_physics','invalid physics']]
    .every(([key,value])=>x.results.filter(r=>r[m.id]===value).length === m[key]));
}
function table(root, id, headings, rows) {
  const node=root.querySelector(`[data-expanded="${id}"]`); node.replaceChildren();
  if (!rows.length) return;
  const doc=root.ownerDocument, tab=doc.createElement('table'), head=doc.createElement('thead'), body=doc.createElement('tbody');
  const line=(values,tag)=>{const tr=doc.createElement('tr');for(const value of values){const td=doc.createElement(tag);td.textContent=String(value);tr.append(td);}return tr;};
  head.append(line(headings,'th'));for(const row of rows)body.append(line(row,'td'));tab.append(head,body);node.append(tab);
}
function render(root, raw) {
  root.hidden=raw?.version !== VERSION;if(root.hidden)return;
  const text=(id,value)=>{root.querySelector(`[data-expanded="${id}"]`).textContent=value;};
  const complete=ready(raw);
  text('status',complete?'Expanded-library comparison complete · independently checked':`Expanded-library comparison: ${raw.phase??'preparing'}. Final capture counts await the evidence audit.`);
  text('data',raw.training_text??'Preparing distinct shot settings and position-separated training and validation data.');
  table(root,'library',['Data split','Bucket positions','Distinct settings','Settings with captures'],complete?raw.library_rows.map(r=>[r.label,r.positions,r.settings,r.capturing_settings]):[]);
  const ordered=complete?['current','expanded'].map(id=>raw.methods.find(m=>m.id===id)):[];
  table(root,'comparison',['Result','Current planner','Expanded selector'],complete?[
    ['Captured and retained',...ordered.map(m=>`${m.captures} / 50`)],
    ['No checked setup',...ordered.map(m=>m.setup_rejections)],
    ['Released but missed',...ordered.map(m=>m.released_misses)],
    ['Invalid physics',...ordered.map(m=>m.invalid_physics)],
    ['Mean decision time (s)',...ordered.map(m=>m.mean_decision_s.toFixed(2))],
    ['Mean full request time (s)',...ordered.map(m=>m.mean_request_s.toFixed(2))],
  ]:[]);
  table(root,'positions',['Bucket X, Y (mm)','Current planner','Expanded selector'],complete?raw.results.map(r=>[r.bucket_xy_m.map(v=>(1000*v).toFixed(1)).join(', '),r.current,r.expanded]):[]);
  text('conclusion',complete?raw.conclusion:'No improvement is claimed before all test attempts and controls are checked.');
  text('timing',complete?raw.timing_text:'');
  text('proof',complete?`Report SHA-256: ${raw.provenance.report_sha256}. Independent audit: ${raw.provenance.audit_sha256}. Checkpoint and library identities are bound before test drops.`:'');
}
return {expandedSelectorReady:ready,renderExpandedSelector:render};
})();

// A read-only view of four audited saved flights. It never calls the planner.
export const { expandedSelectorReplaysReady, expandedSelectorReplayMovie, renderExpandedSelectorReplays } = (() => {
  const VERSION = 'sircus-expanded-selector-replays-display-v1';
  const METHODS = ['current', 'expanded'];
  const CASES = ['04', '10', '19', '47'].map(n => `expanded-selector-test-${n}`);
  const hash = h => typeof h === 'string' && /^[a-f0-9]{64}$/.test(h);
  const vector = (v,n) => Array.isArray(v) && v.length === n && v.every(Number.isFinite);
  const cache = new WeakMap();
  function ready(x) {
    if (x?.version !== VERSION || x.status !== 'completed' || x.audit_status !== 'passed'
      || x.physics_substeps !== 64 || !['report_sha256','audit_sha256','diagnosis_sha256'].every(k=>hash(x.provenance?.[k]))
      || x.parent_summary?.positions !== 50 || x.parent_summary.current_captures !== 44 || x.parent_summary.expanded_captures !== 44
      || !Array.isArray(x.cases) || x.cases.length !== 4 || x.cases.map(c=>c.id).join() !== CASES.join()) return false;
    return x.cases.every((c,i) => {
      const lost = i === 0 || i === 2;
      if (c.change !== (lost?'expanded_lost':'expanded_gained') || !vector(c.bucket_xy_m,2)
        || !Array.isArray(c.findings) || !c.findings.every(t=>typeof t==='string')
        || !Array.isArray(c.hypotheses) || !c.hypotheses.every(t=>typeof t==='string')) return false;
      return METHODS.every(method => {
        const m=c.methods?.[method], s=m?.settings;
        return m?.outcome?.capture === (method==='current'?lost:!lost)
          && typeof m.id==='string' && typeof m.summary==='string' && Number.isFinite(m.outcome.max_retention_s) && m.outcome.max_retention_s>=0
          && vector(s?.board_center_m,3) && vector(s?.command_board_center_m,3) && vector(s?.release_ball_center_m,3)
          && ['board_height_m','tilt_deg','drop_gap_m','heading_offset_deg','twist_deg'].every(k=>Number.isFinite(s[k]))
          && s.drop_gap_m>0 && vector(s.q10_rad,6) && vector(s.q14_rad,6)
          && hash(m.trace?.sha256) && Number.isInteger(m.trace.column) && m.trace.column>=0;
      });
    });
  }
  function movie(c,assets) {
    const v=c.video, a=v && assets?.[v.asset_id];
    if (!a || !hash(v.video_sha256) || !hash(v.receipt_sha256)
      || a.video_sha256!==v.video_sha256 || a.receipt_sha256!==v.receipt_sha256
      || a.case_id!==c.id || a.native_steps_added!==0 || a.held_arm_poses!==true
      || !METHODS.every(m=>a.methods?.[m]?.record_id===c.methods[m].id
        && a.methods[m].trace_sha256===c.methods[m].trace.sha256 && a.methods[m].column===c.methods[m].trace.column)
      || typeof a.url!=='string' || a.url.length>80*1024*1024
      || !/^data:video\/mp4;base64,[A-Za-z0-9+/]+={0,2}$/.test(a.url)) return null;
    return a;
  }
  function render(root,raw,assets={}) {
    root.hidden=raw?.version!==VERSION;if(root.hidden)return;
    const signature=JSON.stringify([raw,Object.entries(assets).map(([k,v])=>[k,v?.video_sha256,v?.receipt_sha256,v?.case_id,v?.url?.length])]);
    if(cache.get(root)===signature)return;cache.set(root,signature);
    const doc=root.ownerDocument, find=k=>root.querySelector(`[data-expanded-replay="${k}"]`);
    const complete=ready(raw), cases=find('cases');cases.replaceChildren();
    find('status').textContent=complete?'Four paired saved-flight replays · evidence checked':'Saved-flight comparison awaits verified evidence. No final outcomes are shown yet.';
    find('summary').textContent=complete?'Both methods captured 44 of 50 new bucket positions. The expanded selector gained two positions and lost two. The current interactive planner remains unchanged.':'';
    find('proof').textContent=complete?`Parent report: ${raw.provenance.report_sha256}. Parent audit: ${raw.provenance.audit_sha256}. Diagnosis: ${raw.provenance.diagnosis_sha256}.`:'';
    if(!complete)return;
    const el=(parent,tag,text,cls)=>{const n=doc.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;parent.append(n);return n;};
    const mm=v=>(v*1000).toFixed(1), deg=v=>v.toFixed(2), vec=v=>v.map(mm).join(', ');
    const table=(parent,rows)=>{
      const wrap=el(parent,'div',undefined,'table-wrap'),t=el(wrap,'table'),head=el(t,'thead'),h=el(head,'tr'),body=el(t,'tbody');
      ['Setting','Current planner','Expanded selector'].forEach(x=>{el(h,'th',x).scope='col';});
      for(const row of rows){const tr=el(body,'tr');row.forEach((x,i)=>{const cell=el(tr,i?'td':'th',x);if(!i)cell.scope='row';});}
    };
    for(const c of raw.cases){
      const card=el(cases,'article',undefined,'hybrid-miss-case');card.id=`expanded-selector-replay-${c.id.slice(-2)}`;
      el(card,'h3',`Case ${c.id.slice(-2)} · bucket (${vec(c.bucket_xy_m)}) mm · expanded selector ${c.change==='expanded_lost'?'lost':'gained'} this capture`);
      const list=el(card,'ul',undefined,'diagnosis-list');for(const m of METHODS)el(list,'li',`${m==='current'?'Current planner':'Expanded selector'}: ${c.methods[m].summary}`);
      const settings=(key,format)=>METHODS.map(m=>format(c.methods[m].settings[key]));
      table(card,[
        ['Recorded outcome',...METHODS.map(m=>c.methods[m].outcome.capture?`Capture · ${c.methods[m].outcome.route_class}`:'Miss')],
        ['Measured board center X, Y, Z (mm)',...settings('board_center_m',vec)],
        ['Board tilt from horizontal (°)',...settings('tilt_deg',deg)],
        ['Drop gap (mm)',...settings('drop_gap_m',mm)],
        ['Ball release center X, Y, Z (mm)',...settings('release_ball_center_m',vec)],
        ['Longest continuous whole-ball retention (s)',...METHODS.map(m=>c.methods[m].outcome.max_retention_s.toFixed(3))],
      ]);
      const detail=el(card,'details');el(detail,'summary','Orientation, arm joints and source identities');
      table(detail,[
        ['Commanded board center X, Y, Z (mm)',...settings('command_board_center_m',vec)],
        ['Commanded board center height (mm)',...settings('board_height_m',mm)],
        ['Heading offset / board twist (°)',...METHODS.map(m=>`${deg(c.methods[m].settings.heading_offset_deg)} / ${deg(c.methods[m].settings.twist_deg)}`)],
        ['Dropper arm joints (rad)',...settings('q10_rad',v=>v.map(n=>n.toFixed(5)).join(', '))],
        ['Board arm joints (rad)',...settings('q14_rad',v=>v.map(n=>n.toFixed(5)).join(', '))],
        ['Saved setting used as a starting candidate',...METHODS.map(m=>c.methods[m].selection?.source_id??'Not recorded')],
        ['Deduplicated source key',...METHODS.map(m=>c.methods[m].selection?.source_setting_key??'No expanded-library key')],
        ['Source bucket X, Y (mm)',...METHODS.map(m=>vector(c.methods[m].selection?.source_bucket_xy_m,2)?vec(c.methods[m].selection.source_bucket_xy_m):'Not recorded')],
        ['Source-to-target bucket distance (mm)',...METHODS.map(m=>Number.isFinite(c.methods[m].selection?.source_distance_m)?mm(c.methods[m].selection.source_distance_m):'Not recorded')],
        ['Intended route / predicted flight route',...METHODS.map(m=>`${c.methods[m].selection?.intended_route??'Not recorded'} / ${c.methods[m].selection?.prediction?.predicted_route??'Not recorded'}`)],
        ['Learned capture estimate (not a guarantee)',...METHODS.map(m=>Number.isFinite(c.methods[m].selection?.probabilities?.capture_probability)?`${(100*c.methods[m].selection.probabilities.capture_probability).toFixed(1)}%`:'Not recorded')],
        ['How this estimate was used',...METHODS.map(m=>c.methods[m].selection?.probability_use==='used_for_neural_proposal_order'?'Used to rank proposed shots':c.methods[m].selection?.probability_use==='posthoc_score_of_unranked_joint_alternative'?'Computed after the test for explanation; did not choose this arm alternative':'Not recorded')],
        ['Recorded shot ID',...METHODS.map(m=>c.methods[m].id)],
        ['Saved trajectory SHA-256',...METHODS.map(m=>c.methods[m].trace.sha256)],
      ]);
      const measured=el(card,'details');el(measured,'summary','Measured contact timing and flight details');
      const eventList=el(measured,'ul',undefined,'diagnosis-list');for(const fact of c.findings)el(eventList,'li',fact);
      if(c.hypotheses.length){el(measured,'p','Possible next changes — not yet tested','fine');const l=el(measured,'ul',undefined,'diagnosis-list');for(const h of c.hypotheses)el(l,'li',h);}
      const clip=movie(c,assets),figure=el(card,'figure');
      if(clip){
        el(figure,'figcaption','Current planner (left) · expanded selector (right). Recorded samples replay at ¼ speed; a finished side holds its final recorded frame.');
        const player=el(figure,'video');player.controls=true;player.preload='none';player.playsInline=true;player.src=clip.url;
        player.setAttribute('aria-label',`Paired saved flights at bucket ${vec(c.bucket_xy_m)} mm`);
        const controls=el(figure,'div',undefined,'replay-controls');
        const replay=el(controls,'button','Replay from start','quiet');replay.type='button';
        const label=el(controls,'label','Playback speed '),speed=el(label,'select');speed.setAttribute('aria-label','Playback speed relative to simulation');
        for(const [value,text]of [['1','¼× simulation'],['2','½× simulation'],['4','1× simulation']]){const o=el(speed,'option',text);o.value=value;}
        const note=el(figure,'p','','fine');
        replay.onclick=()=>{player.currentTime=0;Promise.resolve(player.play()).catch(()=>{note.textContent='Use the video Play control to start playback.';});};
        speed.onchange=()=>{player.playbackRate=Number(speed.value);};
        el(figure,'p',`Video SHA-256: ${c.video.video_sha256}`,'fine evidence-id');
      }else el(figure,'p','The paired movie will appear after its file and both source traces are verified.','fine');
    }
  }
  return {expandedSelectorReplaysReady:ready,expandedSelectorReplayMovie:movie,renderExpandedSelectorReplays:render};
})();

// Read-only native64 diagnostic; this module never selects or executes a shot.
export const {bucketApproachReady, renderBucketApproach} = (() => {
  const VERSION='sircus-bucket-approach-display-v1';
  const cache=new WeakMap();
  const CASES=['04','10','19'].map(n=>`expanded-selector-test-${n}`);
  const METHODS=['original','corrected'];
  const hash=v=>typeof v==='string' && /^[a-f0-9]{64}$/.test(v);
  const integer=v=>Number.isInteger(v) && v>=0;
  const vector=(v,n)=>Array.isArray(v) && v.length===n && v.every(Number.isFinite);
  const settings=s=>s===null || (vector(s?.values,5) && s.values[4]>0 && vector(s.q10_rad,6) && vector(s.q14_rad,6)
    && vector(s.release_ball_center_m,3) && Number.isFinite(s.heading_offset_deg) && Number.isFinite(s.twist_deg));
  function counts(r){return r && r.requested===3 && r.completed===3
    && ['released','captures','flight_misses','setup_rejections','invalid_physics','robot_contacts','bucket_contacts'].every(k=>integer(r[k]))
    && r.released+r.setup_rejections===3 && r.captures+r.flight_misses+r.invalid_physics===r.released
    && r.robot_contacts<=r.released && r.bucket_contacts<=r.released;}
  function forecast(f){return f && typeof f.summary==='string' && typeof f.limits==='string'
    && ['first_collision_s','minimum_margin_m','opening_margin_m'].every(k=>f[k]===null || Number.isFinite(f[k]))
    && (f.first_collision_s===null || f.first_collision_s>=0)
    && (f.collision===null || typeof f.collision==='boolean');}
  function ready(x){
    if(x?.version!==VERSION || x.status!=='completed' || x.audit_status!=='passed' || x.scope!=='development'
      || x.physics_substeps!==64 || x.frozen_before_native!==true
      || !['report_sha256','audit_sha256','preparation_sha256'].every(k=>hash(x.provenance?.[k]))
      || !integer(x.checks_count) || x.checks_count<1
      || !Array.isArray(x.cases) || x.cases.map(c=>c.id).join()!==CASES.join()
      || !Array.isArray(x.diagnostic_controls) || x.diagnostic_controls.length!==1
      || !Array.isArray(x.preservation) || x.preservation.length!==4
      || new Set(x.preservation.map(p=>p.id)).size!==4
      || !integer(x.native_releases) || !['controls_pre','controls_post'].every(p=>x.controls?.[p]?.status==='passed' && x.controls[p].requested===9))return false;
    for(const c of x.cases){
      if(!vector(c.bucket_xy_m,2) || !['current','expanded'].includes(c.original_method)
        || typeof c.selection_comparison?.changed!=='boolean' || typeof c.selection_comparison.statement!=='string'
        || typeof c.selection_comparison.without_check_id!=='string' || !vector(c.selection_comparison.without_check_values,5)
        || !integer(c.selection_comparison.checked_proposals) || !integer(c.selection_comparison.admitted_candidates)
        || (c.selection_comparison.with_check_id!==null && typeof c.selection_comparison.with_check_id!=='string')
        || (c.selection_comparison.with_check_values!==null && !vector(c.selection_comparison.with_check_values,5)))return false;
      for(const key of METHODS){const m=c.methods?.[key];if(!counts(m)||!settings(m.settings)||!forecast(m.forecast)
        || (m.settings===null)!==(m.setup_rejections===3))return false;}
    }
    if(![...x.preservation,...x.diagnostic_controls].every(p=>vector(p.bucket_xy_m,2)&&counts(p)&&settings(p.settings)&&p.settings!==null&&forecast(p.forecast)))return false;
    return x.native_releases===18+[...x.preservation,...x.diagnostic_controls].reduce((n,p)=>n+p.released,0)
      +x.cases.reduce((n,c)=>n+METHODS.reduce((s,k)=>s+c.methods[k].released,0),0);
  }
  function render(root,raw){
    root.hidden=raw?.version!==VERSION;if(root.hidden)return;
    const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
    const doc=root.ownerDocument,find=k=>root.querySelector(`[data-bucket-approach="${k}"]`),complete=ready(raw);
    for(const k of ['cases','preservation','diagnostic'])find(k).replaceChildren();
    find('status').textContent=complete?'Bucket-approach correction complete · native drops independently checked':'Bucket-approach test awaits a completed independent audit. Final capture counts are not shown yet.';
    for(const k of ['summary','controls','conclusion','proof','limits'])find(k).textContent='';
    if(!complete)return;
    const el=(p,tag,text,cls)=>{const n=doc.createElement(tag);if(text!==undefined)n.textContent=String(text);if(cls)n.className=cls;p.append(n);return n;};
    const table=(parent,headings,rows)=>{const t=el(parent,'table'),h=el(el(t,'thead'),'tr'),b=el(t,'tbody');headings.forEach(v=>{el(h,'th',v).scope='col';});for(const values of rows){const tr=el(b,'tr');values.forEach((v,i)=>{const n=el(tr,i?'td':'th',v);if(!i)n.scope='row';});}};
    const mm=n=>(1000*n).toFixed(1),vec=v=>v.map(mm).join(', '),number=(n,format)=>n===null?'Not predicted':format(n);
    const sum=k=>raw.cases.reduce((n,c)=>n+c.methods[k].captures,0);
    find('summary').textContent=`Three previously missed placements, three repeat slots each: unchanged shots ${sum('original')}/9 captures; approach-checked selection ${sum('corrected')}/9. Setup refusals remain unsuccessful attempts. Choices were frozen before these drops.`;
    for(const c of raw.cases){
      const card=el(find('cases'),'article',undefined,'hybrid-miss-case');card.id=`bucket-approach-${c.id.slice(-2)}`;
      el(card,'h3',`Case ${c.id.slice(-2)} · bucket (${vec(c.bucket_xy_m)}) mm`);
      el(card,'p',`Original shot came from the ${c.original_method==='current'?'current planner':'expanded selector'} in the earlier comparison.`,'fine');
      const comparison=c.selection_comparison;
      el(card,'p',`${comparison.statement} (${comparison.admitted_candidates} admitted candidates from ${comparison.checked_proposals} setup checks.)`,'scope-note');
      const pair=METHODS.map(k=>c.methods[k]);
      const wrap=el(card,'div',undefined,'table-wrap');
      table(wrap,['Result / setting','Unchanged missed shot','Approach-checked choice'],[
        ['Captured and retained',...pair.map(m=>`${m.captures} / 3`)],
        ['Released but missed',...pair.map(m=>m.flight_misses)],
        ['No checked setup / invalid physics',...pair.map(m=>`${m.setup_rejections} / ${m.invalid_physics}`)],
        ['Shots with robot / pre-entry bucket contact',...pair.map(m=>`${m.robot_contacts} / ${m.bucket_contacts}`)],
        ['Commanded board center X, Y, Z (mm)',...pair.map(m=>m.settings?vec(m.settings.values.slice(0,3)):'No selection')],
        ['Board tilt from horizontal (°)',...pair.map(m=>m.settings?m.settings.values[3].toFixed(2):'—')],
        ['Drop gap (mm)',...pair.map(m=>m.settings?mm(m.settings.values[4]):'—')],
        ['Ball release center X, Y, Z (mm)',...pair.map(m=>m.settings?vec(m.settings.release_ball_center_m):'—')],
        ['Forecast approach',...pair.map(m=>m.forecast.summary)],
        ['Predicted first wall contact (s)',...pair.map(m=>number(m.forecast.first_collision_s,n=>n.toFixed(4)))],
        ['Predicted minimum wall margin (mm)',...pair.map(m=>number(m.forecast.minimum_margin_m,mm))],
        ['Predicted opening margin (mm)',...pair.map(m=>number(m.forecast.opening_margin_m,mm))],
      ]);
      const rankDetail=el(card,'details');el(rankDetail,'summary','What would ranking without the new check choose?');
      el(rankDetail,'p',`Without full-path checking: ${comparison.without_check_id}. With checking: ${comparison.with_check_id??'no selection'}.`,'fine');
      const recipe=v=>v?`board (${vec(v.slice(0,3))}) mm; tilt ${v[3].toFixed(2)}°; gap ${mm(v[4])} mm`:'No selection';
      el(rankDetail,'p',`Without: ${recipe(comparison.without_check_values)}. With: ${recipe(comparison.with_check_values)}.`,'fine');
      el(rankDetail,'p','This compares ranking on exactly the same admitted candidates. Only the selected correction and unchanged original were dropped; a different counterfactual choice was not tested. More candidate search can itself improve the result.','fine');
      const detail=el(card,'details');el(detail,'summary','Arm joints, orientation and forecast limits');
      table(el(detail,'div',undefined,'table-wrap'),['Setting','Unchanged missed shot','Approach-checked choice'],[
        ['Heading offset / board twist (°)',...pair.map(m=>m.settings?`${m.settings.heading_offset_deg.toFixed(2)} / ${m.settings.twist_deg.toFixed(2)}`:'—')],
        ['Dropper joints (rad)',...pair.map(m=>m.settings?m.settings.q10_rad.map(n=>n.toFixed(5)).join(', '):'—')],
        ['Bouncer joints (rad)',...pair.map(m=>m.settings?m.settings.q14_rad.map(n=>n.toFixed(5)).join(', '):'—')],
        ['Forecast limitation',...pair.map(m=>m.forecast.limits)],
      ]);
    }
    table(find('diagnostic'),['Unchanged shot','Bucket X, Y (mm)','Captures','Robot contact repeats'],raw.diagnostic_controls.map(p=>[p.id,vec(p.bucket_xy_m),`${p.captures} / 3`,`${p.robot_contacts} / 3`]));
    table(find('preservation'),['Saved successful shot','Bucket X, Y (mm)','Captures','Forecast approach'],raw.preservation.map(p=>[p.id,vec(p.bucket_xy_m),`${p.captures} / 3`,p.forecast.summary]));
    const preserved=raw.preservation.reduce((n,p)=>n+p.captures,0);
    const warnings=raw.preservation.filter(p=>p.captures>0 && p.forecast.collision===true).length;
    find('controls').textContent=`${warnings?`${warnings} previously successful setting(s) captured despite a nominal bucket-collision warning. `:''}Unchanged successful shots: ${preserved}/12 captures. All 18 positive/negative control checks passed. ${raw.native_releases} native releases; ${raw.checks_count.toLocaleString()} independent evidence checks.`;
    find('conclusion').textContent=raw.conclusion;
    find('limits').textContent=raw.limits;
    find('proof').textContent=`Report: ${raw.provenance.report_sha256}. Independent audit: ${raw.provenance.audit_sha256}. Frozen preparation: ${raw.provenance.preparation_sha256}.`;
  }
  return {bucketApproachReady:ready,renderBucketApproach:render};
})();

// Additive result display: no planner API, execution controls or automatic promotion.
export const {approachComparisonReady, renderApproachComparison} = (() => {
  const VERSION='sircus-approach-comparison-display-v1', METHODS=['current','approach'];
  const hash=h=>typeof h==='string' && /^[a-f0-9]{64}$/.test(h);
  const integer=n=>Number.isInteger(n) && n>=0;
  const nonnegative=n=>Number.isFinite(n) && n>=0;
  const vector=v=>Array.isArray(v) && v.length===2 && v.every(Number.isFinite);
  const outcomes=['capture','flight miss','setup refused','invalid physics'];
  const cache=new WeakMap();
  function ready(x){
    if(x?.version!==VERSION || x.status!=='completed' || x.audit_status!=='passed' || x.positions!==50
      || x.physics_substeps!==64 || x.frozen_before_test!==true || x.attempts_per_position!==1
      || !nonnegative(x.planning_budget_s) || x.planning_budget_s<=0 || !integer(x.checks_count) || x.checks_count<1
      || !['report_sha256','audit_sha256','contract_sha256','manifest_sha256'].every(k=>hash(x.provenance?.[k]))
      || !Array.isArray(x.methods) || x.methods.length!==2 || x.methods.map(m=>m.id).sort().join()!==[...METHODS].sort().join()
      || !Array.isArray(x.results) || x.results.length!==50 || !integer(x.native_releases)
      || !nonnegative(x.gpu_wait_s) || !nonnegative(x.gpu_lease_s) || x.gpu_lease_s<=0 || x.controls_passed!==18
      || typeof x.conclusion!=='string' || typeof x.protocol!=='string')return false;
    for(const m of x.methods){
      if(m.attempts!==50 || !hash(m.checkpoint_sha256) || !['captures','releases','setup_rejections','released_misses','invalid_physics'].every(k=>integer(m[k]))
        || m.releases+m.setup_rejections!==50 || m.captures+m.released_misses+m.invalid_physics!==m.releases
        || !['mean','median','p90'].every(k=>nonnegative(m.decision_s?.[k])&&nonnegative(m.request_s?.[k])&&m.request_s[k]>=m.decision_s[k])
        || m.decision_s.p90<m.decision_s.median || m.request_s.p90<m.request_s.median)return false;
    }
    const ids=new Set(),coordinates=new Set(),paired={both:0,current_only:0,approach_only:0,neither:0};
    for(const r of x.results){
      if(typeof r.id!=='string' || ids.has(r.id) || !vector(r.bucket_xy_m) || coordinates.has(JSON.stringify(r.bucket_xy_m)))return false;
      ids.add(r.id);coordinates.add(JSON.stringify(r.bucket_xy_m));
      for(const method of METHODS){const a=r[method];if(!outcomes.includes(a?.outcome)||!nonnegative(a.decision_s)||!nonnegative(a.request_s)||a.request_s<a.decision_s)return false;}
      const old=r.current.outcome==='capture',changed=r.approach.outcome==='capture';paired[old&&changed?'both':old?'current_only':changed?'approach_only':'neither']++;
    }
    if(!Object.keys(paired).every(k=>x.paired?.[k]===paired[k]))return false;
    if(!x.methods.every(m=>[['captures','capture'],['released_misses','flight miss'],['setup_rejections','setup refused'],['invalid_physics','invalid physics']].every(([k,o])=>x.results.filter(r=>r[m.id].outcome===o).length===m[k])))return false;
    const stats=values=>{const sorted=[...values].sort((a,b)=>a-b);return {mean:values.reduce((a,b)=>a+b,0)/values.length,median:(sorted[24]+sorted[25])/2,p90:sorted[Math.ceil(.9*sorted.length)-1]};};
    for(const m of x.methods){for(const field of ['decision_s','request_s']){const expected=stats(x.results.map(r=>r[m.id][field]));if(!['mean','median','p90'].every(k=>Math.abs(m[field][k]-expected[k])<=1e-8))return false;}}
    return x.native_releases===18+x.methods.reduce((n,m)=>n+m.releases,0);
  }
  function render(root,raw){
    root.hidden=raw?.version!==VERSION;if(root.hidden)return;
    const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
    const doc=root.ownerDocument,find=k=>root.querySelector(`[data-approach-comparison="${k}"]`),complete=ready(raw);
    for(const k of ['outcomes','times','positions'])find(k).replaceChildren();
    for(const k of ['status','progress','paired','timing-note','gpu','conclusion','protocol','proof'])find(k).textContent='';
    const timestamp=Number.isFinite(raw.observed_at_unix)?new Date(raw.observed_at_unix*1000).toLocaleString():null;
    if(!complete){
      find('status').textContent=raw.status==='failed'?'Comparison stopped before an audited result.':raw.queue_expired===true?'GPU queue wait expired before simulation started; a retry is needed.':raw.phase==='waiting_for_4090'?'Last reported: waiting for the RTX 4090.':'Comparison in progress — final capture rates await the independent audit.';
      find('progress').textContent=raw.progress_text??'No final capture counts are published yet.';
      find('gpu').textContent=raw.phase==='waiting_for_4090'&&nonnegative(raw.gpu_wait_s)?`Cumulative GPU queue wait at the recorded update: ${(raw.gpu_wait_s/60).toFixed(1)} min. Existing workloads are not interrupted.`:'';
      find('proof').textContent=timestamp?`Status snapshot recorded ${timestamp}. This is the last reported state, not a live process check.`:'';
      return;
    }
    const element=(parent,tag,value)=>{const node=doc.createElement(tag);if(value!==undefined)node.textContent=String(value);parent.append(node);return node;};
    const table=(slot,headings,rows)=>{const tab=element(find(slot),'table'),head=element(element(tab,'thead'),'tr'),body=element(tab,'tbody');headings.forEach(t=>{element(head,'th',t).scope='col';});for(const row of rows){const tr=element(body,'tr');row.forEach((value,i)=>{const cell=element(tr,i?'td':'th',value);if(!i)cell.scope='row';});}};
    const ordered=METHODS.map(id=>raw.methods.find(m=>m.id===id)),fmt=n=>n.toFixed(2);
    find('status').textContent='50-position comparison complete · native outcomes independently checked';
    find('progress').textContent='Both planners were frozen before test drops. Each had one attempt at the same 50 new positions; setup refusals remain in the denominator.';
    table('outcomes',['Result','Current planner','Expanded search + approach check'],[
      ['Captured and retained',...ordered.map(m=>`${m.captures} / 50 (${(2*m.captures).toFixed(0)}%)`)],
      ['Released balls',...ordered.map(m=>m.releases)],['No checked setup',...ordered.map(m=>m.setup_rejections)],
      ['Released but missed',...ordered.map(m=>m.released_misses)],['Invalid physics',...ordered.map(m=>m.invalid_physics)],
    ]);
    find('paired').textContent=`Both captured ${raw.paired.both} positions. New method gained ${raw.paired.approach_only}, lost ${raw.paired.current_only}; neither captured ${raw.paired.neither}.`;
    table('times',['Planning time (seconds)','Current planner','Expanded search + approach check'],[
      ...[['mean','Mean'],['median','Median'],['p90','90th percentile']].map(([key,label])=>[`${label} decision`,...ordered.map(m=>fmt(m.decision_s[key]))]),
      ...[['mean','Mean'],['median','Median'],['p90','90th percentile']].map(([key,label])=>[`${label} full request`,...ordered.map(m=>fmt(m.request_s[key]))]),
    ]);
    find('timing-note').textContent=`Both use the same ${raw.planning_budget_s}-second decision deadline. Full request time includes worker initialization, protocol and shutdown overhead. Times cover all 50 requests per planner, including setup refusals; the nearest-rank 90th percentile is the 45th of 50 ordered times.`;
    find('gpu').textContent=`GPU queue wait: ${(raw.gpu_wait_s/60).toFixed(1)} min, separate from planning. Native execution lease: ${(raw.gpu_lease_s/60).toFixed(1)} min. ${raw.native_releases} native releases including all 18 passed controls; ${raw.checks_count.toLocaleString()} evidence checks.`;
    find('conclusion').textContent=raw.conclusion;
    find('protocol').textContent=raw.protocol;
    table('positions',['Bucket X, Y (mm)','Current outcome','New outcome','Decision seconds: current / new','Full request seconds: current / new'],raw.results.map(r=>[r.bucket_xy_m.map(n=>(n*1000).toFixed(1)).join(', '),r.current.outcome,r.approach.outcome,`${fmt(r.current.decision_s)} / ${fmt(r.approach.decision_s)}`,`${fmt(r.current.request_s)} / ${fmt(r.approach.request_s)}`]));
    find('proof').textContent=`Report ${raw.provenance.report_sha256}. Independent audit ${raw.provenance.audit_sha256}. Frozen contract ${raw.provenance.contract_sha256}. Evidence manifest ${raw.provenance.manifest_sha256}.`;
  }
  return {approachComparisonReady:ready,renderApproachComparison:render};
})();

// Preserve checked shots: additive read-only comparison display.
export const {PRESERVED_SHOT_VERSION, preservedDiagnosisReady, preservedDevelopmentReady, preservedFreshReady, preservedPaired, renderPreservedShot} = (() => {
// Read-only, independently audited sections. Native outcomes never initiate planning.
const PRESERVED_SHOT_VERSION = 'sircus-preserved-shot-display-v1';
const METHODS = ['current', 'preserved'];
const CASES = [1, 16, 28, 32, 33, 42, 43, 44, 46].map(n => `approach-comparison-test-${String(n).padStart(2, '0')}`);
const OUTCOMES = ['capture', 'flight miss', 'setup refused', 'invalid physics'];
const integer = n => Number.isInteger(n) && n >= 0;
const finite = n => Number.isFinite(n) && n >= 0;
const vector = v => Array.isArray(v) && v.length === 2 && v.every(Number.isFinite);
const hash = h => typeof h === 'string' && /^[a-f0-9]{64}$/.test(h);
const proof = (x, keys = ['audit_sha256', 'manifest_sha256']) => x?.audit_status === 'passed' && keys.every(k => hash(x.provenance?.[k]));
const knownCases = rows => Array.isArray(rows) && rows.length === 9 &&
  rows.every(r => vector(r.bucket_xy_m)) && rows.map(r => r.id).sort().join() === [...CASES].sort().join();

function preservedDiagnosisReady(x) {
  return proof(x) && integer(x.checks_count) && x.checks_count > 0 && knownCases(x.positions) && x.positions.every(r =>
    ['current_checks', 'current_admitted', 'expanded_checks', 'expanded_local_checks'].every(k => integer(r[k])) &&
    r.current_admitted > 0 && r.expanded_checks === 16 && r.expanded_local_checks <= 16 && finite(r.expanded_decision_s) && r.expanded_decision_s < 30 &&
    (r.current_geometry_rank === null || (integer(r.current_geometry_rank) && r.current_geometry_rank > 0)) &&
    Array.isArray(r.rejections) && r.rejections.length > 0 && r.rejections.every(v => typeof v.reason === 'string' && integer(v.count) && v.count > 0) &&
    r.rejections.reduce((s, v) => s + v.count, 0) === r.expanded_checks);
}

function preservedDevelopmentReady(x) {
  return x?.status === 'completed' && x.physics_substeps === 64 && proof(x) && knownCases(x.positions) &&
    integer(x.controls?.passed) && integer(x.controls?.total) && x.controls.total > 0 && x.controls.passed === x.controls.total &&
    x.positions.every(r => METHODS.every(id => {
      const m = r[id];
      return m && ['attempts', 'captures', 'releases'].every(k => integer(m[k])) && m.attempts === 3 &&
        m.captures <= m.releases && m.releases <= m.attempts;
    }) && r.current.attempts === r.preserved.attempts && integer(r.preserved.used_fallback) && r.preserved.used_fallback <= r.preserved.attempts);
}

function stats(values) {
  const ordered = [...values].sort((a, b) => a - b);
  return {mean: values.reduce((a, b) => a + b, 0) / 50, median: (ordered[24] + ordered[25]) / 2, p90: ordered[44]};
}

function preservedFreshReady(x) {
  if (x?.status !== 'completed' || !proof(x, ['report_sha256', 'audit_sha256', 'contract_sha256', 'manifest_sha256']) ||
      x.positions !== 50 || x.physics_substeps !== 64 || x.frozen_before_test !== true || x.attempts_per_position !== 1 ||
      !integer(x.checks_count) || x.checks_count < 1 || !Array.isArray(x.methods) || x.methods.length !== 2 ||
      x.methods.map(m => m.id).sort().join() !== [...METHODS].sort().join() || !Array.isArray(x.results) || x.results.length !== 50) return false;
  const ids = new Set(), coordinates = new Set();
  for (const r of x.results) {
    if (typeof r.id !== 'string' || ids.has(r.id) || !vector(r.bucket_xy_m) || coordinates.has(JSON.stringify(r.bucket_xy_m))) return false;
    ids.add(r.id); coordinates.add(JSON.stringify(r.bucket_xy_m));
    if (!METHODS.every(id => OUTCOMES.includes(r[id]?.outcome) && finite(r[id].request_s)) || typeof r.preserved.used_fallback !== 'boolean' ||
        (r.preserved.used_fallback && r.preserved.outcome === 'setup refused')) return false;
  }
  return x.methods.every(m => {
    if (m.attempts !== 50 || !['captures', 'releases', 'setup_rejections', 'released_misses', 'invalid_physics'].every(k => integer(m[k])) ||
        m.releases + m.setup_rejections !== 50 || m.captures + m.released_misses + m.invalid_physics !== m.releases) return false;
    const counts = [['captures', 'capture'], ['released_misses', 'flight miss'], ['setup_rejections', 'setup refused'], ['invalid_physics', 'invalid physics']];
    if (!counts.every(([k, o]) => x.results.filter(r => r[m.id].outcome === o).length === m[k])) return false;
    const expected = stats(x.results.map(r => r[m.id].request_s));
    return ['mean', 'median', 'p90'].every(k => finite(m.request_s?.[k]) && Math.abs(expected[k] - m.request_s[k]) <= 1e-8);
  });
}

function preservedPaired(rows) {
  const pair = {both: 0, current_only: 0, preserved_only: 0, neither: 0, fallback: 0};
  for (const r of rows) {
    const old = r.current.outcome === 'capture', now = r.preserved.outcome === 'capture';
    pair[old && now ? 'both' : old ? 'current_only' : now ? 'preserved_only' : 'neither']++;
    pair.fallback += Number(r.preserved.used_fallback);
  }
  return pair;
}

const REASONS = {
  proven_full_pose_wrist_reach_rejected: 'Wrist target beyond reach',
  finite_ik_unresolved: 'Joint solver found no solution within its search',
  action_bounds_or_minimum_distance_rejected: 'Shot outside declared bounds or minimum distance',
  strict_endpoint_clearance_or_pose_rejected: 'Endpoint clearance or pose check failed',
};
const cache = new WeakMap();
function renderPreservedShot(root, raw) {
  if (!root) return;
  root.hidden = raw?.version !== PRESERVED_SHOT_VERSION;
  if (root.hidden) return;
  const signature = JSON.stringify(raw);
  if (cache.get(root) === signature) return;
  cache.set(root, signature);
  const find = key => root.querySelector(`[data-preserved-shot="${key}"]`), doc = root.ownerDocument;
  for (const key of ['diagnosis', 'development', 'outcomes', 'times', 'positions']) find(key).replaceChildren();
  for (const key of ['status', 'progress', 'diagnosis-status', 'development-status', 'fresh-status', 'paired', 'timing-note', 'proof']) find(key).textContent = '';
  const element = (parent, tag, text) => {const node = doc.createElement(tag); if (text !== undefined) node.textContent = String(text); parent.append(node); return node;};
  const table = (slot, headings, rows) => {
    const tab = element(find(slot), 'table'), head = element(element(tab, 'thead'), 'tr'), body = element(tab, 'tbody');
    headings.forEach(h => {element(head, 'th', h).scope = 'col';});
    rows.forEach(row => {const tr = element(body, 'tr'); row.forEach((v, i) => {const cell = element(tr, i ? 'td' : 'th', v); if (!i) cell.scope = 'row';});});
  };
  const xy = r => r.bucket_xy_m.map(n => (n * 1000).toFixed(1)).join(', ');
  const short = id => id.slice(-2);
  const proofs = [];
  const unavailable = x => x?.status === 'failed' ? 'Stopped before an audited result.' : 'Final results await completed simulation and independent audit.';
  find('status').textContent = raw.status === 'failed' ? 'Last reported: study stopped.' : raw.phase === 'waiting_for_4090' ? 'Last reported: waiting for the RTX 4090.' : 'Preserve a checked shot before trying alternatives.';
  find('progress').textContent = typeof raw.progress_text === 'string' ? raw.progress_text : 'Historical diagnosis, repeated checks and fresh-position evaluation are reported separately below.';

  if (preservedDiagnosisReady(raw.diagnosis)) {
    const d = raw.diagnosis;
    const locals = d.positions.reduce((n, r) => n + r.expanded_local_checks, 0);
    find('diagnosis-status').textContent = `The expanded search checked 16 candidates at each of these nine positions and rejected them all. ${locals} of 144 checks were new local variations. The current planner had a checked setup at every position. These declines exhausted the candidate limit, not the time limit.`;
    table('diagnosis', ['Case · bucket X, Y (mm)', 'Current: checked / admitted', 'Expanded: local / checked', 'Why expanded stopped', 'Current selected shot in expanded order'], d.positions.map(r => [
      `${short(r.id)} · ${xy(r)}`, `${r.current_checks} / ${r.current_admitted}`, `${r.expanded_local_checks} / ${r.expanded_checks}`,
      r.rejections.map(v => `${v.count} × ${REASONS[v.reason] || v.reason}`).join('; '), r.current_geometry_rank === null ? 'Not in menu' : `Rank ${r.current_geometry_rank} (only 16 checked)`,
    ]));
    proofs.push(`Diagnosis audit ${d.provenance.audit_sha256}; evidence ${d.provenance.manifest_sha256}.`);
  } else find('diagnosis-status').textContent = 'Historical diagnosis is not yet independently verified for display.';

  if (preservedDevelopmentReady(raw.development)) {
    const d = raw.development;
    find('development-status').textContent = `Matched repeats at the nine known problem positions. ${d.controls.passed}/${d.controls.total} controls passed. These are development checks, not new-position generalization.`;
    table('development', ['Case · bucket X, Y (mm)', 'Current captures / attempts', 'Expanded + fallback captures / attempts', 'Current / preserved releases', 'Preserved current-shot uses'], d.positions.map(r => [
      `${short(r.id)} · ${xy(r)}`, `${r.current.captures} / ${r.current.attempts}`, `${r.preserved.captures} / ${r.preserved.attempts}`,
      `${r.current.releases} / ${r.preserved.releases}`, r.preserved.used_fallback,
    ]));
    proofs.push(`Development audit ${d.provenance.audit_sha256}; evidence ${d.provenance.manifest_sha256}.`);
  } else find('development-status').textContent = unavailable(raw.development);

  if (preservedFreshReady(raw.fresh)) {
    const f = raw.fresh, methods = METHODS.map(id => f.methods.find(m => m.id === id)), pair = preservedPaired(f.results);
    find('fresh-status').textContent = '50 fresh positions complete. Both methods were frozen before testing; each gets at most one drop per position. Setup refusals remain in the denominator.';
    table('outcomes', ['Result', 'Current planner', 'Expanded search + fallback'], [
      ['Captured and retained', ...methods.map(m => `${m.captures} / 50 (${2 * m.captures}%)`)],
      ['Released balls', ...methods.map(m => m.releases)], ['No checked setup', ...methods.map(m => m.setup_rejections)],
      ['Released but missed', ...methods.map(m => m.released_misses)], ['Invalid physics', ...methods.map(m => m.invalid_physics)],
    ]);
    find('paired').textContent = `Both captured ${pair.both} positions. Expanded search with fallback gained ${pair.preserved_only}, lost ${pair.current_only}; neither captured ${pair.neither}. The current checked shot was retained at ${pair.fallback}/50 positions.`;
    table('times', ['Full planning request (seconds)', 'Current planner', 'Expanded search + fallback'], [['mean', 'Mean'], ['median', 'Median'], ['p90', '90th percentile']].map(([key, label]) => [label, ...methods.map(m => m.request_s[key].toFixed(2))]));
    find('timing-note').textContent = 'The combined method uses two concurrent CPU planning lanes, each with a 30-second decision allowance; current alone uses one. This is not an equal-CPU-cost comparison. Current timings come from its shared lane in this paired experiment. Measured full request wall time includes initialization; the combined method waits for both searches. GPU queue wait and native drop execution are separate.';
    table('positions', ['Bucket X, Y (mm)', 'Current outcome', 'Expanded + fallback outcome', 'Current shot retained?', 'Full request seconds: current / preserved'], f.results.map(r => [
      xy(r), r.current.outcome, r.preserved.outcome, r.preserved.used_fallback ? 'Yes' : 'No', `${r.current.request_s.toFixed(2)} / ${r.preserved.request_s.toFixed(2)}`,
    ]));
    proofs.push(`Fresh report ${f.provenance.report_sha256}; audit ${f.provenance.audit_sha256}; frozen contract ${f.provenance.contract_sha256}; evidence ${f.provenance.manifest_sha256}.`);
  } else find('fresh-status').textContent = unavailable(raw.fresh);
  if (Number.isFinite(raw.observed_at_unix)) proofs.push(`Status snapshot recorded ${new Date(raw.observed_at_unix * 1000).toLocaleString()}; this is not a live process check.`);
  find('proof').textContent = proofs.join(' ');
}

return {PRESERVED_SHOT_VERSION, preservedDiagnosisReady, preservedDevelopmentReady, preservedFreshReady, preservedPaired, renderPreservedShot};
})();

// Post-IK capture ranking: read-only display, independent audit required.
export const {POSTIK_RANKER_VERSION, postikRankerReady, postikRankerPaired, renderPostikRanker} = (() => {
const POSTIK_RANKER_VERSION = 'sircus-postik-capture-ranker-display-v1';
const METHODS = ['current', 'postik'], OUTCOMES = ['capture', 'flight miss', 'setup refused', 'invalid physics'];
const nonnegative = n => Number.isFinite(n) && n >= 0;
const integer = n => Number.isInteger(n) && n >= 0;
const stats = values => {const sorted = [...values].sort((a,b)=>a-b);return {mean:values.reduce((a,b)=>a+b,0)/50,median:(sorted[24]+sorted[25])/2,p90:sorted[44]};};
function postikRankerReady(x) {
  if (x?.version !== POSTIK_RANKER_VERSION || x.status !== 'completed' || x.audit_status !== 'passed' || x.positions !== 50 ||
      x.physics_substeps !== 64 || x.frozen_before_test !== true || x.attempts_per_position !== 1 || x.same_candidate_pool !== true || x.extra_setup_checks !== 0 ||
      !integer(x.checks_count) || x.checks_count < 1 || x.controls?.passed !== 18 || x.controls?.total !== 18 ||
      !['report_sha256','audit_sha256','contract_sha256','manifest_sha256'].every(k=>/^[a-f0-9]{64}$/.test(x.provenance?.[k] || '')) ||
      !Array.isArray(x.methods) || x.methods.length !== 2 || x.methods.map(m=>m.id).sort().join() !== [...METHODS].sort().join() ||
      !Array.isArray(x.results) || x.results.length !== 50) return false;
  const ids = new Set(), points = new Set();
  for (const r of x.results) {
    if (typeof r.id !== 'string' || ids.has(r.id) || !Array.isArray(r.bucket_xy_m) || r.bucket_xy_m.length !== 2 || !r.bucket_xy_m.every(Number.isFinite) ||
        points.has(JSON.stringify(r.bucket_xy_m)) || !integer(r.candidate_count) || typeof r.changed_choice !== 'boolean' ||
        (r.changed_choice && r.candidate_count < 2) || !nonnegative(r.shared_request_s) || !nonnegative(r.rerank_s) ||
        !METHODS.every(m=>OUTCOMES.includes(r[m]?.outcome) && (r[m].outcome === 'setup refused') === (r.candidate_count === 0))) return false;
    ids.add(r.id);points.add(JSON.stringify(r.bucket_xy_m));
  }
  if (!x.methods.every(m=>m.attempts===50 && ['captures','releases','setup_rejections','released_misses','invalid_physics'].every(k=>integer(m[k])) &&
      m.releases + m.setup_rejections===50 && m.captures+m.released_misses+m.invalid_physics===m.releases &&
      [['captures','capture'],['released_misses','flight miss'],['setup_rejections','setup refused'],['invalid_physics','invalid physics']].every(([key,value])=>x.results.filter(r=>r[m.id].outcome===value).length===m[key]))) return false;
  return [['shared_current_request_s','shared_request_s'],['rerank_s','rerank_s']].every(([key,field])=>{
    const expected=stats(x.results.map(r=>r[field]));
    return ['mean','median','p90'].every(s=>nonnegative(x.timing?.[key]?.[s]) && Math.abs(x.timing[key][s]-expected[s])<1e-8);
  });
}
function postikRankerPaired(rows) {
  const result={both:0,current_only:0,postik_only:0,neither:0};
  for(const row of rows){const a=row.current.outcome==='capture',b=row.postik.outcome==='capture';result[a&&b?'both':a?'current_only':b?'postik_only':'neither']++;}
  return result;
}
const cache=new WeakMap();
function renderPostikRanker(root,raw) {
  if(!root)return;
  root.hidden=raw?.version!==POSTIK_RANKER_VERSION;
  if(root.hidden)return;
  const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
  const find=key=>root.querySelector(`[data-postik-ranker="${key}"]`),doc=root.ownerDocument;
  for(const key of ['outcomes','times','positions'])find(key).replaceChildren();
  for(const key of ['status','progress','training','paired','candidates','timing-note','proof'])find(key).textContent='';
  find('status').textContent=raw.status==='failed'?'Study stopped; no audited comparison available.':raw.phase==='waiting_for_4090'?'Last reported: waiting for the RTX 4090.':'Preparing a comparison on 50 fresh bucket positions.';
  find('progress').textContent=typeof raw.progress_text==='string'?raw.progress_text:'Final results await completed simulation, control checks and independent audit.';
  if(!postikRankerReady(raw)){find('proof').textContent='Audit pending: final capture totals and timing comparisons are withheld.';return;}
  const element=(parent,tag,text)=>{const node=doc.createElement(tag);if(text!==undefined)node.textContent=String(text);parent.append(node);return node;};
  const table=(slot,headers,rows)=>{const tab=element(find(slot),'table'),head=element(element(tab,'thead'),'tr'),body=element(tab,'tbody');headers.forEach(h=>{element(head,'th',h).scope='col';});rows.forEach(row=>{const tr=element(body,'tr');row.forEach((value,i)=>{const cell=element(tr,i?'td':'th',value);if(!i)cell.scope='row';});});};
  const methods=METHODS.map(id=>raw.methods.find(m=>m.id===id)),pair=postikRankerPaired(raw.results);
  find('status').textContent='50 fresh positions complete · one drop per method per position · independent audit passed';
  table('outcomes',['Result','Current choice','Learned choice after arm checks'],[
    ['Captured for one second',...methods.map(m=>`${m.captures} / 50 (${2*m.captures}%)`)],
    ['Released balls',...methods.map(m=>m.releases)],['No checked setup',...methods.map(m=>m.setup_rejections)],
    ['Released but missed',...methods.map(m=>m.released_misses)],['Invalid physics',...methods.map(m=>m.invalid_physics)],
  ]);
  find('paired').textContent=`Both choices captured ${pair.both} positions. Learned ranking gained ${pair.postik_only}, lost ${pair.current_only}; neither captured ${pair.neither}. Setup refusals remain in the denominator.`;
  const counts=raw.results.map(r=>r.candidate_count),choices=raw.results.filter(r=>r.changed_choice).length,multiple=counts.filter(n=>n>1).length;
  find('candidates').textContent=`The shared pool held ${counts.reduce((a,b)=>a+b,0)} checked candidates across 50 positions (${Math.min(...counts)}–${Math.max(...counts)} per position). ${multiple}/50 positions offered more than one choice; the learned model changed ${choices}/50 choices. It cannot improve an empty or single-candidate pool by reranking.`;
  table('times',['Timing (seconds)','Shared current preparation','Added learned reranking'],['mean','median','p90'].map(k=>[k==='p90'?'90th percentile':k==='mean'?'Mean':'Median',raw.timing.shared_current_request_s[k].toFixed(3),raw.timing.rerank_s[k].toFixed(3)]));
  find('timing-note').textContent='Both methods use one shared preparation and the same checked candidate pool. Reranking adds the measured overhead shown here; these are not independent end-to-end planning latency measurements. Native drops and GPU queue wait are separate.';
  const t=raw.training;
  if(integer(t?.splits?.train?.rows)&&integer(t?.splits?.validation?.rows))find('training').textContent=`Training used ${t.splits.train.rows.toLocaleString()} distinct settings at ${t.splits.train.positions} bucket positions; validation used ${t.splits.validation.rows.toLocaleString()} settings at ${t.splits.validation.positions} separate positions. Repeated valid drops form a capture fraction for each setting. These 50 test positions were excluded from fitting.`;
  table('positions',['Bucket X, Y (mm)','Current choice','Learned choice','Checked candidates','Choice changed?','Reranking (s)'],raw.results.map(r=>[r.bucket_xy_m.map(n=>(n*1000).toFixed(1)).join(', '),r.current.outcome,r.postik.outcome,r.candidate_count,r.changed_choice?'Yes':'No',r.rerank_s.toFixed(3)]));
  find('proof').textContent=`18/18 matched controls passed. Audit ${raw.provenance.audit_sha256}; report ${raw.provenance.report_sha256}; contract ${raw.provenance.contract_sha256}; evidence ${raw.provenance.manifest_sha256}.`+(Number.isFinite(raw.observed_at_unix)?` Snapshot ${new Date(raw.observed_at_unix*1000).toLocaleString()}; not a live process check.`:'');
}
return {POSTIK_RANKER_VERSION,postikRankerReady,postikRankerPaired,renderPostikRanker};
})();

// Saved checked alternatives: read-only development outcomes, never planner control.
export const {CHECKED_ALTERNATIVES_VERSION, checkedAlternativesReady, renderCheckedAlternatives} = (() => {
const CHECKED_ALTERNATIVES_VERSION='sircus-checked-alternatives-display-v1';
const integer=n=>Number.isInteger(n)&&n>=0;
const fields=['candidate_count','capturing_settings','confirmed_settings','releases','captures','invalid_physics'];
const diagnoses={selection_opportunity:'A different saved shot captured',repeatability_issue:'An original choice captured on replay',new_configurations_needed:'No saved shot captured; search new settings'};
function checkedAlternativesReady(x){
  if(x?.version!==CHECKED_ALTERNATIVES_VERSION||x.status!=='completed'||x.audit_status!=='passed'||x.cohort!=='development'||x.physics_substeps!==64||x.repeats_per_candidate!==3||x.frozen_before_test!==true||x.live_default_changed!==false||!integer(x.checks_count)||x.checks_count<1||x.controls?.passed!==18||x.controls?.total!==18||!['report_sha256','audit_sha256','contract_sha256','manifest_sha256'].every(k=>/^[a-f0-9]{64}$/.test(x.provenance?.[k]||''))||!Array.isArray(x.results)||x.results.length!==6)return false;
  const ids=new Set(),points=new Set(),totals={positions:6,candidates:0,capturing_settings:0,confirmed_settings:0,releases:0,captures:0,invalid_physics:0,positions_with_capture:0,positions_with_confirmed_capture:0};
  for(const r of x.results){
    if(typeof r.id!=='string'||ids.has(r.id)||!Array.isArray(r.bucket_xy_m)||r.bucket_xy_m.length!==2||!r.bucket_xy_m.every(Number.isFinite)||points.has(JSON.stringify(r.bucket_xy_m))||!fields.every(k=>integer(r[k]))||r.candidate_count<1||!Array.isArray(r.candidates)||r.candidates.length!==r.candidate_count)return false;
    ids.add(r.id);points.add(JSON.stringify(r.bucket_xy_m));
    const candidateIds=new Set(),physical=new Set();
    let captures=0,invalid=0,any=0,confirmed=0,otherCaptures=0;
    for(const c of r.candidates){
      if(typeof c.candidate_id!=='string'||candidateIds.has(c.candidate_id)||!integer(c.candidate_index)||!(/^[a-f0-9]{64}$/).test(c.physical_request_sha256||'')||physical.has(c.physical_request_sha256)||c.repeats!==3||!integer(c.captures)||!integer(c.invalid_physics)||c.captures+c.invalid_physics>3||!Array.isArray(c.outcomes)||c.outcomes.length!==3||!c.outcomes.every(b=>typeof b==='boolean')||c.outcomes.filter(Boolean).length!==c.captures||!Array.isArray(c.selected_by)||c.selected_by.some(v=>!['current','postik'].includes(v))||new Set(c.selected_by).size!==c.selected_by.length)return false;
      candidateIds.add(c.candidate_id);physical.add(c.physical_request_sha256);
      captures+=c.captures;invalid+=c.invalid_physics;any+=c.captures>0?1:0;confirmed+=c.captures===3?1:0;
      if(c.captures&&c.selected_by.length===0)otherCaptures++;
    }
    const diagnosis=otherCaptures?'selection_opportunity':any?'repeatability_issue':'new_configurations_needed';
    if(r.captures!==captures||r.invalid_physics!==invalid||r.capturing_settings!==any||r.confirmed_settings!==confirmed||r.releases!==r.candidate_count*3||r.diagnosis!==diagnosis)return false;
    totals.candidates+=r.candidate_count;for(const k of ['capturing_settings','confirmed_settings','releases','captures','invalid_physics'])totals[k]+=r[k];
    totals.positions_with_capture+=any>0?1:0;totals.positions_with_confirmed_capture+=confirmed>0?1:0;
  }
  return totals.candidates===39&&totals.releases===117&&Object.entries(totals).every(([k,v])=>x.totals?.[k]===v)&&x.native_releases===135;
}
const cache=new WeakMap();
function renderCheckedAlternatives(root,raw){
  if(!root)return;root.hidden=raw?.version!==CHECKED_ALTERNATIVES_VERSION;if(root.hidden)return;
  const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
  const find=k=>root.querySelector(`[data-checked-alternatives="${k}"]`),doc=root.ownerDocument;
  for(const k of ['positions','candidates'])find(k).replaceChildren();
  for(const k of ['status','progress','summary','interpretation','proof'])find(k).textContent='';
  find('status').textContent=raw.status==='failed'?'Study stopped; audited results unavailable.':raw.phase==='waiting_for_4090'?'Last reported: waiting for the RTX 4090.':'Testing all saved shots at the six shared misses.';
  find('progress').textContent=typeof raw.progress_text==='string'?raw.progress_text:'Final results await all repeats, controls and independent audit.';
  if(!checkedAlternativesReady(raw)){find('proof').textContent='Audit pending: final capture totals and conclusions are withheld.';return;}
  const element=(parent,tag,text)=>{const node=doc.createElement(tag);if(text!==undefined)node.textContent=String(text);parent.append(node);return node;};
  const table=(slot,headers,rows)=>{const tab=element(find(slot),'table'),head=element(element(tab,'thead'),'tr'),body=element(tab,'tbody');headers.forEach(h=>{element(head,'th',h).scope='col';});rows.forEach(row=>{const tr=element(body,'tr');row.forEach((value,i)=>{const cell=element(tr,i?'td':'th',value);if(!i)cell.scope='row';});});};
  find('status').textContent='Six known misses complete · 39 saved settings × 3 repeats · independent audit passed';
  const t=raw.totals;
  find('summary').textContent=`${t.positions_with_capture}/6 positions had a saved shot that captured at least once; ${t.positions_with_confirmed_capture}/6 had a setting that captured all three repeats. ${t.capturing_settings}/39 settings captured at least once, with ${t.captures}/117 evaluation drops retained for one second. ${t.invalid_physics} evaluation drops had invalid physics.`;
  table('positions',['Bucket X, Y (mm)','Saved settings','Captured ≥1/3','Captured 3/3','All drops captured','What this tells us'],raw.results.map(r=>[r.bucket_xy_m.map(n=>(n*1000).toFixed(1)).join(', '),r.candidate_count,r.capturing_settings,r.confirmed_settings,`${r.captures}/${r.releases}`,diagnoses[r.diagnosis]]));
  find('interpretation').textContent='An unselected shot that captures is an opportunity to improve selection. If only an original choice captures now, investigate repeatability. If every saved setting misses, this pool needs new configurations; it does not prove that the bucket position is impossible. Three successful repeats are evidence at this setup, not a general reliability guarantee.';
  table('candidates',['Position / shot','Earlier choice','Captured repeats','Invalid physics'],raw.results.flatMap(r=>r.candidates.map(c=>[`${r.id} / ${c.candidate_index+1}`,c.selected_by.length?c.selected_by.map(m=>m==='current'?'Current':'Learned').join(' + '):'Not selected',`${c.captures}/3`,c.invalid_physics])));
  find('proof').textContent=`18/18 matched controls passed; 135 total native releases. Audit ${raw.provenance.audit_sha256}; report ${raw.provenance.report_sha256}; contract ${raw.provenance.contract_sha256}; evidence ${raw.provenance.manifest_sha256}.`+(Number.isFinite(raw.observed_at_unix)?` Snapshot ${new Date(raw.observed_at_unix*1000).toLocaleString()}; not a live process check.`:'');
}
return {CHECKED_ALTERNATIVES_VERSION,checkedAlternativesReady,renderCheckedAlternatives};
})();

// Nearby four-position search: read-only evidence; no planner changes.
export const {NEARBY_FOUR_VERSION, nearbyFourReady, renderNearbyFour} = (() => {
const NEARBY_FOUR_VERSION='sircus-nearby-four-display-v1';
const integer=x=>Number.isInteger(x)&&x>=0;
function nearbyFourReady(x){
  if(x?.version!==NEARBY_FOUR_VERSION||x.status!=='completed'||x.audit_status!=='passed'||x.cohort!=='development'||x.physics_substeps!==64||x.repeats_per_capture!==3||x.live_default_changed!==false||x.training_performed!==false||!integer(x.checks_count)||x.checks_count<1||x.controls?.passed!==18||x.controls?.total!==18||x.preservation?.settings!==3||x.preservation?.completed!==9||!integer(x.preservation?.captures)||x.preservation.captures>9||!['report_sha256','audit_sha256','contract_sha256','manifest_sha256'].every(k=>/^[a-f0-9]{64}$/.test(x.provenance?.[k]||''))||!Array.isArray(x.results)||x.results.length!==4)return false;
  const expected=['17','32','34','49'].map(i=>'postik-test-'+i), t={positions:4,settings_tested:0,initial_captures:0,confirmed_settings:0,recovered_positions:0,diagnostic_releases:0};
  for(const [i,r] of x.results.entries()){
    if(r.id!==expected[i]||!Array.isArray(r.bucket_xy_m)||r.bucket_xy_m.length!==2||!r.bucket_xy_m.every(Number.isFinite)||!['proposed','checked','admitted','selected','confirmed_settings'].every(k=>integer(r[k]))||r.selected>20||!Array.isArray(r.settings))return false;
    for(const key of ['original','search','repeat']){const g=r.results?.[key];if(!g||!['requested','completed','released','captures'].every(k=>integer(g[k]))||g.requested!==g.completed||g.completed!==g.released||g.captures>g.released)return false;t.diagnostic_releases+=g.released;}
    if(r.results.original.completed!==3||r.results.search.completed!==r.selected||r.results.repeat.completed!==3*r.results.search.captures||r.settings.length!==r.results.search.captures)return false;
    let confirmed=0,captures=0;const ids=new Set();
    for(const s of r.settings){if(typeof s.candidate_id!=='string'||ids.has(s.candidate_id)||!Array.isArray(s.values)||s.values.length!==5||!s.values.every(Number.isFinite)||s.repeat_completed!==3||!integer(s.repeat_captures)||s.repeat_captures>3||!Number.isFinite(s.source_distance_m)||s.source_distance_m<0)return false;ids.add(s.candidate_id);captures+=s.repeat_captures;confirmed+=s.repeat_captures===3?1:0;}
    if(confirmed!==r.confirmed_settings||captures!==r.results.repeat.captures)return false;
    t.settings_tested+=r.selected;t.initial_captures+=r.results.search.captures;t.confirmed_settings+=confirmed;t.recovered_positions+=confirmed>0?1:0;
  }
  return Object.entries(t).every(([k,v])=>x.totals?.[k]===v)&&x.native_releases===t.diagnostic_releases+27&&x.native_releases<=359;
}
const cache=new WeakMap();
function renderNearbyFour(root,raw){
  if(!root)return;root.hidden=raw?.version!==NEARBY_FOUR_VERSION;if(root.hidden)return;
  const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
  const find=k=>root.querySelector(`[data-nearby-four="${k}"]`),doc=root.ownerDocument;
  for(const k of ['positions','settings'])find(k).replaceChildren();
  for(const k of ['status','summary','proof'])find(k).textContent='';
  if(!nearbyFourReady(raw)){find('status').textContent='Search results await completed repeats and independent audit.';return;}
  const add=(parent,tag,text)=>{const n=doc.createElement(tag);if(text!==undefined)n.textContent=String(text);parent.append(n);return n;};
  const table=(slot,headers,rows)=>{const tab=add(find(slot),'table'),head=add(add(tab,'thead'),'tr'),body=add(tab,'tbody');headers.forEach(h=>{add(head,'th',h).scope='col';});rows.forEach(row=>{const tr=add(body,'tr');row.forEach((v,i)=>{const cell=add(tr,i?'td':'th',v);if(!i)cell.scope='row';});});};
  const t=raw.totals;
  find('status').textContent='Four-position search complete · 64 substeps · independent audit passed';
  find('summary').textContent=`${t.settings_tested} new settings tested; ${t.initial_captures} captured on the first search drop. ${t.confirmed_settings} settings then captured all three fresh repeats, covering ${t.recovered_positions}/4 positions. Previously successful settings: ${raw.preservation.captures}/9 preservation drops captured. This is targeted search, not a new policy score.`;
  table('positions',['Bucket X, Y (mm)','Arm checks','Admitted setups','New settings dropped','Initial captures','Settings repeated 3/3','Repeat captures'],raw.results.map(r=>[r.bucket_xy_m.map(v=>(v*1000).toFixed(1)).join(', '),r.checked,r.admitted,r.selected,r.results.search.captures,r.confirmed_settings,`${r.results.repeat.captures}/${r.results.repeat.completed}`]));
  table('settings',['Bucket X, Y (mm) / setting','Board X, Y (mm)','Board height (mm)','Tilt (°)','Drop gap (mm)','Source distance (mm)','Fresh repeats'],raw.results.flatMap(r=>r.settings.map((s,i)=>[`${r.bucket_xy_m.map(v=>(v*1000).toFixed(1)).join(', ')} / ${i+1}`,s.values.slice(0,2).map(v=>(v*1000).toFixed(1)).join(', '),(s.values[2]*1000).toFixed(1),s.values[3].toFixed(1),(s.values[4]*1000).toFixed(1),(s.source_distance_m*1000).toFixed(1),`${s.repeat_captures}/3`])));
  if(t.initial_captures===0)find('settings').textContent='No new setting captured in this bounded search. This does not prove the targets impossible.';
  find('proof').textContent=`${raw.native_releases} native releases including 18/18 passed controls and 9 preservation drops. ${raw.checks_count} independent checks passed. Audit ${raw.provenance.audit_sha256}; report ${raw.provenance.report_sha256}.`;
}
return {NEARBY_FOUR_VERSION,nearbyFourReady,renderNearbyFour};
})();

// Remaining two-position search: read-only evidence; no planner changes.
export const {REMAINING_TWO_VERSION, remainingTwoReady, renderRemainingTwo} = (() => {
const REMAINING_TWO_VERSION='sircus-remaining-two-display-v1';
const integer=x=>Number.isInteger(x)&&x>=0;
function remainingTwoReady(x){
  if(x?.version!==REMAINING_TWO_VERSION||x.status!=='completed'||x.audit_status!=='passed'||x.cohort!=='development'||x.physics_substeps!==64||x.repeats_per_capture!==3||x.live_default_changed!==false||x.training_performed!==false||!integer(x.checks_count)||x.checks_count<1||x.controls?.passed!==18||x.controls?.total!==18||x.preservation?.settings!==15||x.preservation?.completed!==45||!integer(x.preservation?.captures)||x.preservation.captures>45||!['report_sha256','audit_sha256','contract_sha256','manifest_sha256'].every(k=>/^[a-f0-9]{64}$/.test(x.provenance?.[k]||''))||!Array.isArray(x.results)||x.results.length!==2)return false;
  const expected=['32','34'].map(i=>'postik-test-'+i), t={positions:2,settings_tested:0,initial_captures:0,search_invalid_physics:0,confirmed_settings:0,recovered_positions:0,diagnostic_releases:0};
  for(const [i,r] of x.results.entries()){
    if(r.id!==expected[i]||!Array.isArray(r.bucket_xy_m)||r.bucket_xy_m.length!==2||!r.bucket_xy_m.every(Number.isFinite)||!['proposed','checked','admitted','selected','confirmed_settings'].every(k=>integer(r[k]))||r.selected>32||r.checked>160||r.selected>r.admitted||!Array.isArray(r.settings))return false;
    for(const key of ['original','search','repeat']){const g=r.results?.[key];if(!g||!['requested','completed','released','captures','invalid_physics'].every(k=>integer(g[k]))||g.requested!==g.completed||g.completed!==g.released||g.captures+g.invalid_physics>g.released)return false;t.diagnostic_releases+=g.released;}
    if(r.results.original.completed!==3||r.results.search.completed!==r.selected||r.results.repeat.completed!==3*r.results.search.captures||r.settings.length!==r.results.search.captures)return false;
    let confirmed=0,captures=0;const ids=new Set();
    for(const s of r.settings){if(typeof s.candidate_id!=='string'||ids.has(s.candidate_id)||!Array.isArray(s.values)||s.values.length!==5||!s.values.every(Number.isFinite)||s.repeat_completed!==3||!integer(s.repeat_captures)||s.repeat_captures>3||!Number.isFinite(s.source_distance_m)||s.source_distance_m<0||!['near_miss','board_placement'].includes(s.search_family)||!Number.isFinite(s.board_heading_offset_deg))return false;ids.add(s.candidate_id);captures+=s.repeat_captures;confirmed+=s.repeat_captures===3?1:0;}
    if(confirmed!==r.confirmed_settings||captures!==r.results.repeat.captures)return false;
    const families=['near_miss','board_placement'];
    if(!r.search_families||Object.keys(r.search_families).length!==2||!families.every(f=>['settings_tested','initial_captures','confirmed_settings'].every(k=>integer(r.search_families[f]?.[k]))&&r.search_families[f].initial_captures<=r.search_families[f].settings_tested&&r.search_families[f].initial_captures===r.settings.filter(s=>s.search_family===f).length&&r.search_families[f].confirmed_settings===r.settings.filter(s=>s.search_family===f&&s.repeat_captures===3).length))return false;
    if(families.reduce((n,f)=>n+r.search_families[f].settings_tested,0)!==r.selected||families.reduce((n,f)=>n+r.search_families[f].initial_captures,0)!==r.results.search.captures)return false;
    t.settings_tested+=r.selected;t.initial_captures+=r.results.search.captures;t.search_invalid_physics+=r.results.search.invalid_physics;t.confirmed_settings+=confirmed;t.recovered_positions+=confirmed>0?1:0;
  }
  return Object.entries(t).every(([k,v])=>x.totals?.[k]===v)&&x.native_releases===t.diagnostic_releases+63&&x.native_releases<=325;
}
const cache=new WeakMap();
function renderRemainingTwo(root,raw){
  if(!root)return;root.hidden=raw?.version!==REMAINING_TWO_VERSION;if(root.hidden)return;
  const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
  const find=k=>root.querySelector(`[data-remaining-two="${k}"]`),doc=root.ownerDocument;
  for(const k of ['positions','families','settings'])find(k).replaceChildren();
  for(const k of ['status','summary','proof'])find(k).textContent='';
  if(!remainingTwoReady(raw)){find('status').textContent='Search results await completed repeats and independent audit.';return;}
  const add=(parent,tag,text)=>{const n=doc.createElement(tag);if(text!==undefined)n.textContent=String(text);parent.append(n);return n;};
  const table=(slot,headers,rows)=>{const tab=add(find(slot),'table'),head=add(add(tab,'thead'),'tr'),body=add(tab,'tbody');headers.forEach(h=>{add(head,'th',h).scope='col';});rows.forEach(row=>{const tr=add(body,'tr');row.forEach((v,i)=>{const cell=add(tr,i?'td':'th',v);if(!i)cell.scope='row';});});};
  const t=raw.totals;
  find('status').textContent='Two-position search complete · 64 substeps · independent audit passed';
  find('summary').textContent=`${t.settings_tested} new settings tested; ${t.initial_captures} captured on the first search drop. ${t.confirmed_settings} settings then captured all three fresh repeats, covering ${t.recovered_positions}/2 positions. Previously successful settings: ${raw.preservation.captures}/45 preservation drops captured. Search invalid-physics drops: ${t.search_invalid_physics}; these remain in the attempted-drop count as noncaptures and do not establish a valid flight miss. This is targeted search, not a new policy score.`;
  table('positions',['Bucket X, Y (mm)','Arm checks','Admitted setups','New settings dropped','Initial captures','Search invalid physics','Settings repeated 3/3','Repeat captures'],raw.results.map(r=>[r.bucket_xy_m.map(v=>(v*1000).toFixed(1)).join(', '),r.checked,r.admitted,r.selected,r.results.search.captures,r.results.search.invalid_physics,r.confirmed_settings,`${r.results.repeat.captures}/${r.results.repeat.completed}`]));
  table('families',['Bucket X, Y (mm)','Change family','New drops','Initial captures','Settings repeated 3/3'],raw.results.flatMap(r=>['near_miss','board_placement'].map(f=>[r.bucket_xy_m.map(v=>(v*1000).toFixed(1)).join(', '),f==='near_miss'?'Adjust a close miss':'Change board placement',r.search_families[f].settings_tested,r.search_families[f].initial_captures,r.search_families[f].confirmed_settings])));
  table('settings',['Bucket X, Y (mm) / setting','Change family','Board X, Y (mm)','Board height (mm)','Tilt (°)','Heading offset (°)','Drop gap (mm)','Source distance (mm)','Fresh repeats'],raw.results.flatMap(r=>r.settings.map((s,i)=>[`${r.bucket_xy_m.map(v=>(v*1000).toFixed(1)).join(', ')} / ${i+1}`,s.search_family==='near_miss'?'Adjust a close miss':'Change board placement',s.values.slice(0,2).map(v=>(v*1000).toFixed(1)).join(', '),(s.values[2]*1000).toFixed(1),s.values[3].toFixed(1),s.board_heading_offset_deg.toFixed(1),(s.values[4]*1000).toFixed(1),(s.source_distance_m*1000).toFixed(1),`${s.repeat_captures}/3`])));
  if(t.initial_captures===0)find('settings').textContent='No new setting captured in this bounded search. This does not prove the targets impossible.';
  find('proof').textContent=`${raw.native_releases} native releases including 18/18 passed controls and 45 preservation drops. ${raw.checks_count} independent checks passed. Audit ${raw.provenance.audit_sha256}; report ${raw.provenance.report_sha256}.`;
}
return {REMAINING_TWO_VERSION,remainingTwoReady,renderRemainingTwo};
})();

// Placement and aiming search: read-only evidence; no planner changes.
export const {PLACEMENT_AIM_VERSION, placementAimReady, renderPlacementAim} = (() => {
const PLACEMENT_AIM_VERSION='sircus-placement-aim-display-v1';
const integer=x=>Number.isInteger(x)&&x>=0;
function placementAimReady(x){
  if(x?.version!==PLACEMENT_AIM_VERSION||x.status!=='completed'||x.audit_status!=='passed'||x.cohort!=='development'||x.physics_substeps!==64||x.repeats_per_capture!==3||x.live_default_changed!==false||x.training_performed!==false||!integer(x.checks_count)||x.checks_count<1||x.controls?.passed!==18||x.controls?.total!==18||x.preservation?.settings!==16||x.preservation?.completed!==48||!integer(x.preservation?.captures)||x.preservation.captures>48||!['report_sha256','audit_sha256','contract_sha256','manifest_sha256'].every(k=>/^[a-f0-9]{64}$/.test(x.provenance?.[k]||''))||!Array.isArray(x.results)||x.results.length!==1)return false;
  const expected=['34'].map(i=>'postik-test-'+i), t={positions:1,settings_tested:0,initial_captures:0,search_invalid_physics:0,confirmed_settings:0,recovered_positions:0,diagnostic_releases:0};
  for(const [i,r] of x.results.entries()){
    if(r.id!==expected[i]||!Array.isArray(r.bucket_xy_m)||r.bucket_xy_m.length!==2||!r.bucket_xy_m.every(Number.isFinite)||!['proposed','checked','admitted','selected','confirmed_settings'].every(k=>integer(r[k]))||r.selected>64||r.checked>256||r.selected>r.admitted||!Array.isArray(r.settings))return false;
    for(const key of ['original','search','repeat']){const g=r.results?.[key];if(!g||!['requested','completed','released','captures','invalid_physics'].every(k=>integer(g[k]))||g.requested!==g.completed||g.completed!==g.released||g.captures+g.invalid_physics>g.released)return false;t.diagnostic_releases+=g.released;}
    if(r.results.original.completed!==3||r.results.search.completed!==r.selected||r.results.repeat.completed!==3*r.results.search.captures||r.settings.length!==r.results.search.captures)return false;
    let confirmed=0,captures=0;const ids=new Set();
    for(const s of r.settings){if(typeof s.candidate_id!=='string'||ids.has(s.candidate_id)||!Array.isArray(s.values)||s.values.length!==5||!s.values.every(Number.isFinite)||s.repeat_completed!==3||!integer(s.repeat_captures)||s.repeat_captures>3||!Number.isFinite(s.source_distance_m)||s.source_distance_m<0||!['lateral_aim','height_aim'].includes(s.search_family)||!Number.isFinite(s.board_heading_offset_deg)||!Number.isFinite(s.board_twist_deg))return false;ids.add(s.candidate_id);captures+=s.repeat_captures;confirmed+=s.repeat_captures===3?1:0;}
    if(confirmed!==r.confirmed_settings||captures!==r.results.repeat.captures)return false;
    const families=['lateral_aim','height_aim'];
    if(!r.search_families||Object.keys(r.search_families).length!==2||!families.every(f=>['settings_tested','initial_captures','confirmed_settings'].every(k=>integer(r.search_families[f]?.[k]))&&r.search_families[f].initial_captures<=r.search_families[f].settings_tested&&r.search_families[f].initial_captures===r.settings.filter(s=>s.search_family===f).length&&r.search_families[f].confirmed_settings===r.settings.filter(s=>s.search_family===f&&s.repeat_captures===3).length))return false;
    if(families.reduce((n,f)=>n+r.search_families[f].settings_tested,0)!==r.selected||families.reduce((n,f)=>n+r.search_families[f].initial_captures,0)!==r.results.search.captures)return false;
    t.settings_tested+=r.selected;t.initial_captures+=r.results.search.captures;t.search_invalid_physics+=r.results.search.invalid_physics;t.confirmed_settings+=confirmed;t.recovered_positions+=confirmed>0?1:0;
  }
  return Object.entries(t).every(([k,v])=>x.totals?.[k]===v)&&x.native_releases===t.diagnostic_releases+66&&x.native_releases<=325;
}
const cache=new WeakMap();
function renderPlacementAim(root,raw){
  if(!root)return;root.hidden=raw?.version!==PLACEMENT_AIM_VERSION;if(root.hidden)return;
  const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
  const find=k=>root.querySelector(`[data-placement-aim="${k}"]`),doc=root.ownerDocument;
  for(const k of ['positions','families','settings']){find(k).replaceChildren();find(k).textContent='';}
  for(const k of ['status','summary','proof'])find(k).textContent='';
  if(!placementAimReady(raw)){find('status').textContent='Search results await completed repeats and independent audit.';return;}
  const add=(parent,tag,text)=>{const n=doc.createElement(tag);if(text!==undefined)n.textContent=String(text);parent.append(n);return n;};
  const table=(parent,headers,rows)=>{const tab=add(parent,'table'),head=add(add(tab,'thead'),'tr'),body=add(tab,'tbody');headers.forEach(h=>{add(head,'th',h).scope='col';});rows.forEach(row=>{const tr=add(body,'tr');row.forEach((v,i)=>{const cell=add(tr,i?'td':'th',v);if(!i)cell.scope='row';});});};
  const t=raw.totals,r=raw.results[0],search=r.results.search,repeat=r.results.repeat;
  const mm=v=>(v*1000).toFixed(1),family=f=>f==='lateral_aim'?'Move sideways + aim':'Change height + aim';
  find('status').textContent='Placement and aiming search complete · 64 substeps · independent audit passed';
  find('summary').textContent=`At bucket (${r.bucket_xy_m.map(mm).join(', ')}) mm, ${t.settings_tested} new settings were dropped. ${t.initial_captures} captured initially; ${t.confirmed_settings} captured all three fresh repeats. Search invalid-physics drops: ${t.search_invalid_physics}. They stay in the attempted-drop count as noncaptures and do not establish a valid flight miss. This is targeted search at a known difficult position, not a new policy score.`;
  table(find('positions'),['Measurement','Result'],[
    ['Arm setups checked',r.checked],['Setups admitted by those checks',r.admitted],
    ['New settings dropped',r.selected],['Initial captures',search.captures],
    ['Valid search misses',search.completed-search.captures-search.invalid_physics],
    ['Search invalid physics',search.invalid_physics],['Settings with 3/3 fresh captures',r.confirmed_settings],
    ['Fresh-repeat captures',`${repeat.captures}/${repeat.completed}`],
    ['Original miss replay captures',`${r.results.original.captures}/3`],
    ['Previously successful settings',`${raw.preservation.settings} settings · ${raw.preservation.captures}/48 drops captured`]
  ]);
  table(find('families'),['Change','Drops','Captures','3/3 settings'],['lateral_aim','height_aim'].map(f=>[family(f),r.search_families[f].settings_tested,r.search_families[f].initial_captures,r.search_families[f].confirmed_settings]));
  for(const [i,s] of r.settings.entries()){
    const detail=add(find('settings'),'details');
    add(detail,'summary',`Setting ${i+1} · ${family(s.search_family)} · fresh repeats ${s.repeat_captures}/3`);
    const wrap=add(detail,'div');wrap.className='table-wrap';
    table(wrap,['Parameter','Value'],[
      ['Board center X, Y',`${s.values.slice(0,2).map(mm).join(', ')} mm`],
      ['Board-center height',`${mm(s.values[2])} mm`],['Tilt from horizontal',`${s.values[3].toFixed(1)}°`],
      ['Heading offset',`${s.board_heading_offset_deg.toFixed(1)}°`],['Board twist',`${s.board_twist_deg.toFixed(1)}°`],
      ['Drop gap',`${mm(s.values[4])} mm`],['Source-bucket distance',`${mm(s.source_distance_m)} mm`],
      ['Fresh-repeat captures',`${s.repeat_captures}/3`]
    ]);
    add(detail,'p',`Candidate: ${s.candidate_id}; source: ${s.source_bank_id}.`).className='fine';
  }
  if(t.initial_captures===0)find('settings').textContent='No new setting captured in this bounded search. This does not prove the position impossible.';
  find('proof').textContent=`${raw.native_releases} native releases, including 18/18 passed controls and 48 preservation drops. ${raw.checks_count} independent checks passed. Audit ${raw.provenance.audit_sha256}; report ${raw.provenance.report_sha256}.`;
}
return {PLACEMENT_AIM_VERSION,placementAimReady,renderPlacementAim};
})();

// Confirmed shot library: additive result display: no planner API, execution controls or automatic promotion.
export const {confirmedSeedComparisonReady, renderConfirmedSeedComparison} = (() => {
  const VERSION='sircus-confirmed-seed-comparison-display-v1', METHODS=['current','expanded'];
  const hash=h=>typeof h==='string' && /^[a-f0-9]{64}$/.test(h);
  const integer=n=>Number.isInteger(n) && n>=0;
  const nonnegative=n=>Number.isFinite(n) && n>=0;
  const vector=v=>Array.isArray(v) && v.length===2 && v.every(Number.isFinite);
  const routes=['direct','table_assisted','robot_assisted','mixed_assisted','other_assisted'];
  const routeLabels={direct:'Direct (board / bucket only)',table_assisted:'Table contact',robot_assisted:'Robot contact',mixed_assisted:'Multiple contact types',other_assisted:'Other contact'};
  const outcomes=['capture','flight miss','setup refused','invalid physics'];
  const cache=new WeakMap();
  function ready(x){
    if(x?.version!==VERSION || x.status!=='completed' || x.audit_status!=='passed' || x.positions!==50
      || x.physics_substeps!==64 || x.frozen_before_test!==true || x.attempts_per_position!==1
      || x.planning_budget_s!==30 || !integer(x.checks_count) || x.checks_count<1
      || !['report_sha256','audit_sha256','contract_sha256','manifest_sha256'].every(k=>hash(x.provenance?.[k]))
      || !Array.isArray(x.methods) || x.methods.length!==2 || x.methods.map(m=>m.id).sort().join()!==[...METHODS].sort().join()
      || !Array.isArray(x.results) || x.results.length!==50 || !integer(x.native_releases)
      || !nonnegative(x.gpu_wait_s) || !nonnegative(x.gpu_lease_s) || x.gpu_lease_s<=0 || x.controls_passed!==18
      || x.confirmed_settings_count!==22 || !hash(x.confirmed_sources_sha256) || x.methods[0].checkpoint_sha256!==x.methods[1].checkpoint_sha256
      || typeof x.conclusion!=='string' || typeof x.protocol!=='string')return false;
    for(const m of x.methods){
      if(m.attempts!==50 || !hash(m.checkpoint_sha256) || !['captures','releases','setup_rejections','released_misses','invalid_physics'].every(k=>integer(m[k]))
        || m.releases+m.setup_rejections!==50 || m.captures+m.released_misses+m.invalid_physics!==m.releases
        || !['mean','median','p90'].every(k=>nonnegative(m.decision_s?.[k])&&nonnegative(m.request_s?.[k])&&m.request_s[k]>=m.decision_s[k])
        || m.decision_s.p90<m.decision_s.median || m.request_s.p90<m.request_s.median)return false;
    }
    const ids=new Set(),coordinates=new Set(),paired={both:0,current_only:0,expanded_only:0,neither:0};
    for(const r of x.results){
      if(typeof r.id!=='string' || ids.has(r.id) || !vector(r.bucket_xy_m) || coordinates.has(JSON.stringify(r.bucket_xy_m)))return false;
      ids.add(r.id);coordinates.add(JSON.stringify(r.bucket_xy_m));
      for(const method of METHODS){const a=r[method];if(!outcomes.includes(a?.outcome)||!nonnegative(a.decision_s)||!nonnegative(a.request_s)||a.request_s<a.decision_s)return false;}
      const old=r.current.outcome==='capture',changed=r.expanded.outcome==='capture';paired[old&&changed?'both':old?'current_only':changed?'expanded_only':'neither']++;
    }
    if(!x.results.every(r=>METHODS.every(k=>r[k].outcome==='capture'?routes.includes(r[k].route):r[k].route===null)))return false;
    if(!x.methods.every(m=>routes.every(route=>integer(m.routes?.[route]) && m.routes[route]===x.results.filter(r=>r[m.id].route===route).length)))return false;
    if(!Object.keys(paired).every(k=>x.paired?.[k]===paired[k]))return false;
    if(!x.methods.every(m=>[['captures','capture'],['released_misses','flight miss'],['setup_rejections','setup refused'],['invalid_physics','invalid physics']].every(([k,o])=>x.results.filter(r=>r[m.id].outcome===o).length===m[k])))return false;
    const stats=values=>{const sorted=[...values].sort((a,b)=>a-b);return {mean:values.reduce((a,b)=>a+b,0)/values.length,median:(sorted[24]+sorted[25])/2,p90:sorted[Math.ceil(.9*sorted.length)-1]};};
    for(const m of x.methods){for(const field of ['decision_s','request_s']){const expected=stats(x.results.map(r=>r[m.id][field]));if(!['mean','median','p90'].every(k=>Math.abs(m[field][k]-expected[k])<=1e-8))return false;}}
    return x.native_releases===18+x.methods.reduce((n,m)=>n+m.releases,0);
  }
  function render(root,raw){
    root.hidden=raw?.version!==VERSION;if(root.hidden)return;
    const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
    const doc=root.ownerDocument,find=k=>root.querySelector(`[data-confirmed-seed="${k}"]`),complete=ready(raw);
    for(const k of ['outcomes','routes','times','positions'])find(k).replaceChildren();
    for(const k of ['status','progress','library','paired','timing-note','gpu','conclusion','protocol','proof'])find(k).textContent='';
    const timestamp=Number.isFinite(raw.observed_at_unix)?new Date(raw.observed_at_unix*1000).toLocaleString():null;
    if(!complete){
      find('status').textContent=raw.status==='failed'?'Comparison stopped before an audited result.':raw.queue_expired===true?'GPU queue wait expired before simulation started; a retry is needed.':raw.phase==='waiting_for_4090'?'Last reported: waiting for the RTX 4090.':'Comparison in progress — final capture rates await the independent audit.';
      find('progress').textContent=raw.progress_text??'No final capture counts are published yet.';
      find('gpu').textContent=raw.phase==='waiting_for_4090'&&nonnegative(raw.gpu_wait_s)?`Cumulative GPU queue wait at the recorded update: ${(raw.gpu_wait_s/60).toFixed(1)} min. Existing workloads are not interrupted.`:'';
      find('proof').textContent=timestamp?`Status snapshot recorded ${timestamp}. This is the last reported state, not a live process check.`:'';
      return;
    }
    const element=(parent,tag,value)=>{const node=doc.createElement(tag);if(value!==undefined)node.textContent=String(value);parent.append(node);return node;};
    const table=(slot,headings,rows)=>{const tab=element(find(slot),'table'),head=element(element(tab,'thead'),'tr'),body=element(tab,'tbody');headings.forEach(t=>{element(head,'th',t).scope='col';});for(const row of rows){const tr=element(body,'tr');row.forEach((value,i)=>{const cell=element(tr,i?'td':'th',value);if(!i)cell.scope='row';});}};
    const ordered=METHODS.map(id=>raw.methods.find(m=>m.id===id)),fmt=n=>n.toFixed(2);
    find('status').textContent='50-position comparison complete · native outcomes independently checked';
    find('progress').textContent='Both planners were frozen before test drops. Each had one attempt at the same 50 new positions; setup refusals remain in the denominator.';
    find('library').textContent='22 previously confirmed settings added: 6 latest + 16 preserved, each captured in 3 fresh repeats. Same neural checkpoint for both planners; no retraining.';
    table('outcomes',['Result','Current planner','Current + confirmed shots'],[
      ['Captured and retained',...ordered.map(m=>`${m.captures} / 50 (${(2*m.captures).toFixed(0)}%)`)],
      ['Released balls',...ordered.map(m=>m.releases)],['No checked setup',...ordered.map(m=>m.setup_rejections)],
      ['Released but missed',...ordered.map(m=>m.released_misses)],['Invalid physics',...ordered.map(m=>m.invalid_physics)],
    ]);
    table('routes',['Contacts observed on captured drops','Current planner','Current + confirmed shots'],routes.map(route=>[routeLabels[route],...ordered.map(m=>m.routes[route])]));
    find('paired').textContent=`Both captured ${raw.paired.both} positions. New method gained ${raw.paired.expanded_only}, lost ${raw.paired.current_only}; neither captured ${raw.paired.neither}.`;
    table('times',['Planning time (seconds)','Current planner','Current + confirmed shots'],[
      ...[['mean','Mean'],['median','Median'],['p90','90th percentile']].map(([key,label])=>[`${label} decision`,...ordered.map(m=>fmt(m.decision_s[key]))]),
      ...[['mean','Mean'],['median','Median'],['p90','90th percentile']].map(([key,label])=>[`${label} full request`,...ordered.map(m=>fmt(m.request_s[key]))]),
    ]);
    find('timing-note').textContent=`Both use the same ${raw.planning_budget_s}-second decision deadline. Full request time includes worker initialization, protocol and shutdown overhead. Times cover all 50 requests per planner, including setup refusals; the nearest-rank 90th percentile is the 45th of 50 ordered times.`;
    find('gpu').textContent=`GPU queue wait: ${(raw.gpu_wait_s/60).toFixed(1)} min, separate from planning. Native execution lease: ${(raw.gpu_lease_s/60).toFixed(1)} min. ${raw.native_releases} native releases including all 18 passed controls; ${raw.checks_count.toLocaleString()} evidence checks.`;
    find('conclusion').textContent=raw.conclusion;
    find('protocol').textContent=raw.protocol;
    for(const r of raw.results){
      const coordinate=r.bucket_xy_m.map(n=>(n*1000).toFixed(1)).join(', ');
      const detail=element(find('positions'),'details');
      element(detail,'summary',`${coordinate} mm — current: ${r.current.outcome}; + confirmed shots: ${r.expanded.outcome}`);
      for(const method of METHODS){const a=r[method];element(detail,'p',`${method==='current'?'Current planner':'Current + confirmed shots'}: ${a.outcome}${a.route?`; ${routeLabels[a.route]}`:''}. Decision ${fmt(a.decision_s)} s; full request ${fmt(a.request_s)} s.`);}
    }
    find('proof').textContent=`Report ${raw.provenance.report_sha256}. Independent audit ${raw.provenance.audit_sha256}. Frozen contract ${raw.provenance.contract_sha256}. Evidence manifest ${raw.provenance.manifest_sha256}. Confirmed sources ${raw.confirmed_sources_sha256}.`;
  }
  return {confirmedSeedComparisonReady:ready,renderConfirmedSeedComparison:render};
})();


// Confirmed settings diagnosis: saved native flight and pre-release choices only.
export const {confirmedSeedDiagnosisReady, renderConfirmedSeedDiagnosis} = (() => {
  const VERSION='sircus-confirmed-seed-diagnosis-display-v1';
  const METHODS=['current','expanded'], NUMBERS=['03','25','27','28','32','34','38','43'];
  const LOSSES=new Set(['03','25','27','28','38']);
  const colors={current:'#077f87',expanded:'#c65027'};
  const hash=h=>typeof h==='string'&&/^[a-f0-9]{64}$/.test(h);
  const vec=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite);
  const strings=a=>Array.isArray(a)&&a.every(s=>typeof s==='string');
  const cache=new WeakMap();
  function ready(x){
    if(x?.version!==VERSION||x.status!=='completed'||x.audit_status!=='passed'||x.physics_substeps!==64||x.native_steps_added!==0
      ||x.parent_summary?.positions!==50||x.parent_summary.current_captures!==41||x.parent_summary.expanded_captures!==39
      ||!['report_sha256','audit_sha256','diagnosis_sha256'].every(k=>hash(x.provenance?.[k]))
      ||!Array.isArray(x.cases)||x.cases.length!==8||x.cases.map(c=>c.id).join()!==NUMBERS.map(n=>'confirmed-seed-test-'+n).join())return false;
    return x.cases.every(c=>{
      const lost=LOSSES.has(c.id.slice(-2));
      if(!vec(c.bucket_xy_m,2)||c.change!==(lost?'expanded_lost':'expanded_gained')||!strings(c.findings)||!strings(c.hypotheses))return false;
      return METHODS.every(method=>{
        const m=c.methods?.[method],v=m?.settings,r=m?.replay,t=m?.trace,o=m?.outcome;
        return m?.id===c.id+'-'+method&&o?.capture===(method==='current'?lost:!lost)&&o.invalid_physics===false
          &&typeof o.whole_ball_entry==='boolean'&&Number.isFinite(o.max_retention_s)&&o.max_retention_s>=0
          &&(!o.capture||(o.whole_ball_entry&&Number.isFinite(o.capture_time_s)&&o.max_retention_s>=1-1e-7))
          &&vec(v?.board_center_m,3)&&vec(v.command_board_center_m,3)&&vec(v.release_ball_center_m,3)
          &&vec(v.q10_rad,6)&&vec(v.q14_rad,6)&&['board_height_m','tilt_deg','drop_gap_m','heading_offset_deg','twist_deg'].every(k=>Number.isFinite(v[k]))&&v.drop_gap_m>0
          &&hash(t?.sha256)&&Number.isInteger(t.column)&&t.column>=0&&Number.isFinite(t.duration_s)&&t.duration_s>0
          &&r?.sampled_native_states===true&&r.physics_steps_added===0&&r.ball_spin_recorded===false
          &&Array.isArray(r.time_s)&&r.time_s.length>=2&&r.time_s.length<=1000&&r.time_s.every((v,i)=>Number.isFinite(v)&&v>=0&&(i===0||v>r.time_s[i-1]))
          &&r.time_s[0]===0&&Math.abs(r.time_s.at(-1)-t.duration_s)<1e-8
          &&Array.isArray(r.position_m)&&r.position_m.length===r.time_s.length&&r.position_m.every(p=>vec(p,3));
      });
    });
  }
  function render(root,raw){
    root.hidden=raw?.version!==VERSION;if(root.hidden)return;
    const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
    const doc=root.ownerDocument,find=k=>root.querySelector(`[data-confirmed-diagnosis="${k}"]`);
    for(const k of ['table','cases'])find(k).replaceChildren();
    for(const k of ['status','summary','selection-summary','proof'])find(k).textContent='';
    if(!ready(raw)){find('status').textContent='Saved-shot diagnosis awaits verified evidence. No final diagnosis is shown yet.';return;}
    const el=(parent,tag,text,cls)=>{const n=doc.createElement(tag);if(text!==undefined)n.textContent=String(text);if(cls)n.className=cls;parent.append(n);return n;};
    const table=(parent,headings,rows)=>{const wrap=el(parent,'div',undefined,'table-wrap'),t=el(wrap,'table'),h=el(el(t,'thead'),'tr'),b=el(t,'tbody');headings.forEach(v=>{el(h,'th',v).scope='col';});for(const row of rows){const tr=el(b,'tr');row.forEach((v,i)=>{const cell=el(tr,i?'td':'th',v);if(!i)cell.scope='row';});}};
    const mm=n=>(n*1000).toFixed(1),deg=n=>n.toFixed(2),xyz=v=>v.map(mm).join(', ');
    const signed=(n,scale=1)=>`${n>0?'+':''}${(n*scale).toFixed(1)}`;
    const route=r=>({direct:'board → bucket',table_assisted:'board → table → bucket',robot_assisted:'later robot contact',mixed_assisted:'multiple later contacts',other_assisted:'other later contact'}[r]??r??'Not classified');
    const outcome=m=>m.outcome.capture?'Capture · '+route(m.outcome.route_class):m.outcome.whole_ball_entry?`Entered; stayed ${m.outcome.max_retention_s.toFixed(3)} s`:'Miss · no whole-ball entry';
    find('status').textContent='Eight pairs · 16 recorded flights · source evidence checked';
    find('summary').textContent='The original 50-position result remains current 41/50 versus added settings 39/50. Five captures were lost and three gained. This explains those eight differences; it adds no training or test drops.';
    find('selection-summary').textContent=typeof raw.selection_summary==='string'?raw.selection_summary:'';
    table(find('table'),['Bucket X, Y (mm)','Change','Current planner','With added settings'],raw.cases.map(c=>[xyz(c.bucket_xy_m),c.change==='expanded_lost'?'Lost capture':'Gained capture',c.methods.current.outcome.capture?'Captured':'Missed',c.methods.expanded.outcome.capture?'Captured':'Missed']));
    const ns='http://www.w3.org/2000/svg';
    function svgNode(parent,tag,attrs={},text){const n=doc.createElementNS(ns,tag);for(const [k,v]of Object.entries(attrs))n.setAttribute(k,String(v));if(text!==undefined)n.textContent=String(text);parent.append(n);return n;}
    function plot(parent,c,mode){
      const pair=METHODS.map(m=>c.methods[m]),bucket=c.bucket_xy_m;
      const b=pair[0].settings.board_center_m,dx=bucket[0]-b[0],dy=bucket[1]-b[1],length=Math.hypot(dx,dy);
      if(length<1e-8)return;
      const project=p=>mode==='top'?[p[0],p[1]]:[((p[0]-bucket[0])*dx+(p[1]-bucket[1])*dy)/length,p[2]];
      const rim=Number.isFinite(raw.geometry?.rim_m)?raw.geometry.rim_m:null;
      const target=mode==='top'?bucket:[0,rim??0];
      const points=pair.flatMap(m=>m.replay.position_m.map(project));
      points.push(target,...pair.map(m=>project(m.settings.board_center_m)));
      if(mode==='side')points.push([0,0]);
      let minX=Math.min(...points.map(p=>p[0])),maxX=Math.max(...points.map(p=>p[0])),minY=Math.min(...points.map(p=>p[1])),maxY=Math.max(...points.map(p=>p[1]));
      const padX=Math.max(.04,(maxX-minX)*.08),padY=Math.max(.04,(maxY-minY)*.1);minX-=padX;maxX+=padX;minY-=padY;maxY+=padY;
      const W=740,H=270,L=64,R=20,T=22,B=50,pw=W-L-R,ph=H-T-B;
      const x=n=>L+(n-minX)/(maxX-minX)*pw,y=n=>H-B-(n-minY)/(maxY-minY)*ph;
      const title=mode==='top'?'Top view · table X/Y':'Side projection · height above table';
      el(parent,'h4',title);
      const svg=svgNode(parent,'svg',{viewBox:`0 0 ${W} ${H}`,width:'100%',role:'img','aria-label':`${title}; recorded current and expanded flights at bucket ${xyz(bucket)} mm`});
      svgNode(svg,'title',{},`${title}. Teal: current planner; orange: with added settings. Lines join recorded ball-center samples.`);
      svgNode(svg,'rect',{x:L,y:T,width:pw,height:ph,fill:'#f7f9f7',stroke:'#cdd4d2'});
      for(let i=0;i<5;i++){const xv=minX+(maxX-minX)*i/4,yv=minY+(maxY-minY)*i/4;svgNode(svg,'line',{x1:x(xv),x2:x(xv),y1:T,y2:H-B,stroke:'#dce2df'});svgNode(svg,'line',{x1:L,x2:W-R,y1:y(yv),y2:y(yv),stroke:'#dce2df'});svgNode(svg,'text',{x:x(xv),y:H-B+18,'text-anchor':'middle','font-size':11,fill:'#415452'},Math.round(xv*1000));svgNode(svg,'text',{x:L-9,y:y(yv)+4,'text-anchor':'end','font-size':11,fill:'#415452'},Math.round(yv*1000));}
      svgNode(svg,'text',{x:L+pw/2,y:H-7,'text-anchor':'middle','font-size':12,fill:'#243b38'},mode==='top'?'Table X (mm)':'Horizontal distance from bucket along current board-to-bucket direction (mm)');
      svgNode(svg,'text',{x:13,y:130,transform:'rotate(-90 13 130)','text-anchor':'middle','font-size':12,fill:'#243b38'},mode==='top'?'Table Y (mm)':'Height above table (mm)');
      if(mode==='side'&&rim!==null){svgNode(svg,'line',{x1:L,x2:W-R,y1:y(rim),y2:y(rim),stroke:'#88938b','stroke-dasharray':'3 4'});svgNode(svg,'text',{x:W-R-5,y:y(rim)-4,'text-anchor':'end','font-size':11,fill:'#526057'},'Bucket rim height');}
      for(const method of METHODS){const m=c.methods[method],path=m.replay.position_m.map(project),color=colors[method];svgNode(svg,'polyline',{points:path.map(p=>`${x(p[0]).toFixed(2)},${y(p[1]).toFixed(2)}`).join(' '),fill:'none',stroke:color,'stroke-width':2,'stroke-opacity':.85});const board=project(m.settings.board_center_m),start=path[0];svgNode(svg,'rect',{x:x(board[0])-4,y:y(board[1])-4,width:8,height:8,fill:color});svgNode(svg,'circle',{cx:x(start[0]),cy:y(start[1]),r:4,fill:'#fff',stroke:color,'stroke-width':2});}
      svgNode(svg,'line',{x1:x(target[0])-7,x2:x(target[0])+7,y1:y(target[1]),y2:y(target[1]),stroke:'#243b38','stroke-width':2});svgNode(svg,'line',{x1:x(target[0]),x2:x(target[0]),y1:y(target[1])-7,y2:y(target[1])+7,stroke:'#243b38','stroke-width':2});
      svgNode(svg,'text',{x:Math.min(W-R-75,Math.max(L+5,x(target[0])+10)),y:Math.max(T+13,y(target[1])-8),'font-size':12,fill:'#243b38'},mode==='top'?'Bucket center':'Bucket rim center');
    }
    for(const c of raw.cases){
      const n=c.id.slice(-2),card=el(find('cases'),'details',undefined,'hybrid-miss-case');card.id='confirmed-seed-diagnosis-'+n;
      el(card,'summary',`Bucket (${xyz(c.bucket_xy_m)}) mm · ${c.change==='expanded_lost'?'lost':'gained'} capture · position ${n}`);
      const comparison=(k,fmt)=>METHODS.map(m=>fmt(c.methods[m].settings[k]));
      table(card,['Setting','Current planner','With added settings'],[
        ['Recorded result',...METHODS.map(m=>outcome(c.methods[m]))],
        ['Board center X, Y, Z (mm)',...comparison('board_center_m',xyz)],
        ['Board tilt from horizontal (°)',...comparison('tilt_deg',deg)],
        ['Drop gap (mm)',...comparison('drop_gap_m',mm)],
        ['Ball release center X, Y, Z (mm)',...comparison('release_ball_center_m',xyz)],
        ['Board heading offset from bucket direction (°)',...comparison('heading_offset_deg',deg)],
        ['Board twist (°)',...comparison('twist_deg',deg)],
      ]);
      const old=c.methods.current.settings,changed=c.methods.expanded.settings;
      el(card,'p',`Change from current: board X ${signed(changed.board_center_m[0]-old.board_center_m[0],1000)} mm, Y ${signed(changed.board_center_m[1]-old.board_center_m[1],1000)} mm, height ${signed(changed.board_center_m[2]-old.board_center_m[2],1000)} mm; tilt ${signed(changed.tilt_deg-old.tilt_deg)}°; drop gap ${signed(changed.drop_gap_m-old.drop_gap_m,1000)} mm. Multiple values may change together; this pair does not isolate one cause.`,'fine');
      if(Array.isArray(c.selection_comparison?.facts)&&c.selection_comparison.facts.every(t=>typeof t==='string')){el(card,'h4','How planning chose this shot');const selected=el(card,'ul',undefined,'diagnosis-list');for(const text of c.selection_comparison.facts)el(selected,'li',text);}
      el(card,'h4','What the recorded flight shows');const observed=el(card,'ul',undefined,'diagnosis-list');for(const text of c.findings)el(observed,'li',text);
      const figure=el(card,'figure');el(figure,'figcaption','Recorded ball centers · teal: current planner · orange: with added settings. Square = board center; open circle = release; cross = bucket.');
      plot(figure,c,'top');plot(figure,c,'side');el(figure,'p','These projections omit arm geometry. The side view uses the same axis for both shots, from the current board toward the bucket; sideways error remains visible in the top view. Lines join sampled states, and do not reconstruct unsampled motion.','fine');
      if(c.hypotheses.length){el(card,'h4','Possible next test — not yet verified');const proposed=el(card,'ul',undefined,'diagnosis-list');for(const text of c.hypotheses)el(proposed,'li',text);}
      const details=el(card,'details');el(details,'summary','Chosen source, planning predictions and recorded contact times');
      table(details,['Before release','Current planner','With added settings'],[
        ['Source setting',...METHODS.map(m=>c.methods[m].selection?.source_id??'Not recorded')],
        ['Source bucket X, Y (mm)',...METHODS.map(m=>vec(c.methods[m].selection?.source_bucket_xy_m,2)?xyz(c.methods[m].selection.source_bucket_xy_m):'Not recorded')],
        ['Transferred source distance (mm)',...METHODS.map(m=>Number.isFinite(c.methods[m].selection?.source_distance_m)?mm(c.methods[m].selection.source_distance_m):'Not recorded')],
        ['Why planning returned',...METHODS.map(m=>c.methods[m].selection?.return_reason??'Not recorded')],
        ['Historical source contacts',...METHODS.map(m=>route(c.methods[m].selection?.source_observed_route))],
        ['Intended route for this target',...METHODS.map(m=>c.methods[m].selection?.intended_route??'Not recorded')],
        ['Predicted route for this target',...METHODS.map(m=>c.methods[m].selection?.prediction?.predicted_route??'Not recorded')],
        ['Learned capture estimate (not a guarantee)',...METHODS.map(m=>Number.isFinite(c.methods[m].selection?.probabilities?.capture_probability)?(100*c.methods[m].selection.probabilities.capture_probability).toFixed(1)+'%':'Not recorded')],
      ]);
      el(details,'p','Predictions above were available before the drop. The measured contacts below come from force channels in the saved simulation. A contact does not establish that it caused a miss.','fine');
      table(details,['Observed event','Current planner','With added settings'],[
        ...['board','table','bucket','robot','floor'].map(channel=>[`First ${channel} contact (s)`,...METHODS.map(m=>{const e=c.methods[m].measured_events?.find(e=>e.channel===channel);return Number.isFinite(e?.start_s)?e.start_s.toFixed(3):'None recorded';})]),
        ['Whole-ball entry (s)',...METHODS.map(m=>Number.isFinite(c.methods[m].outcome.whole_ball_entry_time_s)?c.methods[m].outcome.whole_ball_entry_time_s.toFixed(3):'None')],
        ['One-second retention reached (s)',...METHODS.map(m=>Number.isFinite(c.methods[m].outcome.capture_time_s)?c.methods[m].outcome.capture_time_s.toFixed(3):'Not reached')],
        ['Recorded shot ID',...METHODS.map(m=>c.methods[m].id)],
        ['Native trajectory SHA-256',...METHODS.map(m=>c.methods[m].trace.sha256)],
      ]);
    }
    find('proof').textContent=`Parent report ${raw.provenance.report_sha256}. Parent independent audit ${raw.provenance.audit_sha256}. Saved-flight diagnosis ${raw.provenance.diagnosis_sha256}. Reading these saved flights added zero physics steps; later corrections need a separate test.`;
  }
  return {confirmedSeedDiagnosisReady:ready,renderConfirmedSeedDiagnosis:render};
})();

// Board recontact correction: audited targeted repeats; never a live control.
export const {boardRecontactReady, renderBoardRecontact} = (() => {
  const VERSION='sircus-board-recontact-display-v1', METHODS=['current','expanded','corrected'];
  const labels={current:'Current choice',expanded:'Added-settings choice',corrected:'Corrected choice'};
  const ids=['03','25','27','28','32','34','38','43'].map(n=>'confirmed-seed-test-'+n);
  const lossIds=new Set(['03','25','27','28','38'].map(n=>'confirmed-seed-test-'+n));
  const hash=h=>typeof h==='string'&&/^[a-f0-9]{64}$/.test(h);
  const count=n=>Number.isInteger(n)&&n>=0;
  const vec=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite);
  const optional=n=>n===null||Number.isFinite(n),cache=new WeakMap();
  const routes=['direct','table_assisted','robot_assisted','mixed_assisted','other_assisted'];
  const reasonLabels={
    positive_corrected_margin_exceeds_checked_baseline:'Selected the added setting: both forecasts were supported, and its predicted margin was positive and more than 5 mm better than the current shot.',
    preserved_baseline_unknown_prediction:'Kept the current checked shot because at least one forecast was incomplete. An uncertain prediction is not enough to choose a replacement.',
    preserved_baseline_nonpositive_challenger:'Kept the current checked shot because the added setting’s predicted flight margin was zero or negative.',
    preserved_baseline_tie_or_insufficient_improvement:'Kept the current checked shot because the added setting did not improve the predicted margin by more than 5 mm.',
  };
  const uncertaintyLabels={
    no_supported_first_top_face_contact:'No supported first contact on the board’s top face was found.',
    no_supported_rim_or_contact_within_horizon:'No rim passage or next contact was resolved within the forecast time window.',
    possible_bucket_contact_before_continued_forecast:'The ball may hit the bucket before the next modeled bounce; the resulting rebound is unknown.',
    board_edge_contact_unmodeled:'A possible board-edge rebound is outside this forecast’s supported geometry.',
    table_edge_contact_unmodeled:'The ball may touch the table edge; that rebound is not modeled.',
    third_board_contact_unmodeled:'A third board contact is predicted; this forecast stops after two.',
    second_table_contact_unmodeled:'A second table contact is predicted; this forecast stops after one.',
    nonfinite_or_invalid_score:'The forecast did not produce a valid numerical score.',
  };
  const reasonText=c=>Object.hasOwn(reasonLabels,c.selection.reason)?reasonLabels[c.selection.reason]:(c.selection.chosen_source==='current'
    ?'The saved selection kept the current checked shot. A further explanation is not available.'
    :'The saved selection chose the added setting. A further explanation is not available.');
  const uncertaintyText=code=>Object.hasOwn(uncertaintyLabels,code)?uncertaintyLabels[code]:'Part of the flight could not be resolved by this forecast.';
  const predictedRoute=r=>r==='direct'?'Without a table bounce':r==='table'?'Via a table bounce':'No modeled route';
  const observedRoute=r=>({direct:'Board and bucket contacts',table_assisted:'Table-assisted capture',robot_assisted:'Robot-assisted capture',mixed_assisted:'Capture with multiple contact types',other_assisted:'Capture with another contact type'})[r]??'Not captured';
  const validSettings=s=>s&&vec(s.board_center_m,3)&&vec(s.release_ball_center_m,3)
    &&['tilt_deg','drop_gap_m','heading_offset_deg','twist_deg'].every(k=>Number.isFinite(s[k]))&&s.drop_gap_m>0;
  function ready(x){
    if(x?.version!==VERSION||x.status!=='completed'||x.audit_status!=='passed'||x.physics_substeps!==64
      ||x.positions!==8||x.repeats_per_choice!==3||x.native_releases!==90||x.controls_passed!==18
      ||x.training_performed!==false||x.live_default_changed!==false||x.frozen_before_test!==true
      ||!count(x.checks_count)||x.checks_count<1||!['report_sha256','audit_sha256','contract_sha256','manifest_sha256','selection_sha256'].every(k=>hash(x.provenance?.[k]))
      ||x.parent_summary?.positions!==50||x.parent_summary?.current_captures!==41||x.parent_summary?.expanded_captures!==39
      ||!Array.isArray(x.cases)||x.cases.length!==8||new Set(x.cases.map(c=>c.id)).size!==8||!x.cases.every(c=>ids.includes(c.id)))return false;
    const releaseIds=new Set();
    for(const c of x.cases){
      if(!vec(c.bucket_xy_m,2)||c.role!==(lossIds.has(c.id)?'loss':'gained_control')
        ||!['current','expanded'].includes(c.selection?.chosen_source)||typeof c.selection.reason!=='string')return false;
      for(const key of ['current','expanded']){
        const p=c.selection.predictions?.[key];
        if(!p||!optional(p.old_score_m)||!optional(p.new_score_m)||!count(p.modeled_board_contacts)
          ||typeof p.supported!=='boolean'||!Array.isArray(p.uncertainty)||!p.uncertainty.every(s=>typeof s==='string')
          ||![null,'direct','table'].includes(p.route))return false;
      }
      for(const m of METHODS){
        const r=c.methods?.[m];
        if(r?.attempts!==3||!count(r.captures)||!count(r.invalid_physics)||r.captures+r.invalid_physics>3
          ||!hash(r.command_sha256)||!validSettings(r.settings)||!Array.isArray(r.outcomes)||r.outcomes.length!==3
          ||!r.outcomes.every(v=>typeof v==='boolean')||r.outcomes.filter(Boolean).length!==r.captures
          ||!Array.isArray(r.routes)||r.routes.length!==3||!r.routes.every((route,i)=>r.outcomes[i]?routes.includes(route):route===null)
          ||!Array.isArray(r.release_ids)||r.release_ids.length!==3||!r.release_ids.every(id=>typeof id==='string'&&!releaseIds.has(id)))return false;
        r.release_ids.forEach(id=>releaseIds.add(id));
      }
      const chosen=c.methods[c.selection.chosen_source],corrected=c.methods.corrected;
      if(chosen.command_sha256!==corrected.command_sha256||JSON.stringify(chosen.settings)!==JSON.stringify(corrected.settings))return false;
    }
    return releaseIds.size===72;
  }
  function render(root,raw){
    root.hidden=raw?.version!==VERSION;if(root.hidden)return;
    const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
    const doc=root.ownerDocument,find=k=>root.querySelector(`[data-board-recontact="${k}"]`);
    for(const k of ['counts','positions','cases'])find(k).replaceChildren();
    for(const k of ['status','summary','selection-summary','controls','scope','proof'])find(k).textContent='';
    if(!ready(raw)){
      find('status').textContent=raw.status==='failed'?'Correction test stopped before an audited result.':raw.phase==='waiting_for_4090'?'Last reported: waiting for the RTX 4090.':'Correction test in progress — final repeat counts await independent verification.';
      find('summary').textContent='The existing 50-position result remains 41/50 current versus 39/50 with added settings. No completed correction result is published yet.';
      return;
    }
    const el=(parent,tag,value,cls)=>{const n=doc.createElement(tag);if(value!==undefined)n.textContent=String(value);if(cls)n.className=cls;parent.append(n);return n;};
    const table=(parent,heads,rows)=>{const t=el(parent,'table'),h=el(el(t,'thead'),'tr'),b=el(t,'tbody');heads.forEach(s=>{el(h,'th',s).scope='col';});rows.forEach(row=>{const tr=el(b,'tr');row.forEach((v,i)=>{const cell=el(tr,i?'td':'th',v);if(!i)cell.scope='row';});});};
    const xyz=v=>v.map(n=>(n*1000).toFixed(1)).join(', '),mm=n=>n===null?'Not predicted':(1000*n).toFixed(1),deg=n=>n.toFixed(2);
    const subset=role=>raw.cases.filter(c=>!role||c.role===role),captures=(cases,m)=>cases.reduce((n,c)=>n+c.methods[m].captures,0);
    const positions=(cases,m)=>cases.filter(c=>c.methods[m].captures===3).length;
    find('status').textContent='Targeted test complete · three fresh repeats of every frozen choice · independently checked';
    find('summary').textContent=`At the five previously lost positions, the corrected choice captured ${captures(subset('loss'),'corrected')} / 15 drops and ${positions(subset('loss'),'corrected')} / 5 positions in all three repeats. At the three gained control positions it captured ${captures(subset('gained_control'),'corrected')} / 9 drops. These known positions cannot establish a new overall capture rate.`;
    table(find('counts'),['Group',...METHODS.map(m=>labels[m])],[
      ['Five prior losses: captures / 15 drops',...METHODS.map(m=>`${captures(subset('loss'),m)} / 15`)],
      ['Three prior gains: captures / 9 drops',...METHODS.map(m=>`${captures(subset('gained_control'),m)} / 9`)],
      ['All eight: captures / 24 drops',...METHODS.map(m=>`${captures(raw.cases,m)} / 24`)],
      ['Positions capturing in all 3 repeats',...METHODS.map(m=>`${positions(raw.cases,m)} / 8`)],
      ['Invalid physics',...METHODS.map(m=>raw.cases.reduce((n,c)=>n+c.methods[m].invalid_physics,0))],
    ]);
    const kept=raw.cases.filter(c=>c.selection.chosen_source==='current').length;
    find('selection-summary').textContent=`The correction kept the current planner’s checked command at ${kept} positions and selected the checked added-settings command at ${8-kept}. Selection was frozen before these drops. No new arm configurations were searched and no full planning-time comparison was run.`;
    table(find('positions'),['Bucket X, Y (mm)','Development group',...METHODS.map(m=>labels[m]),'Correction selected'],raw.cases.map(c=>[
      xyz(c.bucket_xy_m),c.role==='loss'?'Prior loss':'Prior gain control',...METHODS.map(m=>`${c.methods[m].captures} / 3`),labels[c.selection.chosen_source],
    ]));
    for(const c of raw.cases){
      const card=el(find('cases'),'details',undefined,'hybrid-miss-case');card.id='board-recontact-'+c.id.slice(-2);
      el(card,'summary',`Bucket (${xyz(c.bucket_xy_m)}) mm · corrected ${c.methods.corrected.captures}/3 · ${c.selection.chosen_source==='current'?'baseline kept':'replacement selected'}`);
      el(card,'p',reasonText(c),'scope-note');
      table(card,['Predicted before release','Current checked command','Added-settings checked command'],[
        ['Old single-board-rebound score (mm)',...['current','expanded'].map(m=>mm(c.selection.predictions[m].old_score_m))],
        ['Revised flight score (mm)',...['current','expanded'].map(m=>mm(c.selection.predictions[m].new_score_m))],
        ['Modeled board contacts',...['current','expanded'].map(m=>c.selection.predictions[m].modeled_board_contacts)],
        ['Revised predicted route',...['current','expanded'].map(m=>predictedRoute(c.selection.predictions[m].route))],
        ['Forecast supported',...['current','expanded'].map(m=>c.selection.predictions[m].supported?'Yes':'No')],
        ['Remaining uncertainty',...['current','expanded'].map(m=>c.selection.predictions[m].uncertainty.map(uncertaintyText).join(' ')||'None flagged by this model')],
      ]);
      el(card,'p','These scores are predicted clearance margins used for selection, not capture probabilities. A second board contact is modeled, not automatically rejected; other rebounds are allowed by the unchanged native scorer.','fine');
      table(card,['Frozen setting',...METHODS.map(m=>labels[m])],[
        ['Commanded board center X, Y, Z (mm)',...METHODS.map(m=>xyz(c.methods[m].settings.board_center_m))],
        ['Ball release center X, Y, Z (mm)',...METHODS.map(m=>xyz(c.methods[m].settings.release_ball_center_m))],
        ['Board tilt from horizontal (°)',...METHODS.map(m=>deg(c.methods[m].settings.tilt_deg))],
        ['Drop gap (mm)',...METHODS.map(m=>mm(c.methods[m].settings.drop_gap_m))],
        ['Board heading offset (°)',...METHODS.map(m=>deg(c.methods[m].settings.heading_offset_deg))],
        ['Board twist (°)',...METHODS.map(m=>deg(c.methods[m].settings.twist_deg))],
        ['Capture by repeat',...METHODS.map(m=>c.methods[m].outcomes.map((ok,i)=>`${i+1}: ${ok?'capture':'no capture'}`).join(' · '))],
        ['Recorded capture routes',...METHODS.map(m=>c.methods[m].routes.map(observedRoute).join(' · '))],
      ]);
      const evidence=el(card,'details');el(evidence,'summary','Exact frozen command and release identities');
      table(evidence,['Evidence',...METHODS.map(m=>labels[m])],[['Command SHA-256',...METHODS.map(m=>c.methods[m].command_sha256)],['Fresh release IDs',...METHODS.map(m=>c.methods[m].release_ids.join(' · '))]]);
    }
    find('controls').textContent=`${raw.native_releases} new native releases completed: 72 targeted repeats and ${raw.controls_passed} matched control drops, all control expectations passed. The 4090 ran simulation; the 4070 and Isaac setup were untouched.`;
    find('scope').textContent='The earlier 50-position result remains current 41/50 versus added settings 39/50. This is a targeted development test of two checked alternatives per position. The learned model and live default have not changed.';
    find('proof').textContent=`${raw.checks_count.toLocaleString('en-US')} evidence checks. Report ${raw.provenance.report_sha256}; audit ${raw.provenance.audit_sha256}; contract ${raw.provenance.contract_sha256}; frozen selection ${raw.provenance.selection_sha256}; manifest ${raw.provenance.manifest_sha256}.`;
  }
  return {boardRecontactReady:ready,renderBoardRecontact:render};
})();

// Uncertain flight selection: audited targeted repeats; never a live control.
export const {uncertainFlightReady, renderUncertainFlight} = (() => {
  const VERSION='sircus-uncertain-flight-display-v1', METHODS=['previous','expanded','revised'];
  const labels={previous:'Previous rule',expanded:'Expanded planner',revised:'Revised rule'};
  const sources={current:'Original current-planner shot',expanded:'Original expanded-planner shot'};
  const targets=new Set(['32','43'].map(n=>'confirmed-seed-test-'+n));
  const ids=['03','25','27','28','32','34','38','43'].map(n=>'confirmed-seed-test-'+n);
  const lossIds=new Set(['03','25','27','28','38'].map(n=>'confirmed-seed-test-'+n));
  const hash=h=>typeof h==='string'&&/^[a-f0-9]{64}$/.test(h);
  const count=n=>Number.isInteger(n)&&n>=0;
  const vec=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite);
  const optional=n=>n===null||Number.isFinite(n),cache=new WeakMap();
  const routes=['direct','table_assisted','robot_assisted','mixed_assisted','other_assisted'];
  const reasonLabels={
    supported_challenger_margin_exceeds_threshold_with_unknown_baseline:'Selected the expanded-planner shot: its forecast is supported and its predicted margin exceeds 5 mm. The current-planner forecast is unresolved; it is not treated as a failed shot.',
    positive_corrected_margin_exceeds_checked_baseline:'Selected the added setting: both forecasts were supported, and its predicted margin was positive and more than 5 mm better than the current shot.',
    preserved_baseline_unknown_prediction:'Kept the current checked shot because at least one forecast was incomplete. An uncertain prediction is not enough to choose a replacement.',
    preserved_baseline_nonpositive_challenger:'Kept the current checked shot because the added setting’s predicted flight margin was zero or negative.',
    preserved_baseline_tie_or_insufficient_improvement:'Kept the current checked shot because the added setting did not improve the predicted margin by more than 5 mm.',
  };
  const uncertaintyLabels={
    no_supported_first_top_face_contact:'No supported first contact on the board’s top face was found.',
    no_supported_rim_or_contact_within_horizon:'No rim passage or next contact was resolved within the forecast time window.',
    possible_bucket_contact_before_continued_forecast:'The ball may hit the bucket before the next modeled bounce; the resulting rebound is unknown.',
    board_edge_contact_unmodeled:'A possible board-edge rebound is outside this forecast’s supported geometry.',
    table_edge_contact_unmodeled:'The ball may touch the table edge; that rebound is not modeled.',
    third_board_contact_unmodeled:'A third board contact is predicted; this forecast stops after two.',
    second_table_contact_unmodeled:'A second table contact is predicted; this forecast stops after one.',
    nonfinite_or_invalid_score:'The forecast did not produce a valid numerical score.',
  };
  const reasonText=decision=>Object.hasOwn(reasonLabels,decision.reason)?reasonLabels[decision.reason]:(decision.chosen_source==='current'
    ?'The saved selection kept the current checked shot. A further explanation is not available.'
    :'The saved selection chose the added setting. A further explanation is not available.');
  const uncertaintyText=code=>Object.hasOwn(uncertaintyLabels,code)?uncertaintyLabels[code]:'Part of the flight could not be resolved by this forecast.';
  const predictedRoute=r=>r==='direct'?'Without a table bounce':r==='table'?'Via a table bounce':'No modeled route';
  const observedRoute=r=>({direct:'Board and bucket contacts',table_assisted:'Table-assisted capture',robot_assisted:'Robot-assisted capture',mixed_assisted:'Capture with multiple contact types',other_assisted:'Capture with another contact type'})[r]??'Not captured';
  const validSettings=s=>s&&vec(s.board_center_m,3)&&vec(s.release_ball_center_m,3)
    &&['tilt_deg','drop_gap_m','heading_offset_deg','twist_deg'].every(k=>Number.isFinite(s[k]))&&s.drop_gap_m>0;
  function ready(x){
    if(x?.version!==VERSION||x.status!=='completed'||x.audit_status!=='passed'||x.physics_substeps!==64
      ||x.positions!==8||x.repeats_per_choice!==3||x.native_releases!==90||x.controls_passed!==18
      ||x.training_performed!==false||x.live_default_changed!==false||x.frozen_before_test!==true
      ||!count(x.checks_count)||x.checks_count<1||!['report_sha256','audit_sha256','contract_sha256','manifest_sha256','selection_sha256'].every(k=>hash(x.provenance?.[k]))
      ||x.preceding_summary?.positions!==8||x.preceding_summary?.releases!==24||x.preceding_summary?.captures!==18||x.preceding_summary?.confirmed_positions!==6
      ||x.parent_summary?.positions!==50||x.parent_summary?.current_captures!==41||x.parent_summary?.expanded_captures!==39
      ||!Array.isArray(x.cases)||x.cases.length!==8||new Set(x.cases.map(c=>c.id)).size!==8||!x.cases.every(c=>ids.includes(c.id)))return false;
    const releaseIds=new Set();
    for(const c of x.cases){
      if(!vec(c.bucket_xy_m,2)||c.role!==(lossIds.has(c.id)?'loss':'gained_control')
        ||!['current','expanded'].includes(c.selection?.chosen_source)||typeof c.selection.reason!=='string'
        ||!['current','expanded'].includes(c.previous_selection?.chosen_source)||typeof c.previous_selection.reason!=='string'
        ||!['current','expanded'].every(m=>hash(c.source_commands?.[m])))return false;
      for(const key of ['current','expanded']){
        const p=c.selection.predictions?.[key];
        if(!p||!optional(p.old_score_m)||!optional(p.new_score_m)||!count(p.modeled_board_contacts)
          ||typeof p.supported!=='boolean'||!Array.isArray(p.uncertainty)||!p.uncertainty.every(s=>typeof s==='string')
          ||![null,'direct','table'].includes(p.route))return false;
      }
      for(const m of METHODS){
        const r=c.methods?.[m];
        const source={previous:c.previous_selection.chosen_source,expanded:'expanded',revised:c.selection.chosen_source}[m];
        if(r?.source_method!==source||r.command_sha256!==c.source_commands[source]||r?.attempts!==3||!count(r.captures)||!count(r.invalid_physics)||r.captures+r.invalid_physics>3
          ||!hash(r.command_sha256)||!validSettings(r.settings)||!Array.isArray(r.outcomes)||r.outcomes.length!==3
          ||!r.outcomes.every(v=>typeof v==='boolean')||r.outcomes.filter(Boolean).length!==r.captures
          ||!Array.isArray(r.routes)||r.routes.length!==3||!r.routes.every((route,i)=>r.outcomes[i]?routes.includes(route):route===null)
          ||!Array.isArray(r.release_ids)||r.release_ids.length!==3||!r.release_ids.every(id=>typeof id==='string'&&!releaseIds.has(id)))return false;
        r.release_ids.forEach(id=>releaseIds.add(id));
      }
      for(const method of METHODS)for(const other of METHODS){
        const a=c.methods[method],b=c.methods[other];
        if(a.source_method===b.source_method&&JSON.stringify(a.settings)!==JSON.stringify(b.settings))return false;
      }
    }
    return releaseIds.size===72;
  }
  function render(root,raw){
    root.hidden=raw?.version!==VERSION;if(root.hidden)return;
    const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
    const doc=root.ownerDocument,find=k=>root.querySelector(`[data-uncertain-flight="${k}"]`);
    for(const k of ['counts','positions','cases'])find(k).replaceChildren();
    for(const k of ['status','summary','selection-summary','controls','scope','proof'])find(k).textContent='';
    if(!ready(raw)){
      find('status').textContent=raw.status==='failed'?'Selection test stopped before an audited result.':raw.phase==='waiting_for_4090'?'Last reported: waiting for the RTX 4090.':'Selection test in progress — final repeat counts await independent verification.';
      find('summary').textContent='The existing 50-position result remains 41/50 current versus 39/50 with added settings. No completed selection result is published yet.';
      return;
    }
    const el=(parent,tag,value,cls)=>{const n=doc.createElement(tag);if(value!==undefined)n.textContent=String(value);if(cls)n.className=cls;parent.append(n);return n;};
    const table=(parent,heads,rows)=>{const t=el(parent,'table'),h=el(el(t,'thead'),'tr'),b=el(t,'tbody');heads.forEach(s=>{el(h,'th',s).scope='col';});rows.forEach(row=>{const tr=el(b,'tr');row.forEach((v,i)=>{const cell=el(tr,i?'td':'th',v);if(!i)cell.scope='row';});});};
    const xyz=v=>v.map(n=>(n*1000).toFixed(1)).join(', '),mm=n=>n===null?'Not predicted':(1000*n).toFixed(1),deg=n=>n.toFixed(2);
    const subset=target=>raw.cases.filter(c=>targets.has(c.id)===target),captures=(cases,m)=>cases.reduce((n,c)=>n+c.methods[m].captures,0);
    const positions=(cases,m)=>cases.filter(c=>c.methods[m].captures===3).length;
    find('status').textContent='Targeted test complete · three fresh repeats of every frozen choice · independently checked';
    find('summary').textContent=`Across these eight known positions, the previous rule captured ${captures(raw.cases,'previous')} / 24 fresh drops; the revised rule captured ${captures(raw.cases,'revised')} / 24. The two target positions account for ${captures(subset(true),'revised')} / 6 revised-rule captures; the other six account for ${captures(subset(false),'revised')} / 18.`;
    table(find('counts'),['Group',...METHODS.map(m=>labels[m])],[
      ['Two target positions: captures / 6 drops',...METHODS.map(m=>`${captures(subset(true),m)} / 6`)],
      ['Six preservation positions: captures / 18 drops',...METHODS.map(m=>`${captures(subset(false),m)} / 18`)],
      ['All eight: captures / 24 drops',...METHODS.map(m=>`${captures(raw.cases,m)} / 24`)],
      ['Positions capturing in all 3 repeats',...METHODS.map(m=>`${positions(raw.cases,m)} / 8`)],
      ['Invalid physics',...METHODS.map(m=>raw.cases.reduce((n,c)=>n+c.methods[m].invalid_physics,0))],
    ]);
    const changed=raw.cases.filter(c=>c.previous_selection.chosen_source!==c.selection.chosen_source).length;
    find('selection-summary').textContent=`The revised rule changed the selected checked command at ${changed} / 8 positions and kept it at ${8-changed}. When the current shot’s forecast is unresolved, the new rule may choose the expanded shot only if its forecast is supported and its predicted margin exceeds 5 mm. Selection was frozen before the drops; no new arm configurations were searched.`;
    table(find('positions'),['Case · bucket X, Y (mm)','Group',...METHODS.map(m=>labels[m]),'Previous source → revised source'],raw.cases.map(c=>[
      `${c.id.slice(-2)} · ${xyz(c.bucket_xy_m)}`,targets.has(c.id)?'Target':'Preservation',...METHODS.map(m=>`${c.methods[m].captures} / 3`),`${sources[c.previous_selection.chosen_source]} → ${sources[c.selection.chosen_source]}`,
    ]));
    for(const c of raw.cases){
      const card=el(find('cases'),'details',undefined,'hybrid-miss-case');card.id='uncertain-flight-'+c.id.slice(-2);
      el(card,'summary',`Case ${c.id.slice(-2)} · bucket (${xyz(c.bucket_xy_m)}) mm · revised ${c.methods.revised.captures}/3 · ${c.previous_selection.chosen_source===c.selection.chosen_source?'same checked shot':'selection changed'}`);
      el(card,'p',`Previous rule: ${reasonText(c.previous_selection)}`,'fine');
      el(card,'p',`Revised rule: ${reasonText(c.selection)}`,'scope-note');
      table(card,['Predicted before release','Current checked command','Added-settings checked command'],[
        ['Predicted flight score (mm)',...['current','expanded'].map(m=>mm(c.selection.predictions[m].new_score_m))],
        ['Modeled board contacts',...['current','expanded'].map(m=>c.selection.predictions[m].modeled_board_contacts)],
        ['Predicted route',...['current','expanded'].map(m=>predictedRoute(c.selection.predictions[m].route))],
        ['Forecast supported',...['current','expanded'].map(m=>c.selection.predictions[m].supported?'Yes':'No')],
        ['Remaining uncertainty',...['current','expanded'].map(m=>c.selection.predictions[m].uncertainty.map(uncertaintyText).join(' ')||'None flagged by this model')],
      ]);
      el(card,'p','These are the same flight forecasts used by the previous rule; only the selection rule changed. Scores are predicted clearance margins, not capture probabilities. An unresolved forecast is neither a proven miss nor evidence that the expanded shot is safe.','fine');
      table(card,['Frozen setting',...METHODS.map(m=>labels[m])],[
        ['Commanded board center X, Y, Z (mm)',...METHODS.map(m=>xyz(c.methods[m].settings.board_center_m))],
        ['Ball release center X, Y, Z (mm)',...METHODS.map(m=>xyz(c.methods[m].settings.release_ball_center_m))],
        ['Board tilt from horizontal (°)',...METHODS.map(m=>deg(c.methods[m].settings.tilt_deg))],
        ['Drop gap (mm)',...METHODS.map(m=>mm(c.methods[m].settings.drop_gap_m))],
        ['Board heading offset (°)',...METHODS.map(m=>deg(c.methods[m].settings.heading_offset_deg))],
        ['Board twist (°)',...METHODS.map(m=>deg(c.methods[m].settings.twist_deg))],
        ['Capture by repeat',...METHODS.map(m=>c.methods[m].outcomes.map((ok,i)=>`${i+1}: ${ok?'capture':'no capture'}`).join(' · '))],
        ['Recorded capture routes',...METHODS.map(m=>c.methods[m].routes.map(observedRoute).join(' · '))],
      ]);
      const evidence=el(card,'details');el(evidence,'summary','Exact frozen command and release identities');
      table(evidence,['Evidence',...METHODS.map(m=>labels[m])],[['Command SHA-256',...METHODS.map(m=>c.methods[m].command_sha256)],['Fresh release IDs',...METHODS.map(m=>c.methods[m].release_ids.join(' · '))]]);
    }
    find('controls').textContent=`${raw.native_releases} new native releases completed: 72 targeted repeats and ${raw.controls_passed} matched control drops, all control expectations passed. The 4090 ran simulation; the 4070 and Isaac setup were untouched.`;
    find('scope').textContent='The preceding correction recorded 18/24 captures and 6/8 positions in all three repeats. Those historical results are unchanged. The earlier fresh-position benchmark also remains current 41/50 versus expanded 39/50. This new test revisits eight known positions; it is not a new generalization benchmark. The learned model, forecast, scorer and live default have not changed.';
    find('proof').textContent=`${raw.checks_count.toLocaleString('en-US')} evidence checks. Report ${raw.provenance.report_sha256}; audit ${raw.provenance.audit_sha256}; contract ${raw.provenance.contract_sha256}; frozen selection ${raw.provenance.selection_sha256}; manifest ${raw.provenance.manifest_sha256}.`;
  }
  return {uncertainFlightReady:ready,renderUncertainFlight:render};
})();


// Revised rule comparison: audited fresh positions; never a live control.
export const {revisedRuleComparisonReady, renderRevisedRuleComparison} = (() => {
  const VERSION='sircus-revised-rule-comparison-display-v1', METHODS=['current','revised'];
  const hash=h=>typeof h==='string' && /^[a-f0-9]{64}$/.test(h);
  const integer=n=>Number.isInteger(n) && n>=0;
  const nonnegative=n=>Number.isFinite(n) && n>=0;
  const vector=v=>Array.isArray(v) && v.length===2 && v.every(Number.isFinite);
  const routes=['direct','table_assisted','robot_assisted','mixed_assisted','other_assisted'];
  const routeLabels={direct:'Direct (board / bucket only)',table_assisted:'Table contact',robot_assisted:'Robot contact',mixed_assisted:'Multiple contact types',other_assisted:'Other contact'};
  const outcomes=['capture','flight miss','setup refused','invalid physics'];
  const timingFields=['selection_s','current_decision_s','expanded_decision_s','current_request_s','expanded_request_s','revised_decision_s','revised_request_s','pair_wall_s','pair_planning_wall_s','revised_composite_request_s','lane_request_sum_s'];
  const close=(a,b)=>Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<=1e-8;
  const sourceText=s=>s==='current'?'current-planner shot':s==='expanded'?'expanded-library shot':'no shot selected';
  const reasons={
    only_current_checked:'Only the current search produced a checked shot; that shot was kept.',
    only_expanded_checked:'Only the expanded search produced a checked shot; that shot was selected.',
    neither_checked:'Neither search produced a checked shot, so no ball was released.',
    supported_challenger_margin_exceeds_threshold_with_unknown_baseline:'The current shot’s predicted path was unresolved. The alternative had a supported forecast with more than 5 mm of predicted clearance.',
    positive_corrected_margin_exceeds_checked_baseline:'Both forecasts were supported. The alternative’s predicted margin was positive and more than 5 mm better.',
    preserved_baseline_unknown_prediction:'The comparison did not provide enough supported flight evidence to replace the current checked shot.',
    preserved_baseline_nonpositive_challenger:'The alternative had zero or negative predicted clearance, so the current checked shot was retained.',
    preserved_baseline_tie_or_insufficient_improvement:'The alternative did not improve predicted clearance by more than 5 mm, so the current checked shot was retained.',
  };
  const reasonText=code=>Object.hasOwn(reasons,code)?reasons[code]:'This is the saved choice made before the test drop; no additional explanation is available.';
  const cache=new WeakMap();
  function ready(x){
    if(x?.version!==VERSION || x.status!=='completed' || x.audit_status!=='passed' || x.positions!==50
      || x.physics_substeps!==64 || x.frozen_before_test!==true || x.attempts_per_position!==1
      || x.training_performed!==false || x.live_default_changed!==false
      || x.timing_cost?.shared_current_lane!==true || x.timing_cost?.equal_cpu_cost!==false
      || x.timing_cost?.parallel_lanes!==2 || x.timing_cost?.decision_budget_per_lane_s!==30
      || x.planning_budget_s!==30 || !integer(x.checks_count) || x.checks_count<1
      || !['report_sha256','audit_sha256','contract_sha256','manifest_sha256','selection_sha256'].every(k=>hash(x.provenance?.[k]))
      || !Array.isArray(x.methods) || x.methods.length!==2 || x.methods.map(m=>m.id).sort().join()!==[...METHODS].sort().join()
      || !Array.isArray(x.results) || x.results.length!==50 || !integer(x.native_releases)
      || !nonnegative(x.gpu_wait_s) || !nonnegative(x.gpu_lease_s) || x.gpu_lease_s<=0 || x.controls_passed!==18
      || x.confirmed_settings_count!==22 || !hash(x.confirmed_sources_sha256) || x.methods[0].checkpoint_sha256!==x.methods[1].checkpoint_sha256
      || typeof x.conclusion!=='string' || typeof x.protocol!=='string')return false;
    for(const m of x.methods){
      if(m.attempts!==50 || !hash(m.checkpoint_sha256) || !['captures','releases','setup_rejections','released_misses','invalid_physics'].every(k=>integer(m[k]))
        || m.releases+m.setup_rejections!==50 || m.captures+m.released_misses+m.invalid_physics!==m.releases
        || !['mean','median','p90'].every(k=>nonnegative(m.decision_s?.[k])&&nonnegative(m.request_s?.[k])&&m.request_s[k]>=m.decision_s[k])
        || m.decision_s.p90<m.decision_s.median || m.request_s.p90<m.request_s.median)return false;
    }
    const ids=new Set(),coordinates=new Set(),paired={both:0,current_only:0,revised_only:0,neither:0};
    for(const r of x.results){
      if(typeof r.id!=='string' || ids.has(r.id) || !vector(r.bucket_xy_m) || coordinates.has(JSON.stringify(r.bucket_xy_m)))return false;
      ids.add(r.id);coordinates.add(JSON.stringify(r.bucket_xy_m));
      if(!timingFields.every(k=>nonnegative(r.timing?.[k])))return false;
      for(const method of METHODS){
        const a=r[method];if(!outcomes.includes(a?.outcome)||!nonnegative(a.decision_s)||!nonnegative(a.request_s)||a.request_s<a.decision_s)return false;
        if(a.outcome==='setup refused'?a.source_method!==null:!['current','expanded'].includes(a.source_method))return false;
        if(method==='current'&&a.source_method!==null&&a.source_method!=='current')return false;
        if(!close(a.decision_s,r.timing[method+'_decision_s'])||!close(a.request_s,r.timing[method+'_request_s']))return false;
      }
      if(typeof r.revised.selection_reason!=='string')return false;
      if(!close(r.revised.decision_s,Math.max(r.timing.current_decision_s,r.timing.expanded_decision_s)+r.timing.selection_s)
        ||!close(r.timing.revised_composite_request_s,Math.max(r.timing.current_request_s,r.timing.expanded_request_s)+r.timing.selection_s)
        ||!close(r.revised.request_s,r.timing.pair_wall_s)
        ||!close(r.timing.pair_wall_s,r.timing.pair_planning_wall_s+r.timing.selection_s)
        ||!close(r.timing.lane_request_sum_s,r.timing.current_request_s+r.timing.expanded_request_s)
        ||r.timing.expanded_request_s<r.timing.expanded_decision_s)return false;
      const old=r.current.outcome==='capture',changed=r.revised.outcome==='capture';paired[old&&changed?'both':old?'current_only':changed?'revised_only':'neither']++;
    }
    if(!x.results.every(r=>METHODS.every(k=>r[k].outcome==='capture'?routes.includes(r[k].route):r[k].route===null)))return false;
    if(!x.methods.every(m=>routes.every(route=>integer(m.routes?.[route]) && m.routes[route]===x.results.filter(r=>r[m.id].route===route).length)))return false;
    if(!Object.keys(paired).every(k=>x.paired?.[k]===paired[k]))return false;
    if(!x.methods.every(m=>[['captures','capture'],['released_misses','flight miss'],['setup_rejections','setup refused'],['invalid_physics','invalid physics']].every(([k,o])=>x.results.filter(r=>r[m.id].outcome===o).length===m[k])))return false;
    const stats=values=>{const sorted=[...values].sort((a,b)=>a-b);return {mean:values.reduce((a,b)=>a+b,0)/values.length,median:(sorted[24]+sorted[25])/2,p90:sorted[Math.ceil(.9*sorted.length)-1]};};
    for(const m of x.methods){for(const field of ['decision_s','request_s']){const expected=stats(x.results.map(r=>r[m.id][field]));if(!['mean','median','p90'].every(k=>Math.abs(m[field][k]-expected[k])<=1e-8))return false;}}
    for(const field of ['selection_s','pair_wall_s','revised_composite_request_s','lane_request_sum_s']){const expected=stats(x.results.map(r=>r.timing[field]));if(!['mean','median','p90'].every(k=>close(x.timing_cost[field]?.[k],expected[k])))return false;}
    return x.native_releases===18+x.methods.reduce((n,m)=>n+m.releases,0);
  }
  function render(root,raw){
    root.hidden=raw?.version!==VERSION;if(root.hidden)return;
    const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
    const doc=root.ownerDocument,find=k=>root.querySelector(`[data-revised-rule="${k}"]`),complete=ready(raw);
    for(const k of ['outcomes','routes','times','costs','positions'])find(k).replaceChildren();
    for(const k of ['status','progress','library','paired','timing-note','gpu','conclusion','protocol','proof'])find(k).textContent='';
    const timestamp=Number.isFinite(raw.observed_at_unix)?new Date(raw.observed_at_unix*1000).toLocaleString():null;
    if(!complete){
      find('status').textContent=raw.status==='failed'?'Comparison stopped before an audited result.':raw.queue_expired===true?'GPU queue wait expired before simulation started; a retry is needed.':raw.phase==='waiting_for_4090'?'Last reported: waiting for the RTX 4090.':'Comparison in progress — final capture rates await the independent audit.';
      find('progress').textContent=raw.progress_text??'No final capture counts are published yet.';
      find('gpu').textContent=raw.phase==='waiting_for_4090'&&nonnegative(raw.gpu_wait_s)?`Cumulative GPU queue wait at the recorded update: ${(raw.gpu_wait_s/60).toFixed(1)} min. Existing workloads are not interrupted.`:'';
      find('proof').textContent=timestamp?`Status snapshot recorded ${timestamp}. This is the last reported state, not a live process check.`:'';
      return;
    }
    const element=(parent,tag,value)=>{const node=doc.createElement(tag);if(value!==undefined)node.textContent=String(value);parent.append(node);return node;};
    const table=(slot,headings,rows)=>{const tab=element(find(slot),'table'),head=element(element(tab,'thead'),'tr'),body=element(tab,'tbody');headings.forEach(t=>{element(head,'th',t).scope='col';});for(const row of rows){const tr=element(body,'tr');row.forEach((value,i)=>{const cell=element(tr,i?'td':'th',value);if(!i)cell.scope='row';});}};
    const ordered=METHODS.map(id=>raw.methods.find(m=>m.id===id)),fmt=n=>n.toFixed(2);
    find('status').textContent='50-position comparison complete · native outcomes independently checked';
    find('progress').textContent='Both methods were frozen before these drops. Each had at most one drop at the same 50 new bucket positions. Positions without a checked setup still count among the 50 attempts.';
    find('library').textContent='The revised method keeps the current planner’s checked shot available and also searches the expanded library of 22 confirmed settings. It uses the second-board-contact forecast and revised selection rule. The neural model is unchanged; this is a planner comparison, not new training.';
    table('outcomes',['Result','Current planner','Revised selection rule'],[
      ['Captured and retained',...ordered.map(m=>`${m.captures} / 50 (${(2*m.captures).toFixed(0)}%)`)],
      ['Released balls',...ordered.map(m=>m.releases)],['No checked setup',...ordered.map(m=>m.setup_rejections)],
      ['Released but missed',...ordered.map(m=>m.released_misses)],['Invalid physics',...ordered.map(m=>m.invalid_physics)],
    ]);
    table('routes',['Contacts observed on captured drops','Current planner','Revised selection rule'],routes.map(route=>[routeLabels[route],...ordered.map(m=>m.routes[route])]));
    find('paired').textContent=`Both captured ${raw.paired.both} positions. Revised rule gained ${raw.paired.revised_only}, lost ${raw.paired.current_only}; neither captured ${raw.paired.neither}.`;
    table('times',['Planning time (seconds)','Current planner','Revised selection rule'],[
      ...[['mean','Mean'],['median','Median'],['p90','90th percentile']].map(([key,label])=>[`${label} full request`,...ordered.map(m=>fmt(m.request_s[key]))]),
      ...[['mean','Mean'],['median','Median'],['p90','90th percentile']].map(([key,label])=>[`${label} decision (revised: composite)`,...ordered.map(m=>fmt(m.decision_s[key]))]),
    ]);
    find('timing-note').textContent='The current column measures the current-planner search shared by both methods. The revised method runs two searches concurrently, each with a 30-second decision budget, then chooses between their checked shots. Revised full-request time is the actual elapsed time from starting both searches to finishing selection. Its decision time is a separate composite: the slower search decision plus selection overhead. This uses more CPU work and is not an equal-CPU-cost or independent timing comparison. Timings exclude one-time worker initialization, browser/HTTP, native drops and GPU queue wait. All 50 requests, including setup declines, are counted. The 90th percentile is the time within which 90% of requests finished.';
    table('costs',['Measured revised-method overhead (seconds)','Mean','Median','90th percentile'],[
      ['Flight forecast and selection',...['mean','median','p90'].map(k=>fmt(raw.timing_cost.selection_s[k]))],
      ['Complete pair elapsed time',...['mean','median','p90'].map(k=>fmt(raw.timing_cost.pair_wall_s[k]))],
      ['Slower search request + selection (composite)',...['mean','median','p90'].map(k=>fmt(raw.timing_cost.revised_composite_request_s[k]))],
      ['Sum of both search request durations',...['mean','median','p90'].map(k=>fmt(raw.timing_cost.lane_request_sum_s[k]))],
    ]);
    find('gpu').textContent=`GPU queue wait: ${(raw.gpu_wait_s/60).toFixed(1)} min, separate from planning. Native execution lease: ${(raw.gpu_lease_s/60).toFixed(1)} min. ${raw.native_releases} native releases including all 18 passed controls; ${raw.checks_count.toLocaleString()} evidence checks.`;
    find('conclusion').textContent=raw.conclusion;
    find('protocol').textContent=raw.protocol;
    for(const r of raw.results){
      const coordinate=r.bucket_xy_m.map(n=>(n*1000).toFixed(1)).join(', ');
      const detail=element(find('positions'),'details');
      element(detail,'summary',`${coordinate} mm — current: ${r.current.outcome}; revised: ${r.revised.outcome}`);
      for(const method of METHODS){const a=r[method];element(detail,'p',`${method==='current'?'Current planner':'Revised selection rule'}: ${a.outcome}${a.route?`; ${routeLabels[a.route]}`:''}. Source: ${sourceText(a.source_method)}. Decision ${fmt(a.decision_s)} s; full request ${fmt(a.request_s)} s.`);}
      element(detail,'p',reasonText(r.revised.selection_reason));
    }
    find('proof').textContent=`Report ${raw.provenance.report_sha256}. Independent audit ${raw.provenance.audit_sha256}. Frozen contract ${raw.provenance.contract_sha256}. Evidence manifest ${raw.provenance.manifest_sha256}. Frozen selections ${raw.provenance.selection_sha256}. Confirmed sources ${raw.confirmed_sources_sha256}.`;
  }
  return {revisedRuleComparisonReady:ready,renderRevisedRuleComparison:render};
})();

// Revised interactive planner: audited HTTP acceptance; never a live control.
export const {revisedRuleInteractiveReady, renderRevisedRuleInteractive} = (() => {
  const VERSION='sircus-revised-interactive-display-v1',METHODS=['hybrid','revised'];
  const labels={hybrid:'Current planner · fallback',revised:'Revised planner'};
  const integer=v=>Number.isInteger(v)&&v>=0,seconds=v=>Number.isFinite(v)&&v>=0;
  const hash=v=>typeof v==='string'&&/^[a-f0-9]{64}$/.test(v),close=(a,b)=>Number.isFinite(a)&&Math.abs(a-b)<1e-8;
  const stats=values=>{const a=values.slice().sort((a,b)=>a-b),n=a.length;return n?{samples:n,mean_s:a.reduce((x,y)=>x+y,0)/n,median_s:n%2?a[(n-1)/2]:(a[n/2-1]+a[n/2])/2,p90_s:a[Math.ceil(.9*n)-1],max_s:a[n-1]}:{samples:0};};
  const timingMatches=(raw,values)=>{const expected=stats(values);return raw&&Object.keys(expected).every(k=>close(raw[k],expected[k]));};
  function ready(x){
    if(x?.version!==VERSION||x.status!=='completed'||x.audit_status!=='passed'||x.positions!==10||x.attempts_per_method_per_position!==1
      ||x.physics_substeps!==64||x.training_performed!==false||x.controls_inherited!==18||x.controls_new!==0
      ||!integer(x.checks_count)||x.checks_count===0||!integer(x.native_releases)||x.native_releases>20
      ||!Array.isArray(x.results)||x.results.length!==20||!['report_sha256','audit_sha256','positions_sha256','results_sha256','source_sha256','prior_report_sha256','prior_audit_sha256'].every(k=>hash(x.provenance?.[k])))return false;
    const ids=new Set(),positions=new Map();
    for(const r of x.results){
      if(typeof r.case!=='string'||!METHODS.includes(r.planner)||ids.has(`${r.case}/${r.planner}`)||typeof r.region!=='string'
        ||!Array.isArray(r.bucket_xy_m)||r.bucket_xy_m.length!==2||!r.bucket_xy_m.every(Number.isFinite)
        ||!['capture','flight miss','setup refused','invalid physics'].includes(r.outcome)||r.capture!==(r.outcome==='capture')
        ||!seconds(r.planning_s)||!seconds(r.backend_s)
        ||!['current','expanded',null].includes(r.source_method)||![null,undefined].includes(r.reason)&&typeof r.reason!=='string')return false;
      const old=positions.get(r.case),key=JSON.stringify(r.bucket_xy_m);
      if(old&&old!==key)return false;positions.set(r.case,key);ids.add(`${r.case}/${r.planner}`);
      if(r.outcome==='setup refused'){if(r.source_method!==null||r.drop_s!==null||r.retention_s!==null||r.route!==null)return false;}
      else if(!seconds(r.drop_s)||!seconds(r.retention_s)||r.source_method===null||r.planner==='hybrid'&&r.source_method!=='current')return false;
      if(r.capture&&(r.retention_s<1-1e-12||typeof r.route!=='string'))return false;
      if(!r.capture&&r.route!==null)return false;
    }
    if(positions.size!==10||new Set(positions.values()).size!==10)return false;
    let releases=0;
    for(const m of METHODS){
      const a=x.methods?.[m],rows=x.results.filter(r=>r.planner===m),released=rows.filter(r=>r.outcome!=='setup refused');
      if(rows.length!==10||!a||a.positions!==10||a.completed!==10||a.failed!==0
        ||a.captures!==rows.filter(r=>r.capture).length||a.releases!==released.length||a.capture_rate!==a.captures/10
        ||a.setup_rejections!==10-released.length||a.flight_misses!==rows.filter(r=>r.outcome==='flight miss').length
        ||a.invalid_physics!==rows.filter(r=>r.outcome==='invalid physics').length
        ||!timingMatches(a.planning,rows.map(r=>r.planning_s))||!timingMatches(a.backend_request,rows.map(r=>r.backend_s))
        ||!timingMatches(a.drop,released.map(r=>r.drop_s)))return false;
      releases+=released.length;
    }
    const paired={both:0,current_only:0,revised_only:0,neither:0};
    for(const id of positions.keys()){const [a,b]=METHODS.map(m=>x.results.find(r=>r.case===id&&r.planner===m).capture);paired[a&&b?'both':a?'current_only':b?'revised_only':'neither']++;}
    return releases===x.native_releases&&Object.keys(paired).every(k=>x.paired?.[k]===paired[k]);
  }
  const cache=new WeakMap();
  function render(root,raw){
    root.hidden=raw?.version!==VERSION;if(root.hidden)return;
    const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
    const find=k=>root.querySelector(`[data-revised-interactive="${k}"]`),doc=root.ownerDocument;
    for(const k of ['counts','timing','positions'])find(k).replaceChildren();
    for(const k of ['status','summary','paired','scope','proof'])find(k).textContent='';
    if(!ready(raw)){find('status').textContent='Interactive acceptance results await a completed independent audit.';return;}
    const el=(parent,tag,text)=>{const n=doc.createElement(tag);if(text!==undefined)n.textContent=String(text);parent.append(n);return n;};
    const table=(slot,heads,rows)=>{const t=el(find(slot),'table'),h=el(el(t,'thead'),'tr'),b=el(t,'tbody');heads.forEach(s=>{el(h,'th',s).scope='col';});rows.forEach(row=>{const tr=el(b,'tr');row.forEach((s,i)=>{const c=el(tr,i?'td':'th',s);if(!i)c.scope='row';});});};
    const fmt=n=>Number.isFinite(n)?n.toFixed(2):'Not measured';
    find('status').textContent='Interactive API test complete · 10 new bucket positions · independently checked';
    find('summary').textContent=`The revised planner captured ${raw.methods.revised.captures}/10 first drops; the current fallback captured ${raw.methods.hybrid.captures}/10. Each planner made its own request at each position, then used that exact preview for one drop. No settings were learned from these test drops.`;
    table('counts',['Result',...METHODS.map(m=>labels[m])],[
      ['Captures / 10 requested positions',...METHODS.map(m=>`${raw.methods[m].captures} / 10`)],
      ['No checked setup found',...METHODS.map(m=>raw.methods[m].setup_rejections)],
      ['Released but not captured',...METHODS.map(m=>raw.methods[m].flight_misses)],
      ['Invalid simulation (counted as failure)',...METHODS.map(m=>raw.methods[m].invalid_physics)],
    ]);
    find('paired').textContent=`Both captured at ${raw.paired.both} positions; revised alone captured at ${raw.paired.revised_only}; current alone at ${raw.paired.current_only}; neither at ${raw.paired.neither}. These are ten integration checks, not proof of capture everywhere on the table.`;
    table('timing',['Time in seconds',...METHODS.map(m=>labels[m])],[
      ['Mean HTTP wait for plan',...METHODS.map(m=>fmt(raw.methods[m].planning.mean_s))],
      ['Median HTTP wait for plan',...METHODS.map(m=>fmt(raw.methods[m].planning.median_s))],
      ['90th percentile HTTP wait for plan',...METHODS.map(m=>fmt(raw.methods[m].planning.p90_s))],
      ['Mean server planning time',...METHODS.map(m=>fmt(raw.methods[m].backend_request.mean_s))],
      ['Mean wait for simulated drop',...METHODS.map(m=>fmt(raw.methods[m].drop.mean_s))],
    ]);
    const cases=[...new Set(raw.results.map(r=>r.case))];
    table('positions',['Bucket X, Y (mm)','Current fallback','Revised planner','Revised shot source','HTTP plan wait · current / revised (s)'],cases.map(id=>{
      const [a,b]=METHODS.map(m=>raw.results.find(r=>r.case===id&&r.planner===m));
      return [a.bucket_xy_m.map(n=>(n*1000).toFixed(1)).join(', '),a.outcome,b.outcome,b.source_method==='current'?'Current checked shot':b.source_method==='expanded'?'Expanded-library shot':'No shot',`${fmt(a.planning_s)} / ${fmt(b.planning_s)}`];
    }));
    find('scope').textContent=`${raw.native_releases} new drops at 64 substeps. The 18 matched controls belong to the preceding audited benchmark; they were not rerun here. Requests ran sequentially with alternating method order. Revised planning uses two CPU searches, so this is not an equal-compute comparison. Arms stay at checked endpoints during ball flight; no driven-arm motion, camera perception or hardware is tested. The earlier 50-position results and all videos are unchanged.`;
    find('proof').textContent=`${raw.checks_count.toLocaleString()} independent evidence checks. Report ${raw.provenance.report_sha256}; audit ${raw.provenance.audit_sha256}; frozen positions ${raw.provenance.positions_sha256}; measured results ${raw.provenance.results_sha256}; source ${raw.provenance.source_sha256}.`;
  }
  return {revisedRuleInteractiveReady:ready,renderRevisedRuleInteractive:render};
})();

// Measured driven-arm replay. This validates recorded samples; it never plans or simulates.
export function measuredMotionTrace(value) {
  const trace=value?.motion_trace;
  if(trace?.version!=='sircus-driven-motion-trace-v1'||typeof trace.released!=='boolean'
    ||!Array.isArray(trace.frames)||trace.frames.length<2)return null;
  if(trace.released?!Number.isFinite(trace.release_time):trace.release_time!==null)return null;
  if(value.capture===true&&!trace.released)return null;
  let previous=-Infinity,lengths=null;
  for(const frame of trace.frames){
    if(!Number.isFinite(frame.time)||frame.time<0||frame.time<=previous||typeof frame.phase!=='string'||!frame.phase.trim()
      ||!vector(frame.ball,3)||!vector(frame.board_center_m,3)||!vector(frame.board_quaternion_wxyz,4)
      ||Math.abs(Math.hypot(...frame.board_quaternion_wxyz)-1)>1e-3
      ||!['q10','q14'].every(k=>Array.isArray(frame[k])&&frame[k].length>0&&frame[k].every(Number.isFinite))
      ||!['link_positions10','link_positions14'].every(k=>Array.isArray(frame[k])&&frame[k].length>=2&&frame[k].every(p=>vector(p,3))))return null;
    const sizes=['q10','q14','link_positions10','link_positions14'].map(k=>frame[k].length);
    if(lengths&&sizes.some((size,i)=>size!==lengths[i]))return null;
    lengths=sizes;previous=frame.time;
  }
  if(trace.released&&(trace.release_time<trace.frames[0].time||trace.release_time>trace.frames.at(-1).time))return null;
  return trace;
}

// Replay uses the last measured sample at or before the requested time. No invented arm poses.
export function measuredMotionFrame(trace,time) {
  if(!trace?.frames?.length||!Number.isFinite(time))return null;
  let low=0,high=trace.frames.length-1;
  while(low<high){const mid=Math.ceil((low+high)/2);if(trace.frames[mid].time<=time)low=mid;else high=mid-1;}
  return trace.frames[low];
}

export function measuredMotionMarkers(value) {
  const trace=measuredMotionTrace(value);if(!trace)return [];
  const names={home:'Home',approach:'Arm approach',settle:'Wait / settling',release_blocked:'Release withheld',flight:'Ball flight'};
  const markers=[];let phase=null;
  for(const frame of trace.frames)if(frame.phase!==phase){
    phase=frame.phase;markers.push({time:frame.time,label:Object.hasOwn(names,phase)?names[phase]:`Measured phase: ${phase.replaceAll('_',' ')}`});
  }
  if(trace.released)markers.push({time:trace.release_time,label:'Release ball'});
  return markers.sort((a,b)=>a.time-b.time);
}

export function motionMeasurementRows(value) {
  const rows=[];
  for(const [key,label] of [['approach_duration_s','Approach duration'],['settling_duration_s','Wait after planned arrival (includes batch synchronization)']])
    if(Number.isFinite(value?.[key])&&value[key]>=0)rows.push([label,`${value[key].toFixed(2)} s`]);
  const gate=value?.settle_gate;
  for(const [key,label,scale,unit] of [
    ['joint_error_rad','Largest joint error',180/Math.PI,'°'],['joint_velocity_rad_s','Largest joint speed',180/Math.PI,'°/s'],
    ['board_position_error_m','Board position error',1000,'mm'],['dropper_position_error_m','Dropper position error',1000,'mm'],
    ['board_rotation_error_rad','Board orientation error',180/Math.PI,'°'],['dropper_rotation_error_rad','Dropper orientation error',180/Math.PI,'°'],
  ])if(Number.isFinite(gate?.[key])&&gate[key]>=0)rows.push([label,`${(gate[key]*scale).toFixed(2)} ${unit}`]);
  return rows;
}

export function drivenReplayPointer(row) {
  return !!row && typeof row.replay_url==='string' && (/^\/api\/driven-replays\/[a-zA-Z0-9_-]{1,120}$/.test(row.replay_url)
    || /^\/api\/driven-(?:recovery|last-miss|fresh50)-replays\/[a-z0-9][a-z0-9-]{0,79}$/.test(row.replay_url))
    && typeof row.replay_sha256==='string' && /^[a-f0-9]{64}$/.test(row.replay_sha256);
}

export function drivenReplayMatches(row,value) {
  if(!value||!sameXY(value.bucket_xy_m,row.bucket_xy_m)||value.capture!==row.capture||value.provenance?.substeps!==64
    ||!['completed','blocked'].includes(value.status))return false;
  if(row.mode==='driven')return measuredMotionTrace(value)?.released===row.released
    && (!row.released || value.status==='completed');
  return row.mode==='held' && value.status==='completed' && row.released===true
    && hasNativePreview({...value,status:'feasible'}) && Array.isArray(value.trajectory) && value.trajectory.length>1
    && value.trajectory.every((frame,i)=>Number.isFinite(frame.time)&&frame.time>=0&&vector(frame.ball,3)&&(!i||frame.time>value.trajectory[i-1].time));
}

// Called only by an explicit replay click. Never attach these large frames to the polled report.
export async function loadDrivenReplay(row,{fetcher=globalThis.fetch,subtle=globalThis.crypto?.subtle,signal}={}) {
  if(row?.replay){if(!drivenReplayMatches(row,row.replay))throw Error('Recorded replay does not match the audited result.');return row.replay;}
  if(!drivenReplayPointer(row))throw Error('No valid local replay file is available.');
  if(!subtle?.digest)throw Error('This browser cannot verify the recorded replay checksum.');
  const response=await fetcher(row.replay_url,{method:'GET',cache:'no-store',credentials:'same-origin',redirect:'error',signal});
  if(!response.ok)throw Error('Recorded replay could not be loaded.');
  const declared=Number(response.headers?.get('Content-Length'));
  if(Number.isFinite(declared)&&declared>64*1024*1024)throw Error('Recorded replay is too large to display.');
  const bytes=await response.arrayBuffer();
  if(!bytes.byteLength||bytes.byteLength>64*1024*1024)throw Error('Recorded replay has an invalid size.');
  const digest=[...new Uint8Array(await subtle.digest('SHA-256',bytes))].map(byte=>byte.toString(16).padStart(2,'0')).join('');
  if(digest!==row.replay_sha256)throw Error('Recorded replay checksum does not match the audited file.');
  let value;
  try{value=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes));}catch{throw Error('Recorded replay is not valid JSON.');}
  if(!drivenReplayMatches(row,value))throw Error('Recorded replay does not match the target, outcome or measured motion.');
  return value;
}

export const {drivenMotionComparisonReady,renderDrivenMotionComparison}=(()=>{
  const VERSION='sircus-driven-motion-comparison-display-v1',MODES=['held','driven'];
  const hash=v=>typeof v==='string'&&/^[a-f0-9]{64}$/.test(v);
  const labels={held:'Held endpoints',driven:'Driven paths + settling'};
  function ready(x){
    if(x?.version!==VERSION||x.status!=='completed'||x.audit_status!=='passed'||x.positions!==10||x.physics_substeps!==64
      ||x.training_performed!==false||!Number.isInteger(x.checks_count)||x.checks_count<1
      ||!Array.isArray(x.results)||x.results.length!==20
      ||!['report_sha256','audit_sha256','positions_sha256','source_sha256'].every(k=>hash(x.provenance?.[k])))return false;
    const seen=new Set(),positions=new Map();
    for(const r of x.results){
      if(typeof r.case!=='string'||!r.case||!MODES.includes(r.mode)||seen.has(`${r.case}/${r.mode}`)||!vector(r.bucket_xy_m,2)
        ||!hash(r.shot_sha256)||typeof r.capture!=='boolean'||typeof r.released!=='boolean'
        ||!Number.isFinite(r.retention_s)||r.retention_s<0||typeof r.outcome!=='string'||!r.outcome
        ||!Number.isFinite(r.duration_s)||r.duration_s<0||r.capture&&(!r.released||r.retention_s<1-1e-12)
        ||!r.released&&(r.capture||r.retention_s!==0))return false;
      const signature=JSON.stringify([r.bucket_xy_m,r.shot_sha256]);
      if(positions.has(r.case)&&positions.get(r.case)!==signature)return false;
      positions.set(r.case,signature);seen.add(`${r.case}/${r.mode}`);
    }
    return positions.size===10&&new Set(x.results.map(r=>JSON.stringify(r.bucket_xy_m))).size===10;
  }
  function outcome(r){return !r.released?'Not released':r.capture?'Capture':r.outcome==='invalid_physics'?'Invalid physics':'Released · no capture';}
  const replayReady=row=>row.replay?drivenReplayMatches(row,row.replay):drivenReplayPointer(row);
  const cache=new WeakMap();
  function render(root,raw,onReplay){
    if(!root)return;root.hidden=raw?.version!==VERSION;if(root.hidden)return;
    const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
    const find=k=>root.querySelector(`[data-driven-motion="${k}"]`),doc=root.ownerDocument;
    for(const k of ['counts','positions'])find(k).replaceChildren();
    for(const k of ['status','summary','scope','proof'])find(k).textContent='';
    if(!ready(raw)){find('status').textContent='Driven-motion comparison is pending its completed independent audit.';return;}
    const el=(parent,tag,text)=>{const n=doc.createElement(tag);if(text!==undefined)n.textContent=String(text);parent.append(n);return n;};
    const table=(slot,heads,rows)=>{const t=el(find(slot),'table'),h=el(el(t,'thead'),'tr'),b=el(t,'tbody');heads.forEach(s=>{el(h,'th',s).scope='col';});rows.forEach(row=>{const tr=el(b,'tr');row.forEach((s,i)=>{const c=el(tr,i?'td':'th');if(typeof s==='function')s(c);else c.textContent=String(s);if(!i)c.scope='row';});});};
    const rows=m=>raw.results.filter(r=>r.mode===m),n=(m,test)=>rows(m).filter(test).length;
    const counts=Object.fromEntries(MODES.map(m=>[m,n(m,r=>r.capture)]));
    find('status').textContent='Same ten bucket positions · same selected shots · 64 substeps · audit passed';
    find('summary').textContent=`Holding the arms at their checked final poses captured ${counts.held}/10. Driving both arms along their checked paths, waiting for settling, then releasing captured ${counts.driven}/10. A refused release counts as an unsuccessful attempt. No new model was trained.`;
    table('counts',['Result',...MODES.map(m=>labels[m])],[
      ['Captures / 10 requested shots',...MODES.map(m=>`${counts[m]} / 10`)],
      ['Released',...MODES.map(m=>n(m,r=>r.released))],
      ['Not released',...MODES.map(m=>n(m,r=>!r.released))],
      ['Released without capture',...MODES.map(m=>n(m,r=>r.released&&!r.capture))],
      ['Mean simulated sequence (s)',...MODES.map(m=>(rows(m).reduce((s,r)=>s+r.duration_s,0)/10).toFixed(2))],
    ]);
    const replayButton=(row)=>(cell)=>{
      el(cell,'span',outcome(row));
      if(typeof onReplay==='function'&&replayReady(row)){
        const button=el(cell,'button',row.mode==='driven'?'Replay full motion':'Replay held shot');button.type='button';button.className='quiet';
        button.onclick=()=>onReplay(row);
      }
      if(!row.released)el(cell,'small',` · ${(row.reason||'Settling or motion validation did not permit release.').replaceAll('_',' ')}`);
      const measured=motionMeasurementRows(row.replay||row);
      if(measured.length){const details=el(cell,'details');el(details,'summary','Motion time and final settling errors');for(const [label,value] of measured)el(details,'p',`${label}: ${value}`);}
    };
    table('positions',['Bucket X, Y (mm)','Held endpoints','Driven motion'],[...new Set(raw.results.map(r=>r.case))].map(id=>{
      const [held,driven]=MODES.map(m=>raw.results.find(r=>r.case===id&&r.mode===m));
      return [held.bucket_xy_m.map(v=>(v*1000).toFixed(1)).join(', '),replayButton(held),replayButton(driven)];
    }));
    find('scope').textContent='The previous interactive acceptance result remains 9/10 and is shown below as historical evidence. This paired test isolates actual arm movement using the same ten targets and shot settings. Full-motion playback uses measured joint/link and board poses, including settling and ball flight; simplified meshes are a viewer, not a new simulation. A kinematically carried ball during setup is not a tested grasp or pickup. No camera perception or physical robot is involved.';
    find('proof').textContent=`${raw.checks_count.toLocaleString()} independent checks. Report ${raw.provenance.report_sha256}; audit ${raw.provenance.audit_sha256}; positions ${raw.provenance.positions_sha256}; source ${raw.provenance.source_sha256}.`;
  }
  return {drivenMotionComparisonReady:ready,renderDrivenMotionComparison:render};
})();

// Audited correction search at two known targets. Never starts planning or a new drop.
function createDrivenRecoveryPanel(config){
  const VERSION=config.version,TARGETS=config.targets;
  const CONTROL_CASES=new Set(config.controls),KINDS=new Set(['search','original','preservation','confirmation']);
  const hash=value=>typeof value==='string'&&/^[a-f0-9]{64}$/.test(value);
  const safeId=value=>typeof value==='string'&&/^[a-z0-9][a-z0-9-]{0,79}$/.test(value);
  const finite=value=>Number.isFinite(value);
  function parametersValid(p){
    if(!p||!vector(p.board_center_m,3)||!vector(p.release_center_m,3)
      ||!['board_tilt_deg','drop_gap_m','board_heading_offset_deg','board_twist_deg'].every(k=>finite(p[k]))||p.drop_gap_m<=0)return false;
    return ['q10_rad','q14_rad'].every(k=>p[k]===undefined||p[k]===null||vector(p[k],6))
      &&['board_quaternion_wxyz','dropper_quaternion_wxyz'].every(k=>p[k]===undefined||p[k]===null||vector(p[k],4)&&Math.abs(Math.hypot(...p[k])-1)<1e-3);
  }
  function sameSettings(a,b){
    return ['board_center_m','release_center_m'].every(k=>a[k].every((v,i)=>Math.abs(v-b[k][i])<1e-12))
      &&['board_tilt_deg','drop_gap_m','board_heading_offset_deg','board_twist_deg'].every(k=>Math.abs(a[k]-b[k])<1e-12)
      &&['q10_rad','q14_rad','board_quaternion_wxyz','dropper_quaternion_wxyz'].every(k=>a[k]===undefined||a[k]===null||Array.isArray(b[k])&&a[k].every((v,i)=>Math.abs(v-b[k][i])<1e-12));
  }
  function ready(raw){
    if(raw?.version!==VERSION||raw.status!=='completed'||raw.audit_status!=='passed'||!['search','confirmation'].includes(raw.phase)
      ||raw.physics_substeps!==64||raw.training_performed!==false||raw.promoted!==false
      ||!Number.isInteger(raw.checks_count)||raw.checks_count<1||!Array.isArray(raw.results)||!raw.results.length
      ||!['report_sha256','audit_sha256','contract_sha256','replay_manifest_sha256'].every(k=>hash(raw.provenance?.[k])))return false;
    if(config.requireMetadata&&(JSON.stringify(raw.target_cases)!==JSON.stringify(TARGETS)||JSON.stringify(raw.preservation_cases)!==JSON.stringify(config.controls)))return false;
    const ids=new Set(),targets=new Map();
    for(const row of raw.results){
      if(!safeId(row.id)||ids.has(row.id)||!KINDS.has(row.kind)||!['search','confirmation'].includes(row.stage)
        ||raw.phase==='search'&&row.stage!=='search'||!vector(row.bucket_xy_m,2)||!parametersValid(row.parameters)
        ||!['admitted','released','capture','invalid_physics'].every(k=>typeof row[k]==='boolean')
        ||!finite(row.retention_s)||row.retention_s<0||typeof row.outcome!=='string'||!row.outcome
        ||row.reason!==null&&row.reason!==undefined&&typeof row.reason!=='string'
        ||row.repeat!==null&&row.repeat!==undefined&&(!Number.isInteger(row.repeat)||row.repeat<0)
        ||row.released&&!row.admitted||row.capture&&(!row.released||row.invalid_physics||row.retention_s<1-1e-12)
        ||!row.released&&(row.capture||row.retention_s!==0||row.invalid_physics))return false;
      if(row.kind==='preservation'){
        if(!CONTROL_CASES.has(row.case))return false;
      }else if(!TARGETS.includes(row.case)&&!(config.knownMissCases.includes(row.case)&&row.kind==='original'))return false;
      if(row.kind==='search'&&row.stage!=='search'||row.kind==='confirmation'&&row.stage!=='confirmation')return false;
      const prior=targets.get(row.case);if(prior&&!sameXY(prior,row.bucket_xy_m))return false;
      targets.set(row.case,row.bucket_xy_m);ids.add(row.id);
      if(row.replay_url!==undefined&&row.replay_url!==null
        &&(!row.admitted||!drivenReplayPointer(row)||!row.replay_url.startsWith(config.replayPrefix)))return false;
    }
    const repeatIndices=new Map();
    for(const row of raw.results.filter(r=>r.kind==='confirmation')){
      if(!Number.isInteger(row.repeat)||row.repeat<1||row.repeat>3)return false;
      const indices=repeatIndices.get(row.parent_id)||new Set();if(indices.has(row.repeat))return false;
      indices.add(row.repeat);repeatIndices.set(row.parent_id,indices);
      const parent=raw.results.find(r=>r.id===row.parent_id);
      if(!parent||parent.kind!=='search'||!parent.capture||parent.case!==row.case||!sameSettings(parent.parameters,row.parameters))return false;
    }
    for(const kind of ['original','preservation'])for(const row of raw.results.filter(r=>r.kind===kind)){
      const reference=raw.results.find(r=>r.kind===kind&&r.case===row.case);
      if(!sameSettings(reference.parameters,row.parameters))return false;
    }
    return TARGETS.every(id=>raw.results.some(r=>r.case===id&&r.kind==='original'&&r.stage==='search'));
  }
  const count=(rows,test)=>rows.filter(test).length;
  const outcome=row=>!row.admitted?'Setup declined':!row.released?'Release withheld':row.invalid_physics?'Invalid physics':row.capture?'Capture':'Released · no capture';
  const fraction=rows=>rows.length?`${count(rows,r=>r.capture)} / ${rows.length}`:'Not run';
  const cache=new WeakMap();
  function render(root,raw,onReplay){
    if(!root)return;root.hidden=raw?.version!==VERSION;if(root.hidden)return;
    const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
    const find=k=>root.querySelector(`[${config.attribute}="${k}"]`),doc=root.ownerDocument;
    for(const k of ['targets','repeats','controls','attempts'])find(k).replaceChildren();
    for(const k of ['status','summary','controls-summary','known-miss','scope','proof'])find(k).textContent='';
    if(!ready(raw)){find('status').textContent='Recovery results await complete, independently audited evidence.';return;}
    const el=(parent,tag,text)=>{const n=doc.createElement(tag);if(text!==undefined)n.textContent=String(text);parent.append(n);return n;};
    const table=(slot,head,rows)=>{const t=el(find(slot),'table'),h=el(el(t,'thead'),'tr'),b=el(t,'tbody');head.forEach(s=>{el(h,'th',s).scope='col';});rows.forEach(row=>{const tr=el(b,'tr');row.forEach((s,i)=>{const c=el(tr,i?'td':'th');if(typeof s==='function')s(c);else c.textContent=String(s);if(!i)c.scope='row';});});};
    const rows=raw.results,search=rows.filter(r=>r.kind==='search'),repeat=rows.filter(r=>r.kind==='confirmation'),controls=rows.filter(r=>r.kind==='preservation');
    const groups=[...new Set(repeat.map(r=>r.parent_id))].map(id=>({id,rows:repeat.filter(r=>r.parent_id===id)}));
    const passed=groups.filter(group=>group.rows.length===3&&group.rows.every(r=>r.capture));
    const recovered=new Set(passed.map(group=>group.rows[0].case));
    find('status').textContent=`${raw.phase==='search'?'Search audited · fresh confirmation pending':'Search and fresh confirmation audited'} · 64 substeps · no model training`;
    find('summary').textContent=`${search.length} ${config.searchCountNoun} were requested at ${config.targetDescription}. ${count(search,r=>r.capture)} captured during search; ${count(search,r=>!r.admitted)} were declined at setup and ${count(search,r=>r.admitted&&!r.released)} were not released. ${passed.length} ${passed.length===1?'setting passed':'settings passed'} all three fresh repeats, covering ${recovered.size}/${TARGETS.length} target positions. Search successes and fresh confirmation are shown separately.`;
    table('targets',['Case · bucket X, Y (mm)','Original · initial',config.searchColumn,'Corrected settings · fresh repeats','Original · fresh controls'],TARGETS.map(id=>{
      const target=rows.find(r=>r.case===id),at=rows.filter(r=>r.case===id);
      return [`${id} · ${target.bucket_xy_m.map(v=>(v*1000).toFixed(1)).join(', ')}`,fraction(at.filter(r=>r.kind==='original'&&r.stage==='search')),fraction(at.filter(r=>r.kind==='search')),fraction(at.filter(r=>r.kind==='confirmation')),fraction(at.filter(r=>r.kind==='original'&&r.stage==='confirmation'))];
    }));
    const settings=row=>cell=>{
      const p=row.parameters;el(cell,'span',`${(p.board_center_m[2]*1000).toFixed(1)} mm board · ${p.board_tilt_deg.toFixed(2)}° tilt · ${(p.drop_gap_m*1000).toFixed(1)} mm gap`);
      const details=el(cell,'details');el(details,'summary','Exact requested setup (SI units)');el(details,'pre',JSON.stringify({bucket_xy_m:row.bucket_xy_m,...p},null,2));
    };
    const firstRepeat=records=>[...records].sort((a,b)=>(a.repeat??0)-(b.repeat??0)||a.id.localeCompare(b.id))[0];
    const replayChoice=(row,label)=>cell=>{
      if(!row){el(cell,'span','No fresh control recorded');return;}
      el(cell,'p',`Fresh repeat ${row.repeat} · ${outcome(row)}`);
      if(typeof onReplay==='function'&&row.replay_url&&drivenReplayPointer(row)){
        const button=el(cell,'button',label);button.type='button';button.onclick=()=>onReplay({...row,mode:'driven'});
      }else el(cell,'span','Recording unavailable');
    };
    if(groups.length)table('repeats',['Case / source setting','Fresh captures / repeats','Requested setting','Before · unchanged original','After · corrected setting'],groups.map(group=>{
      const corrected=firstRepeat(group.rows),original=firstRepeat(rows.filter(r=>r.case===corrected.case&&r.kind==='original'&&r.stage==='confirmation'));
      return [`${corrected.case} / ${group.id}`,fraction(group.rows),settings(corrected),
        replayChoice(original,original?.released&&!original.capture&&!original.invalid_physics?'Replay original miss':'Replay original control'),replayChoice(corrected,'Replay corrected shot')];
    }));
    else el(find('repeats'),'p','No fresh repeats are recorded yet. A search capture alone is not repeatability evidence.');
    const preservedPositions=new Set(controls.map(r=>r.case));
    find('controls-summary').textContent=`The ${config.controlWord} previously successful positions are a separate preservation check: ${preservedPositions.size}/${CONTROL_CASES.size} positions tested, ${fraction(controls)} captures across recorded stages. Initial checks: ${fraction(controls.filter(r=>r.stage==='search'))}; fresh checks: ${fraction(controls.filter(r=>r.stage==='confirmation'))}. These drops do not count toward ${config.recoveryDescription}.`;
    table('controls',['Preserved case · bucket X, Y (mm)','Initial checks','Fresh checks','Setup declines','Release withheld','Invalid physics'],[...preservedPositions].sort().map(id=>{
      const a=controls.filter(r=>r.case===id);return [`${id} · ${a[0].bucket_xy_m.map(v=>(v*1000).toFixed(1)).join(', ')}`,fraction(a.filter(r=>r.stage==='search')),fraction(a.filter(r=>r.stage==='confirmation')),count(a,r=>!r.admitted),count(a,r=>r.admitted&&!r.released),count(a,r=>r.invalid_physics)];
    }));
    const knownMiss=rows.filter(r=>config.knownMissCases.includes(r.case)&&r.kind==='original');
    if(knownMiss.length)find('known-miss').textContent=`Additional unchanged control at case 10 (${knownMiss[0].bucket_xy_m.map(v=>(v*1000).toFixed(1)).join(', ')} mm): ${fraction(knownMiss)} captures. This known miss is outside the two correction targets.`;
    const recorded=row=>cell=>{
      el(cell,'span',outcome(row));if(row.reason)el(cell,'p',row.reason.replaceAll('_',' '));
      if(typeof onReplay==='function'&&row.replay_url&&drivenReplayPointer(row)){
        const button=el(cell,'button','Replay full motion');button.type='button';button.className='quiet';button.onclick=()=>onReplay({...row,mode:'driven'});
      }
      const measured=motionMeasurementRows(row);if(measured.length){const d=el(cell,'details');el(d,'summary','Measured motion and settling');for(const [label,value] of measured)el(d,'p',`${label}: ${value}`);}
    };
    table('attempts',['Request','Stage / role','Requested setting','Observed result'],rows.map(row=>[
      `${row.id} · case ${row.case}`,`${row.stage} / ${row.kind}${row.repeat!==null&&row.repeat!==undefined?` / repeat ${row.repeat}`:''}`,settings(row),recorded(row)]));
    find('scope').textContent=config.scope;
    find('proof').textContent=`${raw.checks_count.toLocaleString()} independent checks. Report ${raw.provenance.report_sha256}; audit ${raw.provenance.audit_sha256}; frozen contract ${raw.provenance.contract_sha256}; replay manifest ${raw.provenance.replay_manifest_sha256}.`;
  }
  return {ready,render};
}
const priorDrivenRecovery=createDrivenRecoveryPanel({
  version:'sircus-driven-recovery-display-v1',targets:['04','06'],controls:['01','02','03','05','07','08','09'],knownMissCases:['10'],
  attribute:'data-driven-recovery',replayPrefix:'/api/driven-recovery-replays/',targetDescription:'the two known misses',searchCountNoun:'new settings',searchColumn:'New settings: captures / requested',controlWord:'seven',recoveryDescription:'recovery of cases 04 and 06',
  scope:'This is targeted development search at two already inspected positions, followed by fresh repeats of selected settings and unchanged original controls. The seven previous successes are preserved and checked separately. All requested settings remain visible, including setup declines, withheld releases and invalid physics. Full-motion replay uses measured actuator/link, board and ball samples; the pre-release carry is idealized, not a simulated grasp. Historical 9/10 held versus 7/10 driven results are unchanged. No policy training, automatic promotion, camera perception or hardware validation.'
});
export const drivenRecoveryReady=priorDrivenRecovery.ready,renderDrivenRecovery=priorDrivenRecovery.render;
const lastDrivenMiss=createDrivenRecoveryPanel({
  version:'sircus-driven-last-miss-display-v1',targets:['10'],controls:['01','02','03','04','05','06','07','08','09'],knownMissCases:[],requireMetadata:true,
  attribute:'data-driven-last-miss',replayPrefix:'/api/driven-last-miss-replays/',targetDescription:'the last unresolved position',searchCountNoun:'candidate attempts',searchColumn:'Candidates: captures / requested',controlWord:'nine',recoveryDescription:'recovery of case 10',
  scope:'This is targeted development search at case 10, a known missed position, followed by fresh repeats of a selected setting and unchanged original controls. The nine preserved successes use the seven original settings and the separately confirmed corrections at cases 04 and 06. All requested settings remain visible, including setup declines, withheld releases and invalid physics. Full-motion replay uses measured actuator/link, board and ball samples; the pre-release carry is idealized, not a simulated grasp. Earlier recovery and ten-position comparisons are unchanged. No policy training, automatic promotion, camera perception or hardware validation.'
});
export const drivenLastMissReady=lastDrivenMiss.ready,renderDrivenLastMiss=lastDrivenMiss.render;


// A single frozen planner on fresh positions. Known controls never enter the /50 rate.
export const {drivenFresh50Ready,renderDrivenFresh50}=(()=>{
  const VERSION='sircus-driven-fresh50-display-v1',PREFIX='/api/driven-fresh50-replays/';
  const hash=v=>typeof v==='string'&&/^[a-f0-9]{64}$/.test(v),safe=v=>typeof v==='string'&&/^[a-z0-9][a-z0-9-]{0,79}$/.test(v);
  const finite=v=>Number.isFinite(v),num=v=>Number.isFinite(v)&&v>=0;
  function parameters(p){return !!p&&vector(p.board_center_m,3)&&vector(p.release_center_m,3)
    &&['board_tilt_deg','drop_gap_m','board_heading_offset_deg','board_twist_deg'].every(k=>finite(p[k]))&&p.drop_gap_m>0
    &&['q10_rad','q14_rad'].every(k=>vector(p[k],6))
    &&['board_quaternion_wxyz','dropper_quaternion_wxyz'].every(k=>p[k]===undefined||p[k]===null||vector(p[k],4)&&Math.abs(Math.hypot(...p[k])-1)<1e-3);}
  function ready(raw){
    if(raw?.version!==VERSION||raw.status!=='completed'||raw.audit_status!=='passed'||raw.positions!==50||raw.control_positions!==10||raw.attempts_per_position!==1
      ||raw.physics_substeps!==64||raw.planner_id!=='motion'||raw.training_performed!==false||raw.promoted!==false||!Number.isInteger(raw.checks_count)||raw.checks_count<1
      ||!Array.isArray(raw.results)||raw.results.length!==60||!['report_sha256','audit_sha256','contract_sha256','positions_sha256','replay_manifest_sha256'].every(k=>hash(raw.provenance?.[k])))return false;
    const ids=new Set(),cases=new Set(),coordinates=new Set();let fresh=0,preservation=0;
    for(const row of raw.results){
      if(!safe(row.id)||ids.has(row.id)||!['fresh','preservation'].includes(row.cohort)||cases.has(row.case)||!vector(row.bucket_xy_m,2)
        ||!['admitted','released','capture','invalid_physics'].every(k=>typeof row[k]==='boolean')||!num(row.retention_s)
        ||typeof row.outcome!=='string'||!row.outcome||row.reason!==undefined&&row.reason!==null&&typeof row.reason!=='string')return false;
      if(row.cohort==='fresh'){if(!/^fresh-(0[1-9]|[1-4][0-9]|50)$/.test(row.case)||!num(row.planning_s))return false;fresh++;}
      else{if(!/^(0[1-9]|10)$/.test(row.case)||row.planning_s!==null)return false;preservation++;}
      const key=JSON.stringify(row.bucket_xy_m);if(coordinates.has(key))return false;
      coordinates.add(key);ids.add(row.id);cases.add(row.case);
      if(row.released&&!row.admitted||row.capture&&(!row.released||row.invalid_physics||row.retention_s<1-1e-12)
        ||!row.released&&(row.capture||row.invalid_physics||row.retention_s!==0))return false;
      if(row.admitted){if(!parameters(row.parameters)||!drivenReplayPointer(row)||!row.replay_url.startsWith(PREFIX))return false;}
      else if(row.replay_url||row.replay_sha256||row.parameters!==null&&row.parameters!==undefined&&!parameters(row.parameters))return false;
    }
    return fresh===50&&preservation===10;
  }
  const count=(rows,test)=>rows.filter(test).length;
  const outcome=row=>!row.admitted?'Setup declined':!row.released?'Release withheld':row.invalid_physics?'Invalid physics':row.capture?'Capture':'Released · no capture';
  const totals=rows=>({attempts:rows.length,captures:count(rows,r=>r.capture),declined:count(rows,r=>!r.admitted),blocked:count(rows,r=>r.admitted&&!r.released),invalid:count(rows,r=>r.invalid_physics),misses:count(rows,r=>r.released&&!r.capture&&!r.invalid_physics),released:count(rows,r=>r.released)});
  const cache=new WeakMap();
  function render(root,raw,onReplay){
    if(!root)return;root.hidden=raw?.version!==VERSION;if(root.hidden)return;
    const signature=JSON.stringify(raw);if(cache.get(root)===signature)return;cache.set(root,signature);
    const find=k=>root.querySelector(`[data-driven-fresh50="${k}"]`),doc=root.ownerDocument;
    for(const k of ['counts','timing','positions','controls'])find(k).replaceChildren();
    for(const k of ['status','summary','controls-summary','timing-note','scope','proof'])find(k).textContent='';
    if(!ready(raw)){find('status').textContent='Fresh-position results await all 50 attempts, ten controls and independent audit.';return;}
    const el=(parent,tag,text)=>{const n=doc.createElement(tag);if(text!==undefined)n.textContent=String(text);parent.append(n);return n;};
    const table=(slot,head,rows)=>{const t=el(find(slot),'table'),h=el(el(t,'thead'),'tr'),b=el(t,'tbody');head.forEach(s=>{el(h,'th',s).scope='col';});rows.forEach(row=>{const tr=el(b,'tr');row.forEach((s,i)=>{const c=el(tr,i?'td':'th');if(typeof s==='function')s(c);else c.textContent=String(s);if(!i)c.scope='row';});});};
    const fresh=raw.results.filter(r=>r.cohort==='fresh').sort((a,b)=>a.case.localeCompare(b.case)),controls=raw.results.filter(r=>r.cohort==='preservation').sort((a,b)=>a.case.localeCompare(b.case)),n=totals(fresh),c=totals(controls);
    find('status').textContent='50 fresh positions complete · one frozen planner · measured arm motion · independently audited';
    find('summary').textContent=`Captured ${n.captures}/50 first attempts (${(n.captures*2).toFixed(0)}%). All 50 requested positions stay in the denominator: ${n.declined} setup declines, ${n.blocked} withheld releases, ${n.invalid} invalid simulations and ${n.misses} other released misses. No retries or per-position tuning after observing the drop.`;
    table('counts',['Observed result','Fresh positions / 50','Known controls / 10'],[['Captures',n.captures,c.captures],['Released',n.released,c.released],['Setup declined',n.declined,c.declined],['Release withheld',n.blocked,c.blocked],['Invalid physics',n.invalid,c.invalid],['Other released misses',n.misses,c.misses]]);
    const times=fresh.map(r=>r.planning_s).sort((a,b)=>a-b),mean=times.reduce((a,b)=>a+b,0)/50,median=(times[24]+times[25])/2,p90=times[44];
    table('timing',['Planning wall time · seconds','Measured across all 50 requests'],[['Mean',mean.toFixed(2)],['Median',median.toFixed(2)],['90th percentile',p90.toFixed(2)],['Maximum',times[49].toFixed(2)]]);
    find('timing-note').textContent='Planning wall time includes all 50 planning calls, including declined setups. It excludes GPU queue wait and native arm motion/drop simulation. Known controls replay fixed settings and have no new planning time.';
    const details=row=>cell=>{
      el(cell,'p',outcome(row));if(row.reason)el(cell,'p',row.reason.replaceAll('_',' '));
      if(row.replay_url&&typeof onReplay==='function'){const button=el(cell,'button','Replay full motion');button.type='button';button.onclick=()=>onReplay({...row,mode:'driven'});}
      else el(cell,'p',row.admitted?'Replay callback unavailable':'No motion recorded');
      if(row.parameters){const d=el(cell,'details');el(d,'summary','Exact requested setting');el(d,'pre',JSON.stringify({bucket_xy_m:row.bucket_xy_m,...row.parameters},null,2));}
      const measurements=motionMeasurementRows(row);if(measurements.length){const d=el(cell,'details');el(d,'summary','Measured motion and settling');for(const [label,value] of measurements)el(d,'p',`${label}: ${value}`);}
    };
    const entry=row=>[`${row.case} · ${row.bucket_xy_m.map(v=>(v*1000).toFixed(1)).join(', ')} mm`,row.planning_s===null?'Fixed control':row.planning_s.toFixed(2),details(row)];
    table('positions',['Fresh case · bucket X, Y','Plan · seconds','Observed outcome and recording'],fresh.map(entry));
    find('controls-summary').textContent=`${c.captures}/10 known successful settings captured; ${c.declined} setup declines, ${c.blocked} withheld releases and ${c.invalid} invalid simulations. These ten checks are excluded from the fresh-position capture rate and planning timings.`;
    table('controls',['Known case · bucket X, Y','Planning','Observed outcome and recording'],controls.map(entry));
    find('scope').textContent='A frozen motion-aware planner adds three confirmed moving-arm settings and retains the current checked-shot fallback. This is one test on 50 new placements, not a matched comparison with an older planner or proof of coverage everywhere. Earlier results are unchanged. Both simulated arms follow checked paths and settle; ball carrying before release is idealized. Capture requires board-first rebound and one continuous second of whole-ball retention; later table, robot, rim and board contacts are allowed. No new model training, automatic default change, perception, grasping or hardware validation.';
    const hashes=Object.entries(raw.provenance).filter(([key,value])=>key.endsWith('_sha256')&&hash(value)).map(([key,value])=>`${key}: ${value}`);
    find('proof').textContent=`${raw.checks_count.toLocaleString()} independent checks. ${hashes.join('; ')}`;
  }
  return {drivenFresh50Ready:ready,renderDrivenFresh50:render};
})();
