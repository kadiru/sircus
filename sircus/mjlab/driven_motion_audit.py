"""Independent saved-evidence checks for motion, release and native64 capture.

Does not construct an environment, request GPU time, change evidence or import
the actuator executor. Desired joint commands are reconstructed independently.
The native model's contact exclusions still apply; this does not replace a
strict all-pair geometric check of every measured actuator state.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .benchmark_verify import Checks, digest
from .driven_path_protocol import METHODS, validate_manifest

VERSION = "sircus-driven-motion-independent-audit-v1"
EXPECTED_PROTOCOL = dict(maximum_joint_speed_rad_s=.30, minimum_edge_duration_s=.25,
    control_hz=240, maximum_settle_s=3., required_settle_s=.25,
    maximum_joint_error_rad=.0035, maximum_joint_velocity_rad_s=.01,
    maximum_tool_position_error_m=.002, maximum_tool_rotation_rad=math.radians(.5),
    maximum_approach_penetration_m=.00001, flight_s=4., substeps=64)


def _actual_samples(q, phase):
    """Independent selection of finite measured-path geometry samples."""
    limit = math.pi / 360
    travel = np.abs(np.diff(q, axis=0)).max(axis=1)
    if np.any(travel > limit):
        return None
    keep = {0, len(q)-1}
    accumulated = 0.
    for frame in range(1, len(q)):
        if accumulated + travel[frame-1] > limit:
            keep.add(frame-1)
            accumulated = 0.
        accumulated += float(travel[frame-1])
        if phase[frame] != phase[frame-1]:
            keep.update((frame-1, frame))
            accumulated = 0.
    return sorted(keep)


def audit_actual_path_binding(row, q, ball, phase, checks, *, manifest=None, scene=None, assets=None):
    """Bind the pre-release CPU geometry decision to saved measured states."""
    gate = row['actual_path_gate']
    released = row['native_release']
    if gate.get('skipped'):
        checks.equal(released, False, 'A skipped measured-path gate cannot release')
        checks.require(row['release_block_reason'] in {'unexpected_approach_contact', 'settle_timeout'},
                       'Only an earlier native/settle rejection can skip CPU geometry')
        checks.equal(gate['reason'], row['release_block_reason'], 'Skipped CPU gate reason')
        return dict(passed=False, skipped=True, samples_checked=0, geometry_rechecked=False)
    checks.equal(gate['version'], 'sircus-driven-measured-path-nonpenetration-v1', 'Measured path gate version')
    rule = gate['protocol']
    for key, expected in dict(recorded_hz=240, maximum_joint_variation_between_checks_rad=math.pi/360,
        required_measured_clearance_m=0., witness_consistency_tolerance_m=1e-5).items():
        checks.equal(rule[key], expected, 'Measured path protocol/' + key)
    endpoint = int(gate['pre_release_frame'])
    transitions = np.flatnonzero(np.isin(phase, (3, 4)))
    checks.require(len(transitions) > 0 and endpoint == int(transitions[0])-1,
                   'CPU geometry covers measured motion until common release decision')
    prefix = slice(0, endpoint+1)
    checks.equal(gate['joint_trace_sha256'], digest(q[prefix].tolist()), 'CPU gate measured joint bytes')
    checks.equal(gate['ball_trace_sha256'], digest(ball[prefix].tolist()), 'CPU gate carried-ball bytes')
    checks.equal(gate['phase_trace_sha256'], digest(phase[prefix].tolist()), 'CPU gate motion phase bytes')
    indices = _actual_samples(q[prefix], phase[prefix])
    if indices is None:
        checks.equal((gate['passed'], gate['reason'], gate['samples_checked']),
                     (False, 'actual_path_uncertain', 0), 'Unresolved geometric sampling bound blocks release')
    else:
        checks.equal(gate['selected_frame_indices'], indices, 'Independent measured path sample indices')
        checks.equal(gate['selected_frames_sha256'], digest(indices), 'Measured path sample digest')
        checks.equal(gate['recorded_frames'], endpoint+1, 'Measured geometry trace length')
        checks.equal(gate['total_samples'], len(indices), 'Measured geometry sample count')
        checks.require(isinstance(gate['validation_model_sha256'], str) and len(gate['validation_model_sha256']) == 64,
                       'Separate strict validation model identity')
        if gate['passed']:
            checks.equal(gate['samples_checked'], len(indices), 'Every selected measured geometry sample checked')
            checks.equal(gate['reason'], None, 'Passed geometry gate has no failure')
        else:
            count = gate['samples_checked']
            checks.require(1 <= count <= len(indices), 'Failed measured geometry sample count')
            checks.equal(gate['failed_frame'], indices[count-1], 'Failed measured geometry sample identity')
            checks.numeric(gate['failed_time_s'], gate['failed_frame']/240, 'Failed geometry timestamp', tolerance=1e-12)
            checks.require(gate['reason'] in {'actual_path_collision', 'actual_path_uncertain'}, 'Explicit measured path rejection')
            if gate['reason'] == 'actual_path_collision':
                checks.require(gate['distance_m'] < 0, 'Collision requires measured penetration')
    checks.equal(bool(gate['passed']), bool(released), 'Release requires the measured-path CPU gate')
    if not released:
        checks.equal(gate['reason'], row['release_block_reason'], 'CPU geometry rejection propagated')
    geometry_rechecked = False
    if (scene is None) != (assets is None):
        raise ValueError('Supply both scene and assets for an independent saved-state geometry rerun')
    if scene is not None and indices is not None:
        from .driven_actual_path import ActualPathGate
        if manifest is None:
            raise ValueError('Authenticated request required for measured geometry rerun')
        rebuilt = ActualPathGate(scene, assets, manifest['request']['bucket_xy_m'])
        checks.equal(rebuilt.gate.validation_model_sha256, gate['validation_model_sha256'],
                     'Rebuilt strict validation model matches producer model')
        for count, frame in enumerate(indices[:gate['samples_checked']], 1):
            observed = rebuilt.check(q[frame], ball[frame])
            expected_pass = gate['passed'] or count < gate['samples_checked']
            checks.equal(observed['passed'], expected_pass, 'Saved measured geometry independently rerun/frame ' + str(frame))
            if not expected_pass:
                checks.equal(observed['reason'], gate['reason'], 'Independent measured collision/uncertainty reason')
                for key in ('pair', 'detail'):
                    if key in gate:
                        checks.equal(observed.get(key), gate[key], 'Independent measured rejection/' + key)
                if 'distance_m' in gate:
                    checks.numeric(observed.get('distance_m'), gate['distance_m'],
                                   'Independent measured penetration distance', tolerance=1e-9)
        geometry_rechecked = True
    return dict(passed=gate['passed'], skipped=False, samples_checked=gate['samples_checked'],
        geometry_rechecked=geometry_rechecked,
        source='Strict CPU model rebuilt and all recorded geometric decisions rerun on saved measured states'
            if geometry_rechecked else 'Saved pre-release CPU geometry decision, independently bound to recorded states and sample selection')


def audit_display_motion(row, arrays, world_index, checks, *, scene=None):
    """Ensure the displayed full-motion movie is the actual recorded trajectory."""
    movie = row['motion_trace']
    checks.equal(movie['version'], 'sircus-driven-motion-trace-v1', 'Displayed motion version')
    checks.equal(movie['measured'], True, 'Displayed motion explicitly measured')
    checks.equal(movie['released'], row['native_release'], 'Displayed release outcome')
    checks.equal(movie.get('release_block_reason'), row.get('release_block_reason'), 'Displayed release blocker')
    frames = movie['frames']
    time = np.asarray(arrays['time_s'])
    # Every fourth controller sample (60Hz), plus the common release decision
    # and the final sample. The recorder keeps four seconds after this decision,
    # including blocked worlds whose ball remains attached.
    decision = int(arrays['release_frame'][world_index])
    if decision < 0:
        decision = int(row['actual_path_gate'].get('pre_release_frame', len(time)-961))
    checks.require(0 <= decision < len(time), 'Displayed release-decision frame')
    indices = sorted({*range(0, len(time), 4), decision, len(time)-1})
    checks.equal(len(frames), len(indices), 'Complete 60Hz displayed motion sample count')
    checks.numeric([frame['time'] for frame in frames], time[indices], 'Displayed sample timestamps', tolerance=1e-12)
    phases = ('home', 'approach', 'settle', 'release_blocked', 'flight')
    checks.equal([frame['phase'] for frame in frames],
                 [phases[int(value)] for value in arrays['phase'][indices, world_index]], 'Displayed measured phases')
    if row['native_release']:
        checks.numeric(movie['release_time'], time[decision], 'Displayed measured release time', tolerance=1e-12)
    else:
        checks.equal(movie['release_time'], None, 'Blocked movie has no release event')
    actual = np.asarray(arrays['actual_q_rad'])[indices, world_index]
    positions = np.asarray(arrays['body_position_m'])[indices, world_index]
    quaternions = np.asarray(arrays['body_quaternion_wxyz'])[indices, world_index]
    checks.numeric([f['q10'] for f in frames], actual[:, :6], 'Displayed dropper joints', tolerance=1e-12)
    checks.numeric([f['q14'] for f in frames], actual[:, 6:], 'Displayed board-arm joints', tolerance=1e-12)
    checks.numeric([f['board_center_m'] for f in frames], positions[:, 1], 'Displayed board center', tolerance=1e-12)
    checks.numeric([f['board_quaternion_wxyz'] for f in frames], quaternions[:, 1], 'Displayed board orientation', tolerance=1e-12)
    checks.numeric([f['ball'] for f in frames], arrays['ball_position_m'][indices, world_index],
                   'Displayed actual ball positions', tolerance=1e-12)
    for role, section in ((10, slice(2, 8)), (14, slice(8, 14))):
        links = np.asarray([f['link_positions' + str(role)] for f in frames])
        checks.equal(links.shape, (len(indices), 7, 3), 'Displayed link count/' + str(role))
        checks.numeric(links[:, 1:], positions[:, section], 'Displayed measured arm links/' + str(role), tolerance=1e-12)
        base = [0., 0., 0.]
        if role == 14:
            base[0] = scene['arms']['base_spacing_m'] if scene is not None else float(arrays['body_position_m'][0, world_index, 8, 0])
        checks.numeric(links[:, 0], np.repeat([base], len(indices), axis=0), 'Displayed fixed mounting base/' + str(role), tolerance=3e-7)
    return dict(verified=True, frames=len(frames), sample_hz=60,
                scope='Displayed joints, links, board orientation and ball positions match the hash-bound native 240Hz motion archive')


def _expected_commands(path, times):
    durations = np.maximum(1.5 * np.abs(np.diff(path, axis=0)).max(axis=1) / .30, .25)
    durations = np.ceil(durations * 240) / 240
    ends = np.cumsum(durations)
    commands = np.repeat(path[-1][None], len(times), axis=0)
    for i, duration in enumerate(durations):
        start = 0. if i == 0 else ends[i-1]
        mask = (times >= start) & (times < ends[i])
        fraction = (times[mask] - start) / duration
        factor = fraction * fraction * (3 - 2 * fraction)
        commands[mask] = path[i] + factor[:, None] * (path[i+1] - path[i])
    return commands, float(ends[-1])


def audit_motion(manifest, row, arrays, world_index, *, scene=None, assets=None):
    """Check 240Hz commands, measured approach, attachment and release settling."""
    checks = Checks()
    checks.require(validate_manifest(manifest), "Authenticated path")
    checks.equal(row["motion_protocol"], EXPECTED_PROTOCOL, "Frozen actuator/settle protocol")
    checks.equal(row["motion_proof_closure_sha256"], manifest["proof_closure_sha256"], "Exact path proof closure")
    checks.equal(row["action_substituted"], False, "No action substitution")
    for name in ("bucket_xy_m", "values", "board_heading_offset_deg", "board_twist_deg"):
        checks.equal(row[name], manifest["request"][name], "Same held/driven shot/" + name)
    time = np.asarray(arrays["time_s"], dtype=float)
    command = np.asarray(arrays["command_q_rad"][:, world_index], dtype=float)
    actual = np.asarray(arrays["actual_q_rad"][:, world_index], dtype=float)
    velocity = np.asarray(arrays["actual_qvel_rad_s"][:, world_index], dtype=float)
    position = np.asarray(arrays["body_position_m"][:, world_index], dtype=float)
    quaternion = np.asarray(arrays["body_quaternion_wxyz"][:, world_index], dtype=float)
    ball = np.asarray(arrays["ball_position_m"][:, world_index], dtype=float)
    phase = np.asarray(arrays["phase"][:, world_index])
    minima = np.asarray(arrays["minimum_approach_contact_distance_m"][:, world_index])
    for name, data, shape in (("command", command, (len(time), 12)), ("actual", actual, (len(time), 12)),
                             ("velocity", velocity, (len(time), 12)), ("bodies", position, (len(time), 14, 3)),
                             ("rotation", quaternion, (len(time), 14, 4)), ("ball", ball, (len(time), 3))):
        checks.equal(data.shape, shape, "Measured trace shape/" + name)
        checks.require(np.isfinite(data).all(), "Finite measured trace/" + name)
    checks.numeric(time, np.arange(len(time)) / 240, "240Hz recorded motion time", tolerance=1e-12)
    checks.equal(int(phase[0]), 0, "Initial phase is home")
    checks.require(set(map(int, phase)) <= {0, 1, 2, 3, 4}, "Known motion phases")
    checks.numeric(actual[0], manifest["home_q_rad"], "Measured canonical home", tolerance=3e-7)
    checks.numeric(command[0], manifest["home_q_rad"], "Canonical home command", tolerance=3e-7)
    path = np.asarray(manifest["waypoints_rad"])
    expected, duration = _expected_commands(path, time)
    fault = np.flatnonzero(phase == 3)
    command_stop = int(fault[0]) + 1 if len(fault) else len(time)
    checks.numeric(command[:command_stop], expected[:command_stop], "Exact checked-segment cubic commands", tolerance=5e-7)
    peak_command_speed = float(np.abs(np.diff(command[:command_stop], axis=0)).max(initial=0) * 240)
    checks.require(peak_command_speed <= .3002, "Command speed cap")
    released = bool(arrays["released"][world_index])
    release = int(arrays["release_frame"][world_index])
    checks.equal(row["native_release"], released, "Saved release outcome")
    checks.equal(row["idealized_grasp"], True, "Explicit idealized attachment")
    actual_path = audit_actual_path_binding(row, actual, ball, phase, checks,
        manifest=manifest, scene=scene, assets=assets)
    if released:
        checks.require(0 < release < len(time), "Recorded release index")
        checks.require(not len(fault), "No approach fault before accepted release")
        checks.require(np.all(phase[release+1:] == 4), "Only free flight after release")
        checks.require(np.all(phase[:release+1] != 4), "No hidden early release")
        checks.require(time[release] >= duration + 59/240 - 1e-9, "Complete approach and settling interval")
        checks.require(np.min(minima[:release+1]) >= -.00001, "No forbidden native approach penetration")
        checks.require(int(row["settle_consecutive_frames"]) >= 60, "Continuous quarter-second settle gate")
        window = slice(release-59, release+1)
        checks.require(np.all(phase[window] == 2), "Release follows sixty consecutive settle samples")
        checks.require(np.max(abs(actual[window] - manifest["endpoint_q_rad"])) <= .0035 + 1e-7,
                       "Measured settled joint endpoint")
        checks.require(np.max(abs(velocity[window])) <= .01 + 1e-7, "Measured settled joint velocity")
        metric_values = dict(joint_error_rad=float(abs(actual[release]-manifest["endpoint_q_rad"]).max()),
                             joint_velocity_rad_s=float(abs(velocity[release]).max()))
        for label, index, target_name in (("dropper", 0, "dropper_flange_world"), ("board", 1, "board_world")):
            target = np.asarray(manifest["targets"][target_name])
            rotation = Rotation.from_quat(np.roll(quaternion[window, index], -1, axis=-1)).as_matrix()
            error = Rotation.from_matrix(rotation @ target[:3, :3].T).magnitude()
            distance = np.linalg.norm(position[window, index] - target[:3, 3], axis=1)
            checks.require(float(distance.max()) <= .002 + 1e-7, "Measured settled " + label + " position")
            checks.require(float(error.max()) <= math.radians(.5) + 1e-6, "Measured settled " + label + " rotation")
            metric_values[label + "_position_error_m"] = float(distance[-1])
            metric_values[label + "_rotation_error_rad"] = float(error[-1])
        # GPU float32 acos and CPU quaternion reconstruction can differ near zero.
        for key, value in metric_values.items():
            checks.numeric(row["settle_gate"][key], value, "Independent settled metric/" + key,
                           tolerance=.001 if "rotation" in key else 4e-6)
        checks.numeric(row["native_initial_q10"] + row["native_initial_q14"], actual[release],
                       "Release uses actual joint state", tolerance=3e-7)
        checks.numeric(row["board_center_m"], position[release, 1], "Release board center", tolerance=4e-6)
        measured_rotation = Rotation.from_quat(np.roll(quaternion[release, 1], -1)).as_matrix()
        checks.numeric(row['board_normal'], measured_rotation[:, 2], 'Scoring normal binds measured release orientation', tolerance=3e-6)
        reported_rotation = Rotation.from_quat(np.roll(np.asarray(row['board_quaternion_wxyz']), -1)).as_matrix()
        checks.numeric(reported_rotation, measured_rotation, 'Reported release orientation binds measured native frame', tolerance=3e-6)
        attachment_end = release
    else:
        checks.equal(release, -1, "Blocked release has no release frame")
        checks.require(not np.any(phase == 4), "Blocked world never releases")
        checks.require(row.get("release_block_reason") in {"unexpected_approach_contact", "settle_timeout",
                                                           "actual_path_collision", "actual_path_uncertain"},
                       "Explicit release blocker")
        checks.equal(row.get("complete_success"), False, "Blocked setup cannot capture")
        metric_values = row["settle_gate"]
        attachment_end = len(time)-1
    target_dropper = np.asarray(manifest["targets"]["dropper_flange_world"])
    offset = target_dropper[:3, :3].T @ (np.asarray(manifest["targets"]["release_center_m"]) - target_dropper[:3, 3])
    rotation = Rotation.from_quat(np.roll(quaternion[:attachment_end+1, 0], -1, axis=-1)).as_matrix()
    attached = position[:attachment_end+1, 0] + rotation @ offset
    carried_error = float(np.linalg.norm(ball[:attachment_end+1] - attached, axis=1).max())
    checks.require(carried_error < .0002, "Ball follows measured tool throughout idealized carry")
    displayed = audit_display_motion(row, arrays, world_index, checks, scene=scene)
    return dict(version=VERSION, passed=True, checks_count=checks.count, released=released,
        approach_duration_s=duration, release_time_s=float(time[release]) if released else None,
        maximum_command_speed_rad_s=peak_command_speed,
        maximum_actual_speed_rad_s=float(abs(velocity[:attachment_end+1]).max()),
        maximum_joint_tracking_error_rad=float(abs(actual[:attachment_end+1]-command[:attachment_end+1]).max()),
        maximum_carried_ball_error_m=carried_error, measured_release_metrics=metric_values,
        actual_path_gate=actual_path, displayed_motion=displayed,
        collision_scope="Desired path retains 5mm certificate; measured approach gets a separate finite 0mm nonpenetration CPU check including nonadjacent same-arm pairs. Enabled native contacts are checked every substep. No continuous-path or physical guarantee.")


def audit_flight(manifest, row, arrays, world_index, scene, score_config):
    """Independently rescore dense native flight; never score held/blocked balls."""
    from .board_first_score_oracle import score_trace
    checks = Checks()
    checks.require(validate_manifest(manifest), "Authenticated flight request")
    for key in ("bucket_xy_m", "values"):
        checks.equal(row[key], manifest["request"][key], "Unchanged native flight/" + key)
    checks.equal(row["contact_protocol"]["substeps"], 64, "Native64 contact protocol")
    if not row["native_release"]:
        checks.equal(row.get("complete_success"), False, "No capture before release")
        return dict(version=VERSION, passed=True, checks_count=checks.count, released=False,
                    capture=False, route="not_released", invalid_physics=False)
    trace = {key: np.asarray(arrays[key])[:, world_index] for key in
             ("position_m", "velocity_m_s", "forces_N", "contact_distance_m")}
    trace.update(time_s=np.asarray(arrays["time_s"]), dt_s=np.asarray(arrays["dt_s"]))
    checks.numeric(np.diff(trace["time_s"]), np.full(len(trace["time_s"])-1, 1/(240*64)),
                   "Dense64 timestep", tolerance=1e-12)
    checks.numeric(trace["position_m"][0], row["native_initial_ball_center_m"], "Actual release center", tolerance=3e-7)
    score = score_trace(scene, row["bucket_xy_m"], row["board_normal"], score_config, trace)
    produced = row.get("board_first_score", row)
    for key, value in score.items():
        if isinstance(value, float):
            checks.numeric(produced[key], value, "Independent board-first score/" + key, tolerance=1e-8)
        else:
            checks.equal(produced[key], value, "Independent board-first score/" + key)
    checks.equal(score["scoring_version"], "sircus-board-first-native-capture-v4", "Board-first scoring version")
    return dict(version=VERSION, passed=True, checks_count=checks.count, released=True,
        capture=bool(score["route_success"] and not score["invalid_physics"]),
        route=score["route_class"], invalid_physics=score["invalid_physics"],
        max_retention_s=score["max_retention_s"], board_first_status=score["board_first_status"])


def summarize_pairs(contract, records):
    """All ten targets remain in denominators, including blocked approaches."""
    cases = {s["case"] for s in contract["shots"]}
    indexed = {}
    for record in records:
        key = record["case"], record["method"]
        if key in indexed or key[0] not in cases or key[1] not in METHODS:
            raise ValueError("Duplicate or unrecognized matched attempt")
        if record["audit"].get("passed") is not True:
            raise ValueError("Comparison requires independent saved-evidence audit")
        indexed[key] = record
    if set(indexed) != {(case, method) for case in cases for method in METHODS}:
        raise ValueError("All ten matched held/driven attempts must finish before comparison")
    result = {}
    for method in METHODS:
        group = [indexed[case, method] for case in sorted(cases)]
        result[method] = dict(attempts=len(cases), captures=sum(r["audit"]["capture"] for r in group),
            released=sum(r["audit"]["released"] for r in group),
            blocked=sum(not r["audit"]["released"] for r in group),
            invalid_physics=sum(r["audit"]["invalid_physics"] for r in group))
    result["paired"] = [dict(case=case, held=indexed[case, "held"]["audit"]["capture"],
        driven=indexed[case, "driven"]["audit"]["capture"],
        driven_released=indexed[case, "driven"]["audit"]["released"]) for case in sorted(cases)]
    result["historical"] = dict(captures=contract["historical_capture_count"], attempts=len(cases),
                                scope="Unchanged earlier held-endpoint UI acceptance; not fresh control drops")
    return result
