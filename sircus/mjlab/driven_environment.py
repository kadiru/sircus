"""Opt-in actuator-driven execution of authenticated, already selected shots.

This adds motion, not a policy or a new contact model. Arms are initialized once
at the certified common home and subsequently move only through native position
actuators. The ball uses an explicitly idealized tool attachment until release;
grasp acquisition and finger closure are not simulated. The historical held
endpoint executor and its evidence remain unchanged.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np

VERSION = "sircus-driven-checked-path-native64-v1"
MOTION_VERSION = "sircus-driven-motion-trace-v1"
PROTOCOL = dict(
    maximum_joint_speed_rad_s=.30,
    minimum_edge_duration_s=.25,
    control_hz=240,
    maximum_settle_s=3.,
    required_settle_s=.25,
    maximum_joint_error_rad=.0035,
    maximum_joint_velocity_rad_s=.01,
    maximum_tool_position_error_m=.002,
    maximum_tool_rotation_rad=math.radians(.5),
    maximum_approach_penetration_m=.00001,
    flight_s=4.,
    substeps=64,
)


def checked_schedule(manifest, protocol=None):
    """Time-parameterize exact certified segments, without wrapping joint angles."""
    rule = PROTOCOL if protocol is None else protocol
    if manifest.get("version") != "sircus-driven-checked-path-v1":
        raise ValueError("Authenticated driven path manifest required")
    path = np.asarray(manifest["waypoints_rad"], dtype=float)
    if path.ndim != 2 or path.shape[1] != 12 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Finite Nx12 checked joint path required")
    if not np.array_equal(path[0], manifest["home_q_rad"]) or not np.array_equal(path[-1], manifest["endpoint_q_rad"]):
        raise ValueError("Path must preserve exact home and endpoint joints")
    moving = manifest["moving_arm_by_edge"]
    if len(moving) != len(path)-1:
        raise ValueError("Every checked path edge needs a moving arm identity")
    for delta, arm in zip(np.diff(path, axis=0), moving):
        if arm not in (0, 10, 14) or (arm == 0 and np.any(delta)) or (arm == 10 and np.any(delta[6:])) or (arm == 14 and np.any(delta[:6])):
            raise ValueError("Interpolation must preserve the certified serialized arm order")
    # Cubic smoothstep has a peak slope of 1.5, so this enforces the speed cap.
    durations = np.maximum(1.5*np.max(abs(np.diff(path, axis=0)), axis=1)/rule["maximum_joint_speed_rad_s"], rule["minimum_edge_duration_s"])
    # Round durations up to controller ticks; endpoint arrival is an exact tick.
    durations = np.ceil(durations*rule["control_hz"])/rule["control_hz"]
    return dict(path=path, edge_end_s=np.cumsum(durations), edge_duration_s=durations,
                duration_s=float(sum(durations)))


def command_at(schedule, seconds):
    if seconds <= 0:
        return schedule["path"][0].copy()
    if seconds >= schedule["duration_s"]:
        return schedule["path"][-1].copy()
    edge = int(np.searchsorted(schedule["edge_end_s"], seconds, side="right"))
    start = 0. if edge == 0 else schedule["edge_end_s"][edge-1]
    u = (seconds-start)/schedule["edge_duration_s"][edge]
    return schedule["path"][edge] + (3*u*u-2*u*u*u)*(schedule["path"][edge+1]-schedule["path"][edge])


def settle_passes(metrics, protocol=None):
    rule = PROTOCOL if protocol is None else protocol
    checks = {"joint_error_rad": "maximum_joint_error_rad", "joint_velocity_rad_s": "maximum_joint_velocity_rad_s",
              "board_position_error_m": "maximum_tool_position_error_m", "dropper_position_error_m": "maximum_tool_position_error_m",
              "board_rotation_error_rad": "maximum_tool_rotation_rad", "dropper_rotation_error_rad": "maximum_tool_rotation_rad"}
    return all(math.isfinite(float(metrics[key])) and metrics[key] <= rule[limit] for key, limit in checks.items())


class DrivenEnvironment:
    """Batched native64 rollout. Construction, not import, allocates the GPU."""
    def __init__(self, scene, assets, calibration, n=10, bounds=None, *, substeps=64):
        from .calibrated_env import CalibratedEnvironment
        if type(n) is not int or not 1 <= n <= 32 or substeps != 64 or type(substeps) is not int:
            raise ValueError("Driven execution requires 1..32 worlds and exactly64 substeps")
        self.base = CalibratedEnvironment(scene, assets, calibration, n=n, bounds=bounds, substeps=substeps)
        self.assets = assets
        if self.base.board_mode != "articulated" or self.base.gravity_mode != "passive_only":
            raise ValueError("Preserve the articulated board and existing single gravity compensation")
        self.last_arrays = None
        self.last_motion_arrays = None

    def __getattr__(self, key):
        return getattr(self.base, key)

    def run(self, manifests, *, record=True, progress=None):
        import mujoco
        import torch
        from .calibrated_env import native_reset_scope
        from .calibrated_native_log import DenseNativeLog
        from .driven_native_log import ApproachContacts
        from .board_first_env import _same
        from .board_first_score import score_trace
        from .board_first_score_oracle import score_trace as oracle_score
        from .driven_path_protocol import validate_manifest
        from .benchmark_verify import digest

        if record is not True or not 0 < len(manifests) <= self.n:
            raise ValueError("Dense measured evidence and bounded nonempty batch required")
        started = time.monotonic()
        count = len(manifests)
        for manifest in manifests:
            validate_manifest(manifest)
            if manifest["scene_sha256"] != digest(self.scene):
                raise ValueError("Checked path belongs to another scene")
        schedules = [checked_schedule(m) for m in manifests]
        padded = manifests + [manifests[-1]]*(self.n-count)
        schedules += [schedules[-1]]*(self.n-count)
        endpoint = np.asarray([m["endpoint_q_rad"] for m in padded])
        home = np.asarray([m["home_q_rad"] for m in padded])
        bucket = np.asarray([m["request"]["bucket_xy_m"] for m in padded])
        values = np.asarray([m["request"]["values"] for m in padded])
        target_board = np.asarray([m["targets"]["board_world"] for m in padded])
        target_dropper = np.asarray([m["targets"]["dropper_flange_world"] for m in padded])
        target_ball = np.asarray([m["targets"]["release_center_m"] for m in padded])
        local_ball = np.einsum("nji,nj->ni", target_dropper[:, :3, :3], target_ball-target_dropper[:, :3, 3])
        if not np.isfinite(np.r_[endpoint.ravel(), home.ravel(), bucket.ravel(), values.ravel(), target_board.ravel(), target_dropper.ravel(), local_ball.ravel()]).all():
            raise ValueError("Nonfinite path target")
        q = np.tile(self.m.qpos0, (self.n, 1))
        q[:, self.arm_q] = home
        q[:, self.fingers] = .025
        q[:, self.ball_q:self.ball_q+3] = target_ball
        q[:, self.ball_q+3:self.ball_q+7] = [1, 0, 0, 0]
        dt = 1/(240*64)
        approach_frames = int(math.ceil(max(s["duration_s"] for s in schedules)*240))
        settle_frames = int(PROTOCOL["maximum_settle_s"]*240)
        max_frames = approach_frames+settle_frames+960+1
        sim = self.sim
        body_ids = [self.flange, self.board, *self.links[10], *self.links[14]]
        # 240Hz includes commanded + measured joints and measured tool frames.
        packed_size = 12*3+len(body_ids)*7+3
        motion = torch.empty((max_frames, self.n, packed_size), device=self.device)
        phase_log = np.zeros((max_frames, self.n), dtype=np.int8)
        minimum_log = torch.empty((max_frames, self.n), device=self.device)
        reason = [None]*self.n
        halted = np.zeros(self.n, dtype=bool)
        held_at_fault = home.copy()
        settled_count = np.zeros(self.n, dtype=int)
        required = int(PROTOCOL["required_settle_s"]*240)
        endpoint_t = torch.tensor(endpoint, dtype=torch.float32, device=self.device)
        target_board_t = torch.tensor(target_board, dtype=torch.float32, device=self.device)
        target_dropper_t = torch.tensor(target_dropper, dtype=torch.float32, device=self.device)
        local_ball_t = torch.tensor(local_ball, dtype=torch.float32, device=self.device)
        ctrl = torch.tensor(q[:, self.actuator_q], dtype=torch.float32, device=self.device)
        arm_actuators = [self.actuator_q.index(index) for index in self.arm_q]
        command_t = torch.tensor(home, dtype=torch.float32, device=self.device)

        def attach(mask=None):
            # Only the ball state is prescribed. Arm qpos/qvel are never assigned
            # by this function or anywhere after initialization.
            rotation = sim.data.xmat[:, self.flange].reshape(self.n, 3, 3)
            pos = sim.data.xpos[:, self.flange] + torch.bmm(rotation, local_ball_t[:, :, None])[:, :, 0]
            selected = slice(None) if mask is None else mask
            sim.data.qpos[selected, self.ball_q:self.ball_q+3] = pos[selected]
            sim.data.qpos[selected, self.ball_q+3:self.ball_q+7] = torch.tensor([1., 0., 0., 0.], device=self.device)
            sim.data.qvel[selected, self.ball_v:self.ball_v+6] = 0

        def measure(frame, command, phases, guard):
            motion[frame] = torch.cat((command, sim.data.qpos[:, self.arm_q], sim.data.qvel[:, self.arm_v],
                                      sim.data.xpos[:, body_ids].reshape(self.n, -1),
                                      sim.data.xquat[:, body_ids].reshape(self.n, -1),
                                      sim.data.qpos[:, self.ball_q:self.ball_q+3]), dim=1)
            phase_log[frame] = phases
            minimum_log[frame] = guard.minimum

        def metrics():
            errors = [(sim.data.qpos[:, self.arm_q]-endpoint_t).abs().amax(1), sim.data.qvel[:, self.arm_v].abs().amax(1)]
            for body, target in ((self.board, target_board_t), (self.flange, target_dropper_t)):
                errors.append(torch.linalg.vector_norm(sim.data.xpos[:, body]-target[:, :3, 3], dim=-1))
                actual = sim.data.xmat[:, body].reshape(self.n, 3, 3)
                trace = (actual*target[:, :3, :3]).sum((1, 2))
                errors.append(torch.acos(torch.clamp((trace-1)/2, -1, 1)))
            array = torch.stack(errors, dim=1).cpu().numpy()
            keys = ("joint_error_rad", "joint_velocity_rad_s", "board_position_error_m", "board_rotation_error_rad", "dropper_position_error_m", "dropper_rotation_error_rad")
            return [dict(zip(keys, map(float, row))) for row in array]

        with native_reset_scope(sim):
            sim.data.mocap_pos[:, self.mocap] = torch.tensor(np.c_[bucket, np.zeros(self.n)], dtype=torch.float32, device=self.device)
            sim.data.mocap_quat[:, self.mocap] = torch.tensor([1., 0., 0., 0.], device=self.device)
            sim.data.qpos[:] = torch.tensor(q, dtype=torch.float32, device=self.device)
            sim.data.qvel[:] = 0
            sim.data.ctrl[:] = ctrl
            sim.data.qfrc_applied[:] = 0
            sim.forward()
            attach()
            sim.forward()
            guard = ApproachContacts(self)
            guard.step()
            measure(0, command_t, np.zeros(self.n), guard)
            frame = 0
            for frame in range(1, approach_frames+settle_frames+1):
                now = frame/240
                command = np.asarray([command_at(s, now) for s in schedules])
                command[halted] = held_at_fault[halted]
                command_t = torch.tensor(command, dtype=torch.float32, device=self.device)
                ctrl[:, arm_actuators] = command_t
                sim.data.ctrl[:] = ctrl
                for _ in range(64):
                    attach()
                    sim.step()
                    guard.step()
                phases = np.asarray([1 if now < s["duration_s"] else 2 for s in schedules])
                min_dist = guard.minimum.cpu().numpy()
                bad = min_dist < -PROTOCOL["maximum_approach_penetration_m"]
                newly = bad & ~halted
                if newly.any():
                    held_at_fault[newly] = sim.data.qpos[:, self.arm_q].cpu().numpy()[newly]
                    for index in np.flatnonzero(newly):
                        reason[index] = "unexpected_approach_contact"
                    halted |= newly
                current = metrics()
                for index in range(self.n):
                    passed = not halted[index] and now >= schedules[index]["duration_s"] and settle_passes(current[index])
                    settled_count[index] = settled_count[index]+1 if passed else 0
                phases[halted] = 3
                measure(frame, command_t, phases, guard)
                if progress and frame % 1200 == 0:
                    progress(dict(status="moving_simulated_arms",simulation_time_s=now,
                        planned_approach_s=approach_frames/240,blocked_worlds=int(halted[:count].sum()),
                        settled_worlds=int((settled_count[:count]>=required).sum()),
                        elapsed_wall_s=time.monotonic()-started))
                if frame >= approach_frames and np.all((settled_count >= required) | halted):
                    break
            release_frame = frame
            release_time = frame/240
            gate_metrics = metrics()
            released = (~halted) & (settled_count >= required)
            for index in range(self.n):
                if not released[index] and reason[index] is None:
                    reason[index] = "settle_timeout"
            from .driven_actual_path import audit_actual_path
            measured_approach=motion[:frame+1,:count].cpu().numpy()
            actual_path_gates=[]
            for index,manifest in enumerate(manifests):
                if released[index]:
                    if progress:progress(dict(status="checking_measured_motion",world_index=index,worlds=count,
                                              message="Checking measured arm motion before releasing the ball"))
                    checked=audit_actual_path(self.scene,self.assets,manifest,
                        measured_approach[:,index,12:24],measured_approach[:,index,-3:],
                        phase_log[:frame+1,index],progress=progress)
                    if not checked["passed"]:
                        released[index]=False;reason[index]=checked["reason"]
                else:
                    checked=dict(passed=False,reason=reason[index],skipped="native_contact_or_settle_already_blocked_release")
                actual_path_gates.append(checked)
            if count<self.n:
                released[count:]=released[count-1]
                reason[count:]=[reason[count-1]]*(self.n-count)
            if progress:
                progress(dict(status="settled_release_gate",simulation_time_s=release_time,
                              native_releases=int(released[:count].sum()),blocked_worlds=int((~released[:count]).sum())))
            # Refresh measured FK once at the phase boundary, then release the
            # actual carried center. Native arm velocities remain untouched.
            sim.forward()
            attach()
            sim.forward()
            actual_board = sim.data.xpos[:, self.board].cpu().numpy().copy()
            actual_quat = sim.data.xquat[:, self.board].cpu().numpy().copy()
            actual_normal = sim.data.xmat[:, self.board].reshape(self.n, 3, 3)[:, :, 2].cpu().numpy().copy()
            actual_q = sim.data.qpos[:, self.arm_q].cpu().numpy().copy()
            actual_release = sim.data.qpos[:, self.ball_q:self.ball_q+3].cpu().numpy().copy()
            for sensor in self.sensors:
                sensor.reset()
            tags = np.zeros(self.m.ngeom, dtype=np.int32)
            tags[self.native_geom_ids["walls"]] = 1
            tags[self.native_geom_ids["base"]] = 2
            log = DenseNativeLog(sim, count, 960*64, self.ball_q, self.ball_v, self.native_geom_ids["ball"], tags)
            blocked_t = torch.tensor(~released, dtype=torch.bool, device=self.device)
            flight_started = time.monotonic()
            for tick in range(960*64):
                if not released.all():
                    attach(blocked_t)
                sim.step()
                for sensor in self.sensors:
                    sensor.update(dt)
                vectors = [sensor.data.force for sensor in self.sensors]
                norms = [torch.linalg.vector_norm(v, dim=-1).sum(1) for v in vectors[:5]]
                residual = torch.linalg.vector_norm(vectors[-1].sum(1)+sum(v.sum(1) for v in vectors[:5]), dim=-1)
                log.step(tick, torch.stack([*norms, residual], -1))
                if (tick+1) % 64 == 0:
                    frame += 1
                    measure(frame, command_t, np.where(released, 4, 3), guard)
            torch.cuda.synchronize()
            flight_wall_s = time.monotonic()-flight_started
            arrays = log.arrays()
            measured = motion[:frame+1, :count].cpu().numpy()
            minima = minimum_log[:frame+1, :count].cpu().numpy()
            collision_pairs = guard.pair[:count].cpu().numpy()
        # Dense scorer time starts at release. Keep the actual native accumulated
        # time alongside it; its offset includes the preceding approach/settle.
        arrays["native_global_time_s"] = arrays["native_time_s"].copy()
        arrays["native_time_s"] = arrays["native_time_s"]-arrays["native_time_s"][0]
        self.last_arrays = arrays
        body_count = len(body_ids)
        offset = 36
        self.last_motion_arrays = dict(
            time_s=np.arange(frame+1)/240, command_q_rad=measured[:, :, :12],
            actual_q_rad=measured[:, :, 12:24], actual_qvel_rad_s=measured[:, :, 24:36],
            body_position_m=measured[:, :, offset:offset+3*body_count].reshape(frame+1, count, body_count, 3),
            body_quaternion_wxyz=measured[:, :, offset+3*body_count:offset+7*body_count].reshape(frame+1, count, body_count, 4),
            ball_position_m=measured[:, :, -3:], phase=phase_log[:frame+1, :count],
            minimum_approach_contact_distance_m=minima, released=released[:count],
            release_frame=np.asarray([release_frame if flag else -1 for flag in released[:count]]),
            body_ids=np.asarray(body_ids),
        )
        from scipy.spatial.transform import Rotation
        for body, name in ((0,"dropper_flange_world"),(1,"board_world")):
            transforms=np.tile(np.eye(4),(frame+1,count,1,1))
            quaternions=self.last_motion_arrays["body_quaternion_wxyz"][:,:,body]
            transforms[:,:,:3,:3]=Rotation.from_quat(np.roll(quaternions.reshape(-1,4),-1,axis=1)).as_matrix().reshape(frame+1,count,3,3)
            transforms[:,:,:3,3]=self.last_motion_arrays["body_position_m"][:,:,body]
            self.last_motion_arrays[name]=transforms
        rows = []
        phase_names = ("home", "approach", "settle", "release_blocked", "flight")
        for index, manifest in enumerate(manifests):
            result = copy.deepcopy(manifest["request"])
            result.update(native_release=bool(released[index]), complete_success=False,
                          execution_version=VERSION, execution_mode="actuator_driven_checked_path",
                          action_substituted=False, invalid=None if released[index] else reason[index],
                          motion_protocol=copy.deepcopy(PROTOCOL),
                          motion_proof_closure_sha256=manifest["proof_closure_sha256"],
                          actual_path_gate=actual_path_gates[index],
                          idealized_grasp=True, grasp_scope="Ball center follows measured dropper flange while open fingers are commanded; no grasp acquisition/closure simulation. Release removes ideal attachment at the measured center with zero prescribed ball velocity.",
                          settle_gate=gate_metrics[index], settle_consecutive_frames=int(settled_count[index]),
                          release_block_reason=reason[index],
                          reason=reason[index],
                          approach_duration_s=schedules[index]["duration_s"],
                          settling_duration_s=release_time-schedules[index]["duration_s"],
                          native_collision_scope="Unchanged native model excludes within-arm pairs. Separate pre-release CPU measured-path check includes nonadjacent within-arm pairs with unchanged mechanical/mount/grasp exclusions; its sampled scope is recorded in actual_path_gate. Native enabled contacts checked every substep.",
                          minimum_approach_contact_distance_m=float(minima[-1,index]) if np.isfinite(minima[-1,index]) else None,
                          closest_approach_contact_geoms=[mujoco.mj_id2name(self.m,mujoco.mjtObj.mjOBJ_GEOM,int(v)) if v>=0 else None for v in collision_pairs[index]],
                          contact_protocol=dict(substeps=64,board_mode=self.board_mode,gravity_mode=self.gravity_mode),
                          q10=endpoint[index,:6].tolist(),q14=endpoint[index,6:].tolist(),
                          native_initial_q10=actual_q[index,:6].tolist(),native_initial_q14=actual_q[index,6:].tolist(),
                          board_center_m=actual_board[index].tolist(),board_normal=actual_normal[index].tolist(),
                          board_quaternion_wxyz=actual_quat[index].tolist(),
                          native_initial_ball_center_m=actual_release[index].tolist(),
                          release_ball_center_m=actual_release[index].tolist(),
                          requested_release_ball_center_m=target_ball[index].tolist(),
                          calibrated_geometry_sha256=self.compiled_geometry["geometry_sha256"])
            flight_boards=self.last_motion_arrays["board_world"][release_frame:,index]
            result["max_flight_board_translation_m"]=float(np.linalg.norm(flight_boards[:,:3,3]-actual_board[index],axis=1).max())
            result["board_rebound_normal_scope"]="Measured release board normal; subsequent servo-held board motion is separately recorded, not inferred from commanded pose"
            if released[index]:
                trace = {key: (value[:, index] if value.ndim>=2 and key!="time_s" else value) for key,value in arrays.items()}
                scored = score_trace(self.scene,bucket[index],actual_normal[index],self.calibration,trace)
                independent = oracle_score(self.scene,bucket[index],actual_normal[index],self.calibration,trace)
                _same(scored,independent)
                result.update(scored,scalar_score_audit_passed=True,score_adapter_version=VERSION)
                result["trajectory_m"] = arrays["position_m"][::256,index].tolist()
                result["trajectory_dt_s"] = 1/60
            frames=[]
            for step in sorted(set([*range(0,frame+1,4),release_frame,frame])):
                poses=self.last_motion_arrays["body_position_m"][step,index]
                quats=self.last_motion_arrays["body_quaternion_wxyz"][step,index]
                joints=self.last_motion_arrays["actual_q_rad"][step,index]
                frames.append(dict(time=step/240,phase=phase_names[int(phase_log[step,index])],
                                   q10=joints[:6].tolist(),q14=joints[6:].tolist(),
                                   link_positions10=[[0,0,0],*poses[2:8].tolist()],
                                   link_positions14=[[self.scene["arms"]["base_spacing_m"],0,0],*poses[8:14].tolist()],
                                   board_center_m=poses[1].tolist(),board_quaternion_wxyz=quats[1].tolist(),
                                   ball=self.last_motion_arrays["ball_position_m"][step,index].tolist()))
            result["motion_trace"] = dict(version=MOTION_VERSION,frames=frames,
                release_time=release_time if released[index] else None,released=bool(released[index]),
                release_block_reason=reason[index],reason=reason[index],measured=True)
            rows.append(result)
        return rows,dict(seconds=time.monotonic()-started,batch_worlds=self.n,actual_shots=count,
                         native_releases=int(sum(released[:count])),approach_and_settle_sim_s=release_time,
                         flight_sim_s=4.,native_flight_wall_s=flight_wall_s,execution_version=VERSION)


def save_driven_batch(env, rows, timing, directory):
    """Persist dense evidence before publishing any successful result."""
    from pathlib import Path
    from .benchmark_verify import digest, sha
    from .sweep_worker import atomic
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    flight=directory/"driven-flight.npz"
    motion=directory/"driven-motion.npz"
    for path in (flight,motion,directory/"driven-measurement.json"):
        if path.exists():
            raise FileExistsError("Refusing to replace driven execution evidence: "+str(path))
    arrays=dict(env.last_arrays,record_ids=np.asarray([row["id"] for row in rows]))
    np.savez_compressed(flight,**arrays)
    np.savez_compressed(motion,**env.last_motion_arrays,record_ids=np.asarray([row["id"] for row in rows]))
    for index,row in enumerate(rows):
        row.update(native_cache_file=flight.name,native_cache_sha256=sha(flight),native_cache_row=index,
                   motion_cache_file=motion.name,motion_cache_sha256=sha(motion),motion_cache_row=index)
    atomic(directory/"driven-measurement.json",dict(version=VERSION,rows=rows,timing=timing,
        effective_options=copy.deepcopy(env.effective_options),compiled_geometry=copy.deepcopy(env.compiled_geometry),
        native_identity=dict(effective_options=copy.deepcopy(env.effective_options),
            compiled_geometry=copy.deepcopy(env.compiled_geometry),scene_sha256=digest(env.scene),
            board_mode=env.board_mode,gravity_mode=env.gravity_mode)))
    return rows


def run_driven(native, expected, directory, manifest, *, notify=None):
    """One-shot UI adapter. Caller owns the4090 lease and process lifetime."""
    from pathlib import Path
    from .expanded_actions import WIDE_BOUNDS
    from .sweep_worker import atomic
    env=DrivenEnvironment(native["ref"]["scene"],Path(native["assets"]),
        native["calibration"].get("score_config",native["calibration"]),n=1,bounds=WIDE_BOUNDS)
    if any(getattr(env,key)!=value for key,value in expected.items()):
        raise RuntimeError("Driven native options or geometry differ from audited setup")
    if notify:notify(dict(status="moving_simulated_arms",message="Moving simulated arms along the checked paths, then settling"))
    rows,timing=env.run([manifest],record=True,progress=notify)
    row=save_driven_batch(env,rows,timing,directory)[0]
    atomic(Path(directory)/"measurement.json",dict(request_sha256=manifest["request_sha256"],row=row,timing=timing))
    released=row["native_release"]
    capture=bool(released and row["complete_success"] and not row["invalid_physics"])
    trajectory=[dict(time=float(t),ball=p.tolist()) for t,p in zip(env.last_arrays["time_s"][::256],env.last_arrays["position_m"][::256,0])] if released else []
    return dict(status="completed" if released else "blocked",native_release=released,released=released,capture=capture,
        outcome=row.get("route_class","release_blocked") if capture else "flight_miss" if released else "release_blocked",
        retention_s=row.get("max_retention_s",0.),trajectory=trajectory,motion_trace=row["motion_trace"],
        settle_gate=row["settle_gate"],settling_duration_s=row["settling_duration_s"],approach_duration_s=row["approach_duration_s"],
        actual_path_gate=row["actual_path_gate"],
        reason=row["release_block_reason"],execution_version=VERSION,idealized_grasp=True,
        native_cache_sha256=row["native_cache_sha256"],native_release_id=row["id"],
        scoring_version=row.get("scoring_version"),scalar_score_audit_passed=row.get("scalar_score_audit_passed",False))
