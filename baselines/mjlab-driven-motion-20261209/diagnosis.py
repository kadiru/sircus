"""Reconstruct the two driven-shot losses from saved evidence, CPU only.

Run with the pinned Sircus source on PYTHONPATH, CUDA_VISIBLE_DEVICES empty:
  python diagnosis.py --study /path/to/driven-shot-comparison-v2
No simulation steps, GPU allocation, service calls, or new drops are performed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from sircus.mjlab.calibrated_score import FORCE_NAMES
from sircus.mjlab.contact_model import make_model


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(study):
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES empty for this CPU-only analysis")
    contract = json.loads((study / "contract.json").read_text())
    measurements = {mode: json.loads((study / mode / (mode + "-measurement.json")).read_text())
                    for mode in ("held", "driven")}
    flights = {mode: np.load(study / mode / (mode + "-flight.npz"), allow_pickle=False)
               for mode in measurements}
    motion = np.load(study / "driven/driven-motion.npz", allow_pickle=False)
    _, model = make_model(contract["scene"], Path(contract["assets"]), "articulated")
    data = mujoco.MjData(model)
    joints = [model.jnt_qposadr[model.joint(f"Arm{arm}/joint{i}").id]
              for arm in (10, 14) for i in range(1, 7)]
    ball_q = model.jnt_qposadr[model.joint("ball/free").id]
    ball_geom = model.geom("ball/geom").id
    bucket_mocap = model.body_mocapid[model.body("bucket").id]
    records = []
    for index in (3, 5):
        result = dict(case=f"{index+1:02d}", zero_based_world_index=index,
                      bucket_xy_mm=(np.asarray(contract["shots"][index]["bucket_xy_m"]) * 1000).tolist())
        for mode in measurements:
            row = measurements[mode]["rows"][index]
            archive = flights[mode]
            force = archive["forces_N"][:, index]
            position = archive["position_m"][:, index]
            velocity = archive["velocity_m_s"][:, index]
            times = archive["time_s"]
            episodes = []
            for column, surface in enumerate(FORCE_NAMES):
                active = force[:, column] > .01
                starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
                ends = np.flatnonzero(active & ~np.r_[active[1:], False]) + 1
                for start, end in zip(starts, ends):
                    if times[start] > .96:
                        continue
                    event = dict(surface=surface, start_native_tick=int(start), end_native_tick_exclusive=int(end),
                                 start_s=float(times[start]), end_s=float(times[end]),
                                 ball_position_at_start_m=position[start].astype(float).tolist(),
                                 ball_velocity_at_first_post_contact_state_m_s=velocity[end].astype(float).tolist(),
                                 peak_force_N=float(force[start:end, column].max()))
                    if surface == "robot":
                        peak = int(start + np.argmax(force[start:end, column]))
                        data.qpos[:] = model.qpos0
                        if mode == "held":
                            q = np.r_[row["q10"], row["q14"]]
                            q_scope = "Exact held command joints"
                        else:
                            release_frame = int(motion["release_frame"][index])
                            frame_time = float(times[peak] * 240 + release_frame)
                            first = int(frame_time)
                            alpha = frame_time - first
                            q = (motion["actual_q_rad"][first, index] * (1-alpha)
                                 + motion["actual_q_rad"][first+1, index] * alpha)
                            q_scope = "Linear interpolation between measured 240 Hz joint samples at the recorded native peak-force tick"
                        data.qpos[joints] = q
                        for side in ("left", "right"):
                            data.qpos[model.jnt_qposadr[model.joint(f"Arm10/finger_{side}_joint").id]] = .025
                        data.qpos[ball_q:ball_q+3] = position[peak]
                        data.qpos[ball_q+3:ball_q+7] = [1, 0, 0, 0]
                        data.mocap_pos[bucket_mocap] = [*row["bucket_xy_m"], 0]
                        mujoco.mj_forward(model, data)
                        reconstructed = []
                        for contact in data.contact[:data.ncon]:
                            a, b = map(int, contact.geom)
                            if ball_geom not in (a, b):
                                continue
                            other = b if a == ball_geom else a
                            name = model.geom(other).name
                            if name.startswith(("Arm10/", "Arm14/")):
                                reconstructed.append(dict(geom=name, signed_distance_m=float(contact.dist)))
                        event["cpu_link_reconstruction"] = dict(native_peak_tick=peak, joint_state_scope=q_scope,
                            contacts=reconstructed, scope="CPU forward geometry at recorded ball position; link identity is reconstructed, not a saved native robot-contact geometry ID")
                    episodes.append(event)
            result[mode] = dict(capture=bool(row["route_success"] and not row["invalid_physics"]),
                                whole_ball_entry=bool(row["whole_ball_entry"]),
                                route_class=row["route_class"], max_retention_s=row["max_retention_s"],
                                measured_release_board_center_m=row["board_center_m"],
                                measured_release_ball_center_m=row["native_initial_ball_center_m"],
                                contact_episodes_through_0_96_s=sorted(episodes, key=lambda event: event["start_s"]))
            if mode == "driven":
                release = int(motion["release_frame"][index])
                boards = motion["board_world"][release:, index]
                initial = boards[0]
                angles = np.rad2deg(Rotation.from_matrix(boards[:, :3, :3] @ initial[:3, :3].T).magnitude())
                result[mode].update(release_gate=row["settle_gate"],
                    maximum_board_translation_from_release_mm=float(np.linalg.norm(boards[:, :3, 3]-initial[:3, 3], axis=1).max()*1000),
                    maximum_board_rotation_from_release_deg=float(angles.max()),
                    maximum_joint_deviation_from_release_rad=float(abs(motion["actual_q_rad"][release:, index]-motion["actual_q_rad"][release, index]).max()),
                    measured_path_gate_passed=bool(row["actual_path_gate"]["passed"]))
        result["observed_summary"] = (
            "Both approaches passed and released. The driven board rebound had lower upward velocity. "
            "Both versions contacted board-arm link 3; the driven contact was earlier and the ball subsequently contacted the bucket but never fully entered."
            if index == 3 else
            "Both approaches passed and released. The driven board rebound had lower upward velocity. "
            "The held shot reached the table then the bucket. The driven shot additionally contacted board-arm link 3 before the table, acquired greater sideways velocity, and never fully entered the bucket."
        )
        result["inference"] = "Servo-held board recoil and the changed contact sequence are consistent with the lost capture. This comparison changed the approach and post-release arm holding protocol together; it does not isolate board recoil as the sole cause."
        records.append(result)
    evidence = {name: sha(study/name) for name in (
        "contract.json", "held/held-measurement.json", "held/held-flight.npz",
        "driven/driven-measurement.json", "driven/driven-flight.npz", "driven/driven-motion.npz")}
    script = Path(__file__).resolve()
    output = dict(version="sircus-driven-loss-diagnosis-v1", computation="CPU-only read of frozen evidence; zero new drops",
        evidence_sha256=evidence, cases=records,
        method=dict(force_threshold_N=.01, force_channel_order=list(FORCE_NAMES), native_dt_s=1/(240*64),
            contact_episode_rule="Consecutive intervals whose measured force exceeds 0.01 N; event end identifies the first post-contact state",
            motion_cadence_hz=240, script=script.name, script_sha256=sha(script),
            reproduce="CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 PYTHONPATH=<pinned source> <pinned Python> diagnosis.py --study <study directory>",
            CPU_geometry="Existing contact_model.make_model and mujoco.mj_forward; no mj_step or native rollout",
            metadata_caveat="settling_duration_s includes waiting for the longest parallel approach. It is not a convergence-time measurement."),
        limits=["Ten previously inspected bucket positions, one matched release per protocol; not a generalization or repeatability estimate.",
                "Ball attachment before release is idealized, with open finger commands; pickup and grasp closure are not simulated.",
                "Native dynamics excludes within-arm collisions; the actual approach additionally passed a separately sampled CPU geometry gate before release.",
                "The board-first scorer uses the measured release board normal. Subsequent board pose is recorded at 240 Hz, not as a normal supplied at every contact tick.",
                "CPU reconstructed robot-link identities are supported by contact geometry at measured/interpolated state, distinct from directly logged aggregate robot force."])
    destination = study/"diagnosis.json"
    if destination.exists():
        old = json.loads(destination.read_text())
        if old != output:
            raise FileExistsError("Refusing to overwrite a different diagnosis")
    else:
        destination.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    print(json.dumps(dict(path=str(destination), sha256=sha(destination), script_sha256=sha(script))))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--study",type=Path,required=True)
    main(parser.parse_args().study)
