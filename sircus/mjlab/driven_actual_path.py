"""CPU gate of the measured actuator approach, before the ball is released.

The desired path retains its original5mm certificate. This separate check asks
whether the measured motion is nonpenetrating, including same-arm pairs excluded
from native dynamics. It is finite sampled geometry, not continuous proof.
"""
from __future__ import annotations

import math
import time

import numpy as np

VERSION="sircus-driven-measured-path-nonpenetration-v1"
PROTOCOL=dict(recorded_hz=240,maximum_joint_variation_between_checks_rad=math.radians(.5),
              required_measured_clearance_m=0.,witness_consistency_tolerance_m=1e-5,
              scope="Measured240Hz states, sampled at at most0.5deg cumulative maximum-joint variation and every phase boundary; native enabled-pair contacts additionally checked at every substep")


def sample_indices(q, phases):
    q=np.asarray(q,float);phases=np.asarray(phases)
    if q.ndim!=2 or q.shape[1]!=12 or len(q)<2 or phases.shape!=(len(q),) or not np.isfinite(q).all():
        raise ValueError("Finite measured joints and matching phases required")
    step=PROTOCOL["maximum_joint_variation_between_checks_rad"]
    changes=np.max(abs(np.diff(q,axis=0)),axis=1)
    if np.any(changes>step):
        raise ValueError("Measured motion exceeded the geometric sampling bound in one recorded frame")
    keep={0,len(q)-1};accumulated=0.
    for i,change in enumerate(changes,1):
        if accumulated+change>step:
            keep.add(i-1);accumulated=0.
        accumulated+=float(change)
        if phases[i]!=phases[i-1]:
            keep.update((i-1,i));accumulated=0.
    return sorted(keep)


class ActualPathGate:
    def __init__(self,scene,assets,bucket_xy):
        from .transit_audit import GeometricGate
        self.gate=GeometricGate(scene,assets,bucket_xy,clearance_m=0.)
        self.pairs=np.asarray(self.gate.pairs,dtype=int)
        self.allowed={frozenset(pair) for pair in self.pairs}

    def check(self,q,ball):
        gate=self.gate;m,d=gate.m,gate.d
        lower=np.r_[gate.native.limits10[:,0],gate.native.limits14[:,0]]
        upper=np.r_[gate.native.limits10[:,1],gate.native.limits14[:,1]]
        if not np.isfinite(q).all() or (q<lower).any() or (q>upper).any():
            return dict(passed=False,reason="actual_path_uncertain",detail="joint_limits_or_nonfinite")
        gate.state(q)
        # Audit the recorded carried center as well as both measured arms.
        d.qpos[gate.native.ball:gate.native.ball+3]=ball
        gate.mj.mj_forward(m,d)
        for contact in d.contact[:d.ncon]:
            a,b=map(int,contact.geom)
            if frozenset((a,b)) in self.allowed and contact.dist<0:
                return dict(passed=False,reason="actual_path_collision",pair=[gate.names[a],gate.names[b]],distance_m=float(contact.dist))
        rotations=d.geom_xmat.reshape(m.ngeom,3,3)
        centers=d.geom_xpos+np.einsum("nij,nj->ni",rotations,m.geom_aabb[:,:3])
        extents=np.einsum("nij,nj->ni",abs(rotations),m.geom_aabb[:,3:])
        low,high=centers-extents,centers+extents
        a,b=self.pairs.T
        separation=np.maximum(np.maximum(low[a]-high[b],low[b]-high[a]),0.)
        lower_bounds=np.linalg.norm(separation,axis=1)
        closest=None;minimum=float(lower_bounds.min(initial=1.))
        # Positive box separation is already a conservative proof. Only pairs
        # whose enclosing boxes overlap need a native convex distance query.
        for pair_index in np.flatnonzero(lower_bounds==0):
            a,b=map(int,self.pairs[pair_index]);witness=np.zeros(6)
            distance=float(gate.mj.mj_geomDistance(m,d,a,b,.25,witness))
            reliable=math.isfinite(distance) and (distance>=.249 or abs(np.linalg.norm(witness[:3]-witness[3:])-abs(distance))<=1e-5)
            if reliable and distance>0:
                continue
            # A positive separating-axis lower bound can resolve an unreliable
            # mesh-distance query without treating its zero as a collision.
            gate.world_points=[p@rotations[i].T+d.geom_xpos[i] for i,p in enumerate(gate.local_points)]
            separating=gate.separation_lower_bound(a,b)
            if separating>1e-9:
                continue
            if reliable and distance<0:
                return dict(passed=False,reason="actual_path_collision",pair=[gate.names[a],gate.names[b]],distance_m=distance)
            if not reliable:
                return dict(passed=False,reason="actual_path_uncertain",pair=[gate.names[a],gate.names[b]],detail="inconsistent_distance_witness")
            # Reliable zero is contact without observed penetration; allowed by
            # this explicit0mm gate, unlike the original desired5mm margin.
            closest=[gate.names[a],gate.names[b]]
        return dict(passed=True,reason=None,minimum_aabb_clearance_lower_bound_m=minimum,closest_touching_pair=closest)


def audit_actual_path(scene,assets,manifest,q,ball,phases,*,progress=None):
    from .benchmark_verify import digest
    started=time.monotonic()
    binding=dict(joint_trace_sha256=digest(np.asarray(q).tolist()),
                 ball_trace_sha256=digest(np.asarray(ball).tolist()),
                 phase_trace_sha256=digest(np.asarray(phases).tolist()),
                 pre_release_frame=len(q)-1)
    try:indices=sample_indices(q,phases)
    except ValueError as exc:
        return dict(version=VERSION,protocol=PROTOCOL,passed=False,reason="actual_path_uncertain",detail=str(exc),samples_checked=0,**binding)
    binding.update(selected_frame_indices=indices,selected_frames_sha256=digest(indices))
    gate=ActualPathGate(scene,assets,manifest["request"]["bucket_xy_m"])
    for count,index in enumerate(indices,1):
        checked=gate.check(q[index],ball[index])
        if not checked["passed"]:
            return dict(version=VERSION,protocol=PROTOCOL,validation_model_sha256=gate.gate.validation_model_sha256,
                        samples_checked=count,total_samples=len(indices),recorded_frames=len(q),
                        failed_frame=index,failed_time_s=index/240,elapsed_wall_s=time.monotonic()-started,**binding,**checked)
        if progress and count%500==0:
            progress(dict(status="checking_measured_motion",samples_checked=count,total_samples=len(indices)))
    return dict(version=VERSION,protocol=PROTOCOL,passed=True,reason=None,
                validation_model_sha256=gate.gate.validation_model_sha256,
                samples_checked=len(indices),total_samples=len(indices),recorded_frames=len(q),
                elapsed_wall_s=time.monotonic()-started,**binding)
