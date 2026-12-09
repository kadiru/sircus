"""Opt-in finite-board recontact forecast and checked-baseline preservation.

This is a nominal geometric ranking proxy, not a capture or retention model.
It adds one board recontact to the existing effective-rebound approximation.
The selected request is always one of the two unchanged, already checked
commands. No observed flight, capture label, native probe or model fit is used.
"""
from __future__ import annotations

import copy
import math
import itertools

import numpy as np

from .benchmark_verify import digest
from .consistent_flight_selector import _descending_time, member_flight
from .intergrid_flight_ranker import FlightRanker, board_launch, rebound
from .postik_ranker_plan import _request_proofs, physical_request

VERSION = 'sircus-finite-board-recontact-v2'
SELECTION_VERSION = 'sircus-preserve-checked-baseline-recontact-v1'
MINIMUM_IMPROVEMENT_M = .005
MAX_BOARD_CONTACTS = 2
MAX_TABLE_CONTACTS = 1
SEGMENT_HORIZON_S = 1.5
TIME_EPS_S = 1e-7
GEOMETRY_EPS_M = 1e-9
SCOPE = ('Nominal instantaneous sphere/finite-oriented-box contacts with the frozen '
         'effective rebound coefficients; at most two board contacts and one table '
         'contact. Arm, rim, bucket-wall and floor rebound dynamics and retention '
         'are not modeled. Their occurrence is not a task failure. No observed '
         'outcomes enter selection. Arms remain at checked endpoints.')


def description():
    return dict(version=VERSION, selection_version=SELECTION_VERSION,
        maximum_board_contacts=MAX_BOARD_CONTACTS,
        maximum_table_contacts=MAX_TABLE_CONTACTS,
        per_segment_horizon_s=SEGMENT_HORIZON_S,
        minimum_improvement_m=MINIMUM_IMPROVEMENT_M,
        baseline_policy='Preserve exact checked current request on unknown prediction, tie, or insufficient improvement',
        replacement_policy='Both forecasts supported; challenger score positive and more than 5 mm above baseline',
        board_contact_model='Sphere against all six faces, twelve edges and eight corners of the finite oriented box',
        scoring_policy='Unchanged historical minimum of rim and arm clearance; table route also includes table-edge margin',
        prediction_uses_observed_outcomes=False, scope=SCOPE)


def _vector(value, size, name):
    out = np.asarray(value, dtype=float)
    if out.shape != (size,) or not np.isfinite(out).all():
        raise ValueError('Finite '+name+' required')
    return out


def _board(board, size):
    board = np.asarray(board, dtype=float)
    size = _vector(size, 3, 'board dimensions')
    if (board.shape != (4, 4) or not np.isfinite(board).all() or np.any(size <= 0)
            or not np.allclose(board[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
            or not np.allclose(board[:3,:3].T @ board[:3,:3], np.eye(3), atol=1e-7, rtol=0)
            or not math.isclose(float(np.linalg.det(board[:3,:3])), 1., abs_tol=1e-7)):
        raise ValueError('Rigid board transform and positive dimensions required')
    return board, size


def _polynomial_roots(coefficients):
    """Bounded positive real roots, refined before geometric verification."""
    coefficients = np.asarray(coefficients,dtype=float)
    scale = float(np.max(np.abs(coefficients)))
    if not math.isfinite(scale) or scale == 0:
        return []
    coefficients = np.polynomial.polynomial.polytrim(coefficients/scale,tol=1e-14)
    if len(coefficients) <= 1:
        return []
    derivative = np.polynomial.polynomial.polyder(coefficients)
    roots=[]
    for root in np.polynomial.polynomial.polyroots(coefficients):
        if abs(root.imag) > 1e-7*max(1.,abs(root.real)):
            continue
        time=float(root.real)
        if not TIME_EPS_S < time <= SEGMENT_HORIZON_S+TIME_EPS_S:
            continue
        for _ in range(3):
            value=np.polynomial.polynomial.polyval(time,coefficients)
            slope=np.polynomial.polynomial.polyval(time,derivative)
            if abs(slope) <= 1e-14:
                break
            refined=time-value/slope
            if not math.isfinite(refined) or not TIME_EPS_S < refined <= SEGMENT_HORIZON_S+TIME_EPS_S:
                break
            time=float(refined)
        if TIME_EPS_S < time <= SEGMENT_HORIZON_S:
            roots.append(time)
    return sorted(roots)


def next_board_contact(origin, velocity, gravity, board, size, radius):
    """Earliest sphere contact with the complete finite oriented board box.

    In board coordinates the center follows a quadratic curve. Each face,
    cylindrical edge and spherical corner of the radius-expanded box supplies
    a polynomial of degree at most four. Every accepted root must also match
    the independently clamped closest point on the actual box and have an
    incoming normal velocity. No infinite-plane or top-normal edge surrogate
    is used. Roots after the fixed segment horizon are not extrapolated.
    """
    board, size = _board(board, size)
    origin = _vector(origin,3,'origin'); velocity = _vector(velocity,3,'velocity')
    gravity = _vector(gravity,3,'gravity')
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('Positive radius required')
    rotation,center,half = board[:3,:3],board[:3,3],size/2
    local_origin=rotation.T @ (origin-center)
    local_velocity=rotation.T @ velocity
    local_gravity=rotation.T @ gravity
    # Column j holds the constant/linear/quadratic coefficients for axis j.
    trajectory=np.stack((local_origin,local_velocity,.5*local_gravity))
    contacts=[]
    # A zero means the closest point is free inside this axis's interval;
    # -1/+1 fixes the closest point on the corresponding box boundary.
    for feature in itertools.product((-1,0,1),repeat=3):
        if feature==(0,0,0):
            continue
        squared=np.zeros(5);squared[0]=-radius*radius
        for axis,sign in enumerate(feature):
            if sign:
                delta=trajectory[:,axis].copy();delta[0]-=sign*half[axis]
                term=np.polynomial.polynomial.polymul(delta,delta)
                squared[:len(term)]+=term
        for time in _polynomial_roots(squared):
            local=local_origin+local_velocity*time+.5*local_gravity*time*time
            # This root must belong to the selected finite feature, not its
            # infinite extension. Boundary ties are harmless and deduplicated
            # by selecting the earliest physical point below.
            if any((abs(local[axis]) > half[axis]+GEOMETRY_EPS_M if not sign
                    else sign*local[axis] < half[axis]-GEOMETRY_EPS_M)
                   for axis,sign in enumerate(feature)):
                continue
            closest=np.clip(local,-half,half)
            delta=local-closest
            distance=float(np.linalg.norm(delta))
            if abs(distance-radius) > max(1e-8,radius*1e-6) or distance <= 0:
                continue
            normal_local=delta/distance
            if float((local_velocity+local_gravity*time)@normal_local) >= -1e-9:
                continue
            normal=rotation@normal_local
            point=rotation@local+center
            contact=rotation@closest+center
            active=int(np.count_nonzero(np.abs(delta)>distance*1e-8))
            kind={1:'face',2:'edge',3:'corner'}[active]
            contacts.append(dict(time_s=time,center_m=point.tolist(),
                contact_point_m=contact.tolist(),board_local_contact_m=closest.tolist(),
                normal_m=normal.tolist(),kind=kind,
                edge_margin_m=float(min(half[:2]-np.abs(closest[:2]))),
                sphere_box_distance_m=distance,
                sphere_box_distance_residual_m=distance-radius))
    return min(contacts,key=lambda event:event['time_s']) if contacts else None


def _table_event(origin, velocity, gravity, center, half, radius):
    time = _descending_time(origin[2], velocity[2], center[2]+half[2]+radius, gravity[2])
    if time is None or time <= TIME_EPS_S:
        return None
    point = origin+velocity*time+.5*gravity*time*time
    margin = float(min(half[:2]-np.abs(point[:2]-center[:2])))
    if margin < -radius:
        return None
    return dict(time_s=float(time), center_m=point.tolist(), edge_margin_m=margin,
                kind='face' if margin >= 0 else 'uncertain_edge')


def _possible_bucket_contact(origin, velocity, gravity, bucket, radius, outer_radius, floor, rim, horizon):
    """Conservative envelope only, used before continuing a failed rim forecast.

    Entering the expanded bucket cylinder may contact a wall/rim; its bounce
    is unmodeled. This never rejects an observed capture or a clear descending
    aperture. It only prevents treating a possibly colliding arc as free flight
    on its way to a later modeled board/table contact.
    """
    p = origin[:2]-np.asarray(bucket); v = velocity[:2]
    extent = outer_radius+radius
    a,b,c = float(v@v), 2*float(p@v), float(p@p)-extent*extent
    times = [0., horizon]
    if a > 1e-16:
        disc = b*b-4*a*c
        if disc >= 0:
            times.extend(t for t in ((-b-math.sqrt(disc))/(2*a),(-b+math.sqrt(disc))/(2*a)) if 0 <= t <= horizon)
    for z in (floor-radius, rim+radius):
        a,b,c = .5*gravity[2], velocity[2], origin[2]-z
        disc = b*b-4*a*c
        if disc >= 0:
            times.extend(t for t in ((-b-math.sqrt(disc))/(2*a),(-b+math.sqrt(disc))/(2*a)) if 0 <= t <= horizon)
    times = sorted(set(times))
    for lo,hi in zip(times[:-1], times[1:]):
        mid = (lo+hi)/2
        xyz = origin+velocity*mid+.5*gravity*mid*mid
        if (floor-radius <= xyz[2] <= rim+radius
                and np.linalg.norm(xyz[:2]-bucket) <= extent):
            return float(lo)
    return None


def predict_geometry(board, board_size, release, bucket, geom, coefficients,
                     table_center, table_half, outer_bucket_radius, *, clearance=None):
    """Pure forecast from pre-release geometry; no native simulator is used."""
    board, board_size = _board(board, board_size)
    release = _vector(release,3,'release'); bucket = _vector(bucket,2,'bucket')
    gravity = _vector(geom['gravity_m_s2'],3,'gravity')
    if np.any(gravity[:2] != 0) or gravity[2] >= 0:
        raise ValueError('Vertical downward gravity required')
    radius = float(geom['ball_radius_m'])
    table_center = _vector(table_center,3,'table center'); table_half = _vector(table_half,3,'table half dimensions')
    coeff = _vector(coefficients,4,'rebound coefficients')
    if clearance is None:
        raise ValueError('An explicit finite arm-clearance predictor is required')
    if np.any(coeff < 0) or np.any(coeff > 1) or np.any(table_half <= 0):
        raise ValueError('Bounded rebound coefficients and positive table dimensions required')
    be,bt,te,tt = coeff
    result = dict(version=VERSION, board_launch_m=None, board_velocity_m_s=None,
        table_contact_m=None, direct=None, table=None, predicted_route=None, score_m=None,
        board_contacts=[], modeled_board_contacts=0, table_contacts=[], segments=[],
        supported=False, uncertainty=[], scope=SCOPE)
    launch = board_launch(board,board_size,release,radius,gravity[2],be,bt)
    if launch is None:
        result['uncertainty']=['no_supported_first_top_face_contact']
        return result
    origin, velocity = launch
    fall_time = math.sqrt(2*(release[2]-origin[2])/-gravity[2])
    normal = board[:3,2]
    contact = origin-radius*normal
    first_local = board[:3,:3].T @ (contact-board[:3,3])
    result.update(board_launch_m=origin.tolist(),board_velocity_m_s=velocity.tolist())
    result['board_contacts'].append(dict(index=1,time_from_release_s=fall_time,
        center_m=origin.tolist(),contact_point_m=contact.tolist(),
        incoming_velocity_m_s=[0.,0.,gravity[2]*fall_time],outgoing_velocity_m_s=velocity.tolist(),
        normal_m=normal.tolist(),feature='face',
        edge_margin_m=float(min(board_size[:2]/2-np.abs(first_local[:2])))))
    elapsed = fall_time
    prior_clearance = math.inf
    scores = {}
    for _ in range(MAX_BOARD_CONTACTS+MAX_TABLE_CONTACTS+2):
        board_hit = next_board_contact(origin,velocity,gravity,board,board_size,radius)
        table_hit = _table_event(origin,velocity,gravity,table_center,table_half,radius)
        events = [(e['time_s'],name,e) for name,e in (('board',board_hit),('table',table_hit)) if e is not None]
        next_time,kind,event = min(events,key=lambda row:row[0]) if events else (math.inf,None,None)
        flight = member_flight(origin,velocity,bucket,geom)
        rim_end = flight['rim_band_end_s']
        route = 'table' if result['table_contacts'] else 'direct'
        segment = dict(origin_m=origin.tolist(),velocity_m_s=velocity.tolist(),
            start_time_from_release_s=elapsed,next_event=kind,
            next_event_time_from_release_s=None if event is None else elapsed+next_time,
            rim_band_end_time_from_release_s=None if rim_end is None else elapsed+rim_end,
            rim_precedes_next_contact=bool(rim_end is not None and rim_end < next_time-TIME_EPS_S))
        result['segments'].append(segment)
        if rim_end is not None and rim_end <= SEGMENT_HORIZON_S and rim_end < next_time-TIME_EPS_S:
            arm = float(clearance(origin,velocity,rim_end))
            if not math.isfinite(arm):
                raise ValueError('Finite arm-clearance prediction required')
            arm = min(prior_clearance,arm)
            score = min(arm,float(flight['conservative_rim_band_clearance_m']))
            if result['table_contacts']:
                score = min(score, result['table_contacts'][0]['edge_margin_m'])
            candidate = dict(rim_xy_m=flight['first_descending_center_rim']['xy_m'],
                rim_clearance_m=float(flight['conservative_rim_band_clearance_m']),
                arm_clearance_m=arm, rim_band_start_time_from_release_s=elapsed+flight['rim_band_start_s'],
                rim_band_end_time_from_release_s=elapsed+rim_end,
                board_contacts_before_rim=len(result['board_contacts']))
            if route not in scores or score > scores[route]:
                scores[route] = score
                result[route] = candidate
            # A complete nominal clear aperture ends the useful free-flight
            # forecast. Later bucket retention is not predicted.
            if candidate['rim_clearance_m'] >= 0:
                break
        if event is None or next_time > SEGMENT_HORIZON_S:
            if not scores:
                result['uncertainty'].append('no_supported_rim_or_contact_within_horizon')
            break
        possible = _possible_bucket_contact(origin,velocity,gravity,bucket,radius,
            outer_bucket_radius,geom['floor_m'],geom['rim_m'],next_time)
        if possible is not None and possible < next_time-TIME_EPS_S:
            result['uncertainty'].append('possible_bucket_contact_before_continued_forecast')
            segment['possible_bucket_contact_time_from_release_s'] = elapsed+possible
            break
        if kind == 'table' and event['kind'] != 'face':
            result['uncertainty'].append(kind+'_edge_contact_unmodeled')
            break
        if kind == 'board' and len(result['board_contacts']) >= MAX_BOARD_CONTACTS:
            result['uncertainty'].append('third_board_contact_unmodeled')
            break
        if kind == 'table' and len(result['table_contacts']) >= MAX_TABLE_CONTACTS:
            result['uncertainty'].append('second_table_contact_unmodeled')
            break
        segment_clearance = float(clearance(origin,velocity,next_time))
        if not math.isfinite(segment_clearance):
            raise ValueError('Finite arm-clearance prediction required')
        prior_clearance = min(prior_clearance,segment_clearance)
        incoming = velocity+gravity*next_time
        normal = np.asarray(event['normal_m']) if kind == 'board' else np.array([0.,0.,1.])
        outgoing = rebound(incoming,normal,be if kind == 'board' else te,bt if kind == 'board' else tt)
        elapsed += next_time
        contact_row = dict(index=len(result[kind+'_contacts'])+1,time_from_release_s=elapsed,
            center_m=event['center_m'],contact_point_m=(np.asarray(event['center_m'])-radius*normal).tolist(),
            incoming_velocity_m_s=incoming.tolist(),outgoing_velocity_m_s=outgoing.tolist(),
            normal_m=normal.tolist(),feature=event['kind'],
            edge_margin_m=event['edge_margin_m'])
        result[kind+'_contacts'].append(contact_row)
        if kind == 'table':
            result['table_contact_m'] = event['center_m']
        origin,velocity = np.asarray(event['center_m']),outgoing
    result['modeled_board_contacts'] = len(result['board_contacts'])
    if scores:
        route = max(scores,key=scores.__getitem__)
        result.update(predicted_route=route,score_m=scores[route])
    result['supported'] = bool(scores and not result['uncertainty'])
    return result


def select_predictions(baseline, expanded, predictions):
    """Preserve baseline on every unsupported/tied/non-improving comparison."""
    layout = dict(id=baseline['context_id'],bucket_xy_m=baseline['bucket_xy_m'],
                  stratum=baseline.get('stratum'))
    for request in (baseline,expanded):
        _request_proofs(request,layout,None)
    predictions = copy.deepcopy(predictions)
    for prediction in predictions.values():
        score = prediction.get('score_m')
        if score is not None and (type(score) not in (int,float) or not math.isfinite(score)):
            prediction.update(score_m=None,supported=False)
            prediction.setdefault('uncertainty',[]).append('nonfinite_or_invalid_score')
    a,b = predictions['current'],predictions['expanded']
    good = lambda p: p.get('supported') is True and type(p.get('score_m')) in (float,int) and math.isfinite(p['score_m'])
    improvement = b['score_m']-a['score_m'] if good(a) and good(b) else None
    replace = improvement is not None and b['score_m'] > 0 and improvement > MINIMUM_IMPROVEMENT_M
    reason = ('positive_corrected_margin_exceeds_checked_baseline' if replace else
        'preserved_baseline_unknown_prediction' if improvement is None else
        'preserved_baseline_nonpositive_challenger' if b['score_m'] <= 0 else
        'preserved_baseline_tie_or_insufficient_improvement')
    selected = 'expanded' if replace else 'current'
    return dict(version=SELECTION_VERSION,selected=selected,request=copy.deepcopy(expanded if replace else baseline),
        reason=reason,predictions=copy.deepcopy(predictions),improvement_m=improvement,
        minimum_improvement_m=MINIMUM_IMPROVEMENT_M,
        baseline_command_sha256=digest(physical_request(baseline)),
        expanded_command_sha256=digest(physical_request(expanded)),
        selected_command_sha256=digest(physical_request(expanded if replace else baseline)),
        baseline_preserved=True,scope='Two authenticated already-checked commands; no new IK, planning-budget claim, native labels or changed command')


class BoardRecontactRanker(FlightRanker):
    def predict(self,request):
        old = super().predict(request)
        bucket = request['bucket_xy_m']
        colliders = self.clearance.colliders(request['selected_q10'],request['selected_q14'],bucket)
        board = np.eye(4)
        board[:3,:3] = self.clearance.d.geom_xmat[self.board_geom].reshape(3,3)
        board[:3,3] = self.clearance.d.geom_xpos[self.board_geom]
        release = np.asarray(request['values'][:3],dtype=float)
        release[2] += request['values'][4]+self.radius
        # Circumscribed radius from the calibrated polygon; outer margin also
        # includes the native wall thickness retained in scene geometry.
        result = predict_geometry(board,self.board_size,release,bucket,self.geom,self.coefficients,
            self.table_center,self.table_half,self.outer_bucket_radius,
            clearance=lambda p,v,t:self._clearance(p,v,t,colliders))
        result['old_forecast'] = old
        return result

    def __init__(self,scene,calibration,assets,rule):
        super().__init__(scene,calibration,assets,rule)
        self.outer_bucket_radius = max(float(scene['bucket'][key])/2 for key in ('outer_top_diameter_m','outer_bottom_diameter_m'))

    def select(self,baseline,expanded):
        return select_predictions(baseline,expanded,
            dict(current=self.predict(baseline),expanded=self.predict(expanded)))
