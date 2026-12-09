"""Independent evidence guards for the frozen confirmed-seed comparison."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace, ModuleType
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np

from sircus.mjlab import confirmed_seed_audit as audit
from sircus.mjlab import confirmed_seed_plan as producer
from sircus.mjlab import neural_shot_model as model
from sircus.mjlab.benchmark_verify import Checks, EvidenceError, digest, read, sha
from sircus.mjlab.sweep_worker import atomic


def fixture():
    preservation, candidates, rows = [], [], []
    for i in range(22):
        request = dict(id=f"shot-{i:02d}", values=[.40+i*.002,-.10,.30,28.,.35],
            bucket_xy_m=[.85, .1 if i%2 else -.15], board_heading_offset_deg=0.,board_twist_deg=0.,
            selected_q10=[i*.001]*6,selected_q14=[0.]*6,intended_route="table", method="historical",
            context_resolution_file="context.json",context_resolution_sha256="a"*64,
            prepared_connection_file="connection.json",prepared_connection_sha256="b"*64)
        context = f"preserve-{i:02d}" if i<16 else "target"
        if i < 16:preservation.append(dict(id=context, original=request))
        else:candidates.append(request)
        variants = [("preserve",j) for j in range(3)] if i<16 else [("search",0)]+[("repeat",j) for j in (1,2,3)]
        for variant, repeat in variants:
            rows.append(dict(id=f"{request['id']}-{variant}-{repeat}",candidate_id=request["id"],context_id=context,
                variant=variant,repeat=repeat,native_release=True,invalid_physics=False,action_substituted=False,
                q10=list(request["selected_q10"]),q14=list(request["selected_q14"]),
                values=list(request["values"]),bucket_xy_m=list(request["bucket_xy_m"]),
                board_heading_offset_deg=0.,board_twist_deg=0.,adapter_directory="native-source",
                board_first_score=dict(scoring_version="sircus-board-first-native-capture-v4",
                    route_success=True,invalid_physics=False,route_class="table",robot_contact_steps=0)))
    plan = dict(preservation=preservation,cases=[dict(id="target",candidates=candidates)])
    return plan,rows


def bundle():
    plan,rows=fixture()
    groups=audit.seed_groups(plan,rows,Checks())
    seeds=[producer._normalized(request,repeats,variant,initial=initial)
           for request,variant,repeats,initial in groups]
    binding=dict(version=producer.BINDING_VERSION,source_version=producer.SOURCE_VERSION,physics_substeps=64,
        seed_count=22,preserved_count=16,new_count=6,seeds_sha256=digest(seeds),
        files={name:"a"*64 for name in producer.SOURCE_FILES}, scene_sha256="b"*64,
        scene_identity_sha256="c"*64,contract_fingerprint="d"*64,audit_sha256="e"*64)
    return groups,seeds,binding


def checkpoint():
    value=dict(version=model.VERSION,feature_version=model.FEATURE_VERSION,feature_names=list(model.FEATURE_NAMES),
        heads=list(model.HEADS),activation="relu",architecture=[len(model.FEATURE_NAMES),*model.ARCHITECTURE])
    n=len(model.FEATURE_NAMES);layers=[]
    for width in model.ARCHITECTURE:
        layers.append(dict(weight=[[0.]*n for _ in range(width)],bias=[0.]*width));n=width
    value["layers"]=layers;value["fingerprint"]=model._digest(value)
    return value


class ConfirmedSeedAuditTests(unittest.TestCase):
    def test_event_budget_roundoff_is_narrow_and_retains_exact_boolean(self):
        label="case38/hybrid/event-0/one original decision clock and outcome-blind trigger"
        checks=Checks(); proxy=audit._SwitchClockChecks(checks)
        proxy.equal((30.000000000000455,5.0000000000001,False),(30.,5.,False),label)
        self.assertGreater(checks.count,0)
        for actual in ((30.001,5.,False),(30.,5.001,False),(30.,5.,True),(30.,5.,0),
                       (float("nan"),5.,False),(30.,float("inf"),False),(True,5.,False)):
            with self.subTest(actual=actual),self.assertRaises(EvidenceError):
                proxy.equal(actual,(30.,5.,False),label)
        with self.assertRaises(EvidenceError):
            proxy.equal((30.000000000000455,5.,False),(30.,5.,False),"another exact tuple")
        with self.assertRaises(EvidenceError):
            proxy.equal([30.,5.,False],(30.,5.,False),label)

    def test_reconstructs_all_22_settings_from_raw_releases(self):
        plan,rows=fixture();groups=audit.seed_groups(plan,rows,Checks())
        self.assertEqual(len(groups),22)
        self.assertEqual(sum(g[1]=="preserve" for g in groups),16)
        self.assertEqual(sum(g[1]=="repeat" for g in groups),6)
        self.assertEqual(sum(len(g[2]) for g in groups),66)
        self.assertEqual(sum(g[3] is not None for g in groups),6)

    def test_rejects_missing_duplicate_failed_and_relabelled_repeats(self):
        def missing(rows):rows.pop()
        def duplicate(rows):rows.append(deepcopy(rows[-1]))
        def failed(rows):rows[-1]["board_first_score"]["route_success"]=False
        def relabel(rows):rows[0]["candidate_id"]="other"
        for change in (missing,duplicate,failed,relabel):
            plan,rows=fixture();change(rows)
            with self.subTest(change=change.__name__),self.assertRaises(EvidenceError):
                audit.seed_groups(plan,rows,Checks())

    def test_capture_requires_native_v4_retention_but_allows_later_robot_bounce(self):
        _,rows=fixture();row=deepcopy(rows[0]);row["board_first_score"]["robot_contact_steps"]=8
        self.assertTrue(audit.qualified(row))
        row["board_first_score"]["invalid_physics"]=True
        self.assertFalse(audit.qualified(row))
        row["board_first_score"].update(invalid_physics=False,scoring_version="older")
        self.assertFalse(audit.qualified(row))

    def test_independent_metadata_validator_accepts_exact_producer_schema(self):
        groups,seeds,_=bundle()
        for seed,(request,variant,repeats,initial) in zip(seeds,groups,strict=True):
            audit.verify_seed_metadata(seed,request,variant,repeats,initial,Checks())
        self.assertIsNone(seeds[0]["source_initial_row_id"])
        self.assertEqual(seeds[-1]["source_variant"],"repeat")

    def test_metadata_validator_rejects_altered_geometry_joints_proofs_and_outcomes(self):
        groups,seeds,_=bundle();request,variant,repeats,initial=groups[-1]
        changes=[lambda s:s["values"].__setitem__(4,.5),lambda s:s["seed_q14"].__setitem__(0,.2),
                 lambda s:s["source_request"].update(prepared_connection_sha256="f"*64),
                 lambda s:s["source_repeat_sha256"].__setitem__(1,"f"*64),
                 lambda s:s.update(source_initial_row_sha256="f"*64),
                 lambda s:s.update(source_scope="test")]
        for change in changes:
            altered=deepcopy(seeds[-1]);change(altered)
            with self.subTest(altered=altered),self.assertRaises(EvidenceError):
                audit.verify_seed_metadata(altered,request,variant,repeats,initial,Checks())

    def test_independent_transfer_menu_matches_producer_without_changing_baseline(self):
        _,seeds,binding=bundle()
        baseline=[dict(id="old",values=[.3,-.2,.3,28.,.35],board_heading_offset_deg=0.,board_twist_deg=0.)]
        libs=dict(direct=[],table=[]);frozen=deepcopy(libs)
        configured=producer.configure(libs,seeds,binding)
        for target in ([.95,.25],[.7,-.3],[1.09,-.1]):
            layout=dict(id="fresh",bucket_xy_m=target,split="test")
            stub = ModuleType("sircus.mjlab.neural_shot_plan")
            stub.menu = lambda *args:deepcopy(baseline)
            with patch.dict(sys.modules,{"sircus.mjlab.neural_shot_plan":stub}):
                expected=audit.independent_menu(layout,libs,{},seeds,binding)
                actual=producer.confirmed_menu(layout,configured,{})
            self.assertEqual(expected,actual)
            self.assertEqual(actual[:1],baseline)
            self.assertTrue(0<len(actual)-1<=66)
            self.assertTrue(all("selected_q10" not in r for r in actual[1:]))
        self.assertEqual(libs,frozen)

    def model_fixture(self,root):
        study=root/"study";neural=root/"neural";study.mkdir();neural.mkdir()
        atomic(neural/"neural-checkpoint.json",checkpoint())
        (study/"current-checkpoint.json").write_bytes((neural/"neural-checkpoint.json").read_bytes())
        for name in ("shot-library-rows.json","route-models.json","route-history.json"):
            atomic(neural/name,dict(original=True));(study/name).write_bytes((neural/name).read_bytes())
        return study,neural

    def test_shared_checkpoint_and_old_library_are_byte_immutable(self):
        with tempfile.TemporaryDirectory() as folder:
            study,neural=self.model_fixture(Path(folder))
            audit.verify_frozen_models(study,neural,Checks())
            (study/"current-checkpoint.json").write_text((study/"current-checkpoint.json").read_text()+"\n")
            with self.assertRaisesRegex(EvidenceError,"byte-identical"):
                audit.verify_frozen_models(study,neural,Checks())
        with tempfile.TemporaryDirectory() as folder:
            study,neural=self.model_fixture(Path(folder));atomic(study/"shot-library-rows.json",dict(changed=True))
            with self.assertRaisesRegex(EvidenceError,"Unchanged baseline"):
                audit.verify_frozen_models(study,neural,Checks())

    def test_second_model_or_new_training_artifacts_fail_closed(self):
        for name in ("expanded-checkpoint.json","fit.json","train-dataset.jsonl"):
            with tempfile.TemporaryDirectory() as folder:
                study,neural=self.model_fixture(Path(folder));atomic(study/name,{})
                with self.subTest(name=name),self.assertRaises(EvidenceError):
                    audit.verify_frozen_models(study,neural,Checks())

    def test_initial_trace_rejects_wrong_column_release_position_and_velocity(self):
        row=dict(id="drop",native_initial_ball_center_m=[.4,.2,.8],release_ball_center_m=[.4,.2,.8])
        arrays=dict(position_m=np.array([[[.4,.2,.8]]]),velocity_m_s=np.zeros((1,1,3)))
        audit.verify_initial_trace(row,arrays,0,Checks())
        arrays["velocity_m_s"][0,0,0]=.01
        with self.assertRaises(EvidenceError):audit.verify_initial_trace(row,arrays,0,Checks())
        arrays["velocity_m_s"]*=0;arrays["position_m"][0,0,0]+=.001
        with self.assertRaises(EvidenceError):audit.verify_initial_trace(row,arrays,0,Checks())

    def test_freshness_extraction_covers_nested_packets_and_training_coordinates(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"history.json"
            atomic(path,dict(rows=[dict(request=dict(bucket_xy_m=[.7,.1]))],
                             future_splits=dict(test=[[.8,.2]])))
            self.assertEqual(audit.history_coordinates(path),{(.7,.1),(.8,.2)})

    def test_preflight_rejects_changed_command_or_shared_model_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);study=root/"study";study.mkdir()
            atomic(study/"contract.json",dict(methods=["current","expanded"]))
            atomic(study/"current-checkpoint.json",dict(model="frozen"))
            atomic(study/"plans.json",dict(choice="frozen"))
            bindings={name:sha(study/name) for name in ("contract.json","current-checkpoint.json","plans.json")}
            atomic(study/"choices.json",dict(bindings=bindings))
            manifest=dict(bindings,**{"choices.json":sha(study/"choices.json")})
            receipt=root/"preflight.json"
            atomic(receipt,dict(version=audit.VERSION,status="passed",stage="preflight",
                contract_sha256=sha(study/"contract.json"),choices_sha256=sha(study/"choices.json"),
                preparation_manifest_sha256=digest(manifest),
                checkpoint_sha256={m:sha(study/"current-checkpoint.json") for m in ("current","expanded")}))
            args=SimpleNamespace(output=study,preflight_output=receipt)
            audit.require_preflight(args)
            atomic(study/"plans.json",dict(choice="changed"))
            with self.assertRaisesRegex(ValueError,"evidence changed"):
                audit.require_preflight(args)


if __name__ == "__main__":unittest.main()
