"""Independent schedule, accounting and immutable-preflight binding checks."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from sircus.mjlab import uncertain_flight_audit as audit
HAVE_TORCH = importlib.util.find_spec("torch") is not None
if HAVE_TORCH:
    from sircus.mjlab import uncertain_flight_study as study
from sircus.mjlab.benchmark_verify import Checks,EvidenceError,digest,sha
from sircus.mjlab.tests.test_uncertain_flight_study import experiment,observed


@unittest.skipUnless(HAVE_TORCH, "Existing native study imports require PyTorch; covered in pinned Ubuntu environment")
class UncertainFlightAuditTests(unittest.TestCase):
    def test_schedule_independently_matches_producer_and_accounts_all_worlds(self):
        _,_,slots=experiment()
        self.assertEqual(audit.expected_schedule({},slots),study.native_schedule({},slots))
        bad=deepcopy(slots);bad[-1]=bad[0]
        with self.assertRaises(ValueError):audit.expected_schedule({},bad)

    def test_independent_accounting_matches_without_dropping_misses(self):
        layouts,_,slots=experiment();rows=observed(slots)
        self.assertEqual(audit.independent_summary(layouts,slots,rows),study.summarize(layouts,slots,rows))
        bad=deepcopy(rows);bad[1]["board_first_score"]["route_success"]=False
        bad[1]["board_first_score"]["invalid_physics"]=True
        result=audit.independent_summary(layouts,slots,bad)
        self.assertEqual(result["methods"]["previous"]["captures"],20)
        self.assertEqual(result["methods"]["previous"]["invalid_physics"],1)
        self.assertEqual(result["methods"]["previous"]["releases"],24)

    def test_independent_rule_covers_unknown_and_supported_truth_table(self):
        from sircus.mjlab.uncertain_flight_plan import select_predictions
        _,selections,_=experiment();originals=selections[0]["originals"]
        for current,expanded,expected in (
                (dict(score_m=-.1,supported=False),dict(score_m=.006,supported=True),"expanded"),
                (dict(score_m=None,supported=False),dict(score_m=.005,supported=True),"current"),
                (dict(score_m=.1,supported=False),dict(score_m=.2,supported=False),"current"),
                (dict(score_m=.010,supported=True),dict(score_m=.014,supported=True),"current"),
                (dict(score_m=.010,supported=True),dict(score_m=.020,supported=True),"expanded")):
            selection=select_predictions(originals["current"],originals["expanded"],dict(current=current,expanded=expanded))
            self.assertEqual(selection["selected"],expected)
            audit.verify_selection_rule(selection,originals,Checks())
            bad=deepcopy(selection);bad["selected"]="current" if expected=="expanded" else "expanded";bad["request"]=originals[bad["selected"]]
            with self.assertRaises(EvidenceError):audit.verify_selection_rule(bad,originals,Checks())
            if not current["supported"]:
                bad=deepcopy(selection);bad["improvement_m"]=.1
                with self.assertRaises(EvidenceError):audit.verify_selection_rule(bad,originals,Checks())

    def test_nested_fallback_is_copied_and_missing_dependency_fails_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/"source";copy=root/"copy"
            source.mkdir();copy.mkdir()
            def save(name,value):
                p=source/"native-current"/name;p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(json.dumps(value));return sha(p)
            deep=save("resolutions/deep.json",{"checked":True})
            fallback=save("resolutions/fallback.json",{"nested_proof":{"file":"resolutions/deep.json","sha256":deep}})
            context=save("direct-contexts/context.json",{"checked":True})
            connection=save("direct-connections/connection.json",{
                "resolution_file":"direct-contexts/context.json","resolution_sha256":context,
                "fallback_resolution":{"file":"resolutions/fallback.json","sha256":fallback}})
            manifest={p.relative_to(source).as_posix():sha(p) for p in source.rglob("*.json")}
            (source/"evidence-manifest.json").write_text(json.dumps(manifest))
            selections=[dict(originals=dict(current=dict(context_resolution_file="direct-contexts/context.json",
                context_resolution_sha256=context,prepared_connection_file="direct-connections/connection.json",
                prepared_connection_sha256=connection)))]
            closure=study.source_proof_closure(source,selections)
            self.assertEqual(closure,manifest)
            self.assertEqual(len(closure),4)
            for name in closure:
                dst=copy/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((source/name).read_bytes())
            self.assertEqual(audit.verify_proof_closure(source,copy,selections,Checks()),closure)
            (copy/"native-current/resolutions/deep.json").unlink()
            with self.assertRaisesRegex(EvidenceError,"Copied nested proof exists before native execution"):
                audit.verify_proof_closure(source,copy,selections,Checks())
            (copy/"native-current/resolutions/deep.json").write_text('{"changed":true}')
            with self.assertRaisesRegex(EvidenceError,"Copied nested proof bytes"):
                audit.verify_proof_closure(source,copy,selections,Checks())
            (source/"native-current/resolutions/deep.json").write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,"Unbound or changed transitive proof dependency"):
                study.source_proof_closure(source,selections)

    def test_preflight_detects_changed_selection_and_inside_study_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/"study";out.mkdir()
            for name in ("contract.json","selection.json"):(out/name).write_text("{}")
            bindings={name:sha(out/name) for name in ("contract.json","selection.json")}
            (out/"choices.json").write_text(json.dumps(dict(bindings=bindings,slots=[])))
            receipt=dict(version=audit.VERSION,stage="preflight",status="passed",frozen_before_test=True,checks_count=1,
                contract_sha256=sha(out/"contract.json"),selection_sha256=sha(out/"selection.json"),choices_sha256=sha(out/"choices.json"),
                preparation_manifest_sha256=digest(dict(bindings,**{"choices.json":sha(out/"choices.json")})))
            p=root/"preflight.json";p.write_text(json.dumps(receipt));a=SimpleNamespace(output=out,preflight_output=p)
            self.assertEqual(audit.require_preflight(a),receipt)
            (out/"selection.json").write_text('{"changed":true}')
            with self.assertRaises(ValueError):audit.require_preflight(a)
            a.preflight_output=out/"receipt.json";a.preflight_output.write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):audit.require_preflight(a)


if __name__=="__main__":unittest.main()
