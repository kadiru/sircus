"""Independent schedule, accounting and immutable-preflight binding checks."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from sircus.mjlab import board_recontact_audit as audit
from sircus.mjlab import board_recontact_study as study
from sircus.mjlab.benchmark_verify import Checks,EvidenceError,digest,sha
from sircus.mjlab.tests.test_board_recontact_study import experiment,observed


class BoardRecontactAuditTests(unittest.TestCase):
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
        self.assertEqual(result["methods"]["current"]["captures"],23)
        self.assertEqual(result["methods"]["current"]["invalid_physics"],1)
        self.assertEqual(result["methods"]["current"]["releases"],24)

    def test_independent_rule_rejects_unsupported_or_unimproved_replacement(self):
        originals=dict(current={"id":"a"},expanded={"id":"b"})
        selection=dict(predictions=dict(current=dict(score_m=.01,supported=True),expanded=dict(score_m=.014,supported=True)),
            selected="current",request=originals["current"],minimum_improvement_m=.005,improvement_m=.004,baseline_preserved=True)
        audit.verify_selection_rule(selection,originals,Checks())
        selection["selected"]="expanded";selection["request"]=originals["expanded"]
        with self.assertRaises(EvidenceError):audit.verify_selection_rule(selection,originals,Checks())
        selection["predictions"]["expanded"].update(score_m=.03,supported=False)
        selection["improvement_m"]=None
        with self.assertRaises(EvidenceError):audit.verify_selection_rule(selection,originals,Checks())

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
