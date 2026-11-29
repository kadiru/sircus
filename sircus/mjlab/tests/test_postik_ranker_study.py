"""Paired native routing and reporting never drop unsuccessful target slots."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from sircus.mjlab import postik_ranker_study as study
from sircus.mjlab import postik_ranker_plan as plan
from sircus.mjlab.tests.test_postik_ranker_plan import fixture, Ranker


def experiment(count=50):
    layouts, plans, selections, slots = [], [], [], []
    for i in range(count):
        site=fixture(0 if i==1 else 2, mode="direct_first" if i%2 else "reference")
        # All identifiers and proof references are independent per target.
        import json
        site=json.loads(json.dumps(site).replace("p0",f"site{i}"))
        with patch("sircus.mjlab.postik_ranker_model.feature", return_value=[1.]), \
             patch("sircus.mjlab.postik_ranker_model.predict", side_effect=lambda c,r,p:dict(capture_probability=.9 if r["id"].endswith("c1") else .2)):
            selection=plan.rerank_current(site,{},Ranker(),clock=iter([0.,.2]).__next__)
        layouts.append(site["layout"])
        plans.append(dict(variant="current",site=site))
        selections.append(selection)
        slots.extend(plan.slots_for_selection(site,selection))
    contract=dict(processing_order=[l["id"] for l in layouts], attempts_per_method_per_position=1)
    return contract,layouts,plans,selections,slots


class PostIKStudyTests(unittest.TestCase):
    def test_same_source_namespace_independent_method_drops(self):
        contract,_,_,_,slots=experiment()
        packets=study.native_schedule(contract,slots)
        self.assertEqual(sum(len(p["request_ids"]) for p in packets),98)
        self.assertEqual({p["source_method"] for p in packets},{"current"})
        self.assertEqual({p["method"] for p in packets},{"current","postik"})
        self.assertEqual({p["adapter"] for p in packets},{"reference","direct_first"})
        self.assertTrue(all(len(p["request_ids"])<=32 for p in packets))
        for bad in (slots[:-1],slots+[slots[0]]):
            with self.assertRaises(ValueError):study.native_schedule(contract,bad)
        broken=deepcopy(slots);broken[0]["request"]["method"]="postik"
        with self.assertRaises(ValueError):study.native_schedule(contract,broken)

    def test_shared_time_and_setup_declines_stay_in_denominator(self):
        _,layouts,plans,selections,slots=experiment(3)
        rows=[dict(id=s["id"],adapter_directory="native-current",board_first_score=dict(
            route_success=s["method"]=="postik",invalid_physics=False)) for s in slots if s["request"] is not None]
        result=study.summarize(layouts,slots,rows,plans,selections)
        self.assertEqual(result["methods"]["postik"]["captures"],2)
        self.assertEqual(result["methods"]["postik"]["capture_rate"],2/3)
        self.assertEqual(result["methods"]["postik"]["setup_rejections"],1)
        self.assertEqual(result["methods"]["current"]["flight_misses"],2)
        self.assertEqual(result["methods"]["current"]["mean_request_s"],2.5)
        self.assertAlmostEqual(result["methods"]["postik"]["mean_request_s"],2.7)
        self.assertEqual(result["paired"],dict(both=0,current_only=0,postik_only=2,neither=1))
        with self.assertRaises(ValueError):study.summarize(layouts,slots,rows+rows[:1],plans,selections)
        with self.assertRaises(ValueError):study.summarize(layouts,slots[:-1],rows,plans,selections)
        with self.assertRaises(ValueError):study.summarize(layouts,slots,rows,plans,selections[:-1])


if __name__=="__main__":unittest.main()
