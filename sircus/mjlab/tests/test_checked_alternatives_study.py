"""Saved-pool diagnosis preserves commands and separates choice from coverage."""
from copy import deepcopy
import json
import unittest

from sircus.mjlab import checked_alternatives_study as study
from sircus.mjlab.benchmark_verify import digest
from sircus.mjlab.postik_ranker_plan import checked_candidates, physical_request
from sircus.mjlab.tests.test_postik_ranker_plan import fixture


def experiment(counts=(1, 7, 12, 3, 9, 7)):
    layouts, pools = [], {}
    for i, count in enumerate(counts):
        site = fixture(count, mode="direct_first" if i % 2 else "reference")
        site = json.loads(json.dumps(site).replace("p0", f"site{i}"))
        layouts.append(site["layout"])
        pool = checked_candidates(site)
        pools[site["layout"]["id"]] = dict(
            source_plan_sha256=digest(site), candidates=pool,
            historical_choices={m: digest(physical_request(pool[0])) for m in ("current", "postik")})
    return layouts, pools, study.slots_for_pools(layouts, pools)


def observed(slots, successes=(), invalid=()):
    successes, invalid = set(successes), set(invalid)
    return [dict(id=s["id"], board_first_score=dict(
        route_success=(s["context_id"], s["candidate_index"], s["repeat_index"]) in successes,
        invalid_physics=(s["context_id"], s["candidate_index"], s["repeat_index"]) in invalid)) for s in slots]


class CheckedAlternativesStudyTests(unittest.TestCase):
    def test_derives_exact_six_misses_without_changing_historical_layout(self):
        layouts, _, _ = experiment()
        original = deepcopy(layouts)
        report = dict(comparison=dict(positions=[dict(id=l["id"], captures=dict(current=False, postik=False)) for l in layouts]
            + [dict(id="success", captures=dict(current=True, postik=False))]))
        selected = study.failed_layouts(report, layouts + [dict(id="success", bucket_xy_m=[1., 1.])])
        self.assertEqual(selected, original)
        selected[0]["bucket_xy_m"][0] = -999
        self.assertEqual(layouts, original)
        report["comparison"]["positions"][0]["captures"]["current"] = True
        with self.assertRaises(ValueError): study.failed_layouts(report, layouts)

    def test_all_39_commands_get_three_independent_ids_and_exact_physics(self):
        layouts, pools, slots = experiment()
        before = deepcopy(pools)
        self.assertEqual(len(slots), 117)
        self.assertEqual(len({s["id"] for s in slots}), 117)
        for slot in slots:
            source = pools[slot["context_id"]]["candidates"][slot["candidate_index"]]
            self.assertEqual(physical_request(slot["request"]), physical_request(source))
            self.assertEqual(slot["candidate_id"], source["id"])
            self.assertEqual(slot["source_method"], "current")
        slots[0]["request"]["selected_q10"][0] += 1
        self.assertEqual(pools, before)

    def test_native_batches_route_original_proofs_and_bound_each_packet(self):
        _, _, slots = experiment()
        schedule = study.native_schedule({}, slots)
        self.assertEqual({p["adapter"] for p in schedule}, {"reference", "direct_first"})
        self.assertEqual({p["source_method"] for p in schedule}, {"current"})
        self.assertTrue(all(len(p["request_ids"]) <= 32 for p in schedule))
        flattened = [identity for p in schedule for identity in p["request_ids"]]
        self.assertEqual(len(flattened), 117)
        self.assertEqual(set(flattened), {s["id"] for s in slots})
        planned = study.planned_requests({}, slots)["checked"]
        self.assertEqual([r["id"] for r in planned], flattened)
        by_id = {s["id"]: s for s in slots}
        for packet in schedule:
            prefix = "direct-contexts/" if packet["adapter"] == "direct_first" else "resolutions/"
            self.assertTrue(all(by_id[i]["request"]["context_resolution_file"].startswith(prefix) for i in packet["request_ids"]))

    def test_mislabeled_and_duplicate_slots_cannot_reach_native_schedule(self):
        _, _, slots = experiment((2,))
        with self.assertRaises(ValueError): study.native_schedule({}, slots + [slots[0]])
        for key, value in (("source_method", "other"), ("method", "postik")):
            bad = deepcopy(slots); bad[0][key] = value
            with self.assertRaises(ValueError): study.native_schedule({}, bad)
        bad = deepcopy(slots); bad[0]["request"]["id"] = "other"
        with self.assertRaises(ValueError): study.native_schedule({}, bad)
        bad = deepcopy(slots); bad[0]["request"]["context_resolution_file"] = "../unsafe.json"
        with self.assertRaises(ValueError): study.native_schedule({}, bad)

    def test_uncaptured_complete_pool_indicates_new_configurations_not_impossibility(self):
        layouts, pools, slots = experiment()
        result = study.summarize(layouts, pools, slots, observed(slots))
        self.assertEqual(result["totals"], dict(positions=6, candidates=39, releases=117, captures=0,
            capturing_settings=0, confirmed_settings=0, invalid_physics=0,
            positions_with_capture=0, positions_with_confirmed_capture=0))
        self.assertEqual({r["diagnosis"] for r in result["positions"]}, {"new_configurations_needed"})
        self.assertEqual(result["positions"][0]["candidate_count"], 1)

    def test_overlooked_alternative_and_changed_parent_repeats_are_distinct(self):
        layouts, pools, slots = experiment((2, 2, 2))
        success = [("site0", 1, r) for r in range(3)] + [("site1", 0, 0), ("site2", 1, 0)]
        rows = observed(slots, success)
        # Control observations cannot count as a recovered target or setting.
        rows += [dict(id="controls_pre-positive", board_first_score=dict(route_success=True, invalid_physics=False))]
        result = study.summarize(layouts, pools, slots, rows)
        self.assertEqual([r["diagnosis"] for r in result["positions"]],
                         ["selection_opportunity", "repeatability_issue", "selection_opportunity"])
        self.assertEqual([r["confirmed_settings"] for r in result["positions"]], [1, 0, 0])
        self.assertEqual(result["totals"]["captures"], 5)
        self.assertEqual(result["totals"]["positions_with_confirmed_capture"], 1)
        self.assertEqual(result["positions"][0]["candidates"][1]["selected_by"], [])
        self.assertEqual(result["positions"][1]["candidates"][0]["selected_by"], ["current", "postik"])

    def test_invalid_results_are_counted_separately_from_captures(self):
        layouts, pools, slots = experiment((2,))
        rows = observed(slots, [("site0", 1, 0)], [("site0", 1, 1)])
        result = study.summarize(layouts, pools, slots, rows)
        self.assertEqual(result["totals"]["captures"], 1)
        self.assertEqual(result["totals"]["invalid_physics"], 1)
        self.assertEqual(result["totals"]["confirmed_settings"], 0)
        self.assertEqual(result["totals"]["releases"], 6)

    def test_summary_requires_complete_unique_repeats(self):
        layouts, pools, slots = experiment((2,))
        rows = observed(slots)
        with self.assertRaises(ValueError): study.summarize(layouts, pools, slots, rows + rows[:1])
        with self.assertRaises(ValueError): study.summarize(layouts, pools, slots[:-1], rows)
        bad = deepcopy(slots); bad[-1]["repeat_index"] = 0
        with self.assertRaises(ValueError): study.summarize(layouts, pools, bad, rows)
        with self.assertRaises(KeyError): study.summarize(layouts, pools, slots, rows[:-1])


if __name__ == "__main__": unittest.main()
