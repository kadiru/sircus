"""Outcome-free additive menus and strict development-position lookup."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sircus.mjlab import driven_seed_plan as plan
from sircus.mjlab.benchmark_verify import digest, sha


def bundle():
    seeds = []
    for i, case in enumerate(('04', '06', '10')):
        request = dict(id='source-'+case, values=[.5, -.2+i*.05, .45, 20.+i, .2],
            bucket_xy_m=[.9+i*.1, .1], board_heading_offset_deg=float(i), board_twist_deg=0.,
            selected_q10=[0.]*6, selected_q14=[float(i)]*6)
        seeds.append(dict(id='driven-confirmed-'+case, case=case,
            **{k: copy.deepcopy(request[k]) for k in ('values', 'bucket_xy_m', 'board_heading_offset_deg', 'board_twist_deg')},
            seed_q10=request['selected_q10'], seed_q14=request['selected_q14'],
            intended_route='direct' if i == 0 else 'table', observed_routes=['table_assisted']*3,
            manifest=dict(request=request)))
    return seeds, dict(version=plan.VERSION, rule=copy.deepcopy(plan.RULE), seeds_sha256=digest(seeds))


class DrivenSeedTests(unittest.TestCase):
    def test_additive_prefix_and_no_solved_fields_for_new_target(self):
        seeds, binding = bundle()
        old = dict(id='old', values=[.4, -.3, .4, 30., .2], board_heading_offset_deg=0., board_twist_deg=0.)
        libraries = plan.configure({'historical': 3}, seeds, binding)
        seen = []
        def original(layout, libs, checkpoint):
            seen.append(copy.deepcopy(libs))
            return [old]
        layout = dict(id='fresh', bucket_xy_m=[1.01, .12], split='test')
        rows = plan.driven_menu(layout, libraries, None, original)
        self.assertEqual(rows[0], old)
        self.assertEqual(seen, [{'historical': 3}])
        self.assertEqual(len(rows), 10)
        self.assertEqual(len({r['id'] for r in rows}), len(rows))
        for row in rows[1:]:
            self.assertEqual(row['bucket_xy_m'], layout['bucket_xy_m'])
            self.assertNotIn('native_prepared', row)
            self.assertNotIn('selected_q14', row)
            self.assertNotIn('prepared_connection_file', row)
        self.assertEqual(rows[1]['training_recipe_id'], 'driven-confirmed-06')
        self.assertEqual([r['transfer_fraction'] for r in rows[1:4]], [0., 1., .5])

    def test_priority_preserves_neural_order_after_three_seeds(self):
        rows = [dict(id='old-a'), dict(id='seed2', driven_priority=2), dict(id='old-b'),
                dict(id='seed0', driven_priority=0), dict(id='seed3', driven_priority=3),
                dict(id='seed1', driven_priority=1)]
        actual = plan.priority_order(None, rows, lambda checkpoint, proposals: list(proposals))
        self.assertEqual([r['id'] for r in actual], ['seed0', 'seed1', 'seed2', 'old-a', 'old-b', 'seed3'])

    def test_lookup_has_no_tolerance_or_new_target_proof_reuse(self):
        seeds, _ = bundle()
        xy = seeds[2]['bucket_xy_m']
        self.assertIs(plan.exact_source(seeds, xy), seeds[2])
        self.assertIsNone(plan.exact_source(seeds, [xy[0]+1e-12, xy[1]]))

    def test_geometry_and_joint_hints_are_bound_to_confirmed_request(self):
        seeds, binding = bundle()
        for field, value in (('seed_q14', [9.]*6), ('values', [0.]*5)):
            changed = copy.deepcopy(seeds)
            changed[0][field] = value
            fresh = dict(binding, seeds_sha256=digest(changed))
            with self.assertRaises(ValueError):
                plan.validate_bundle(changed, fresh)
        with self.assertRaises(ValueError):
            plan.configure({'driven_menu_version': plan.VERSION}, seeds, binding)

    def test_normalize_requires_three_independently_audited_routes(self):
        # Actual saved report schema: audit.route and row.route_class, not an
        # invented nested board_first_score field.
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            seeds, _ = bundle()
            manifest = seeds[0]['manifest']
            entries = [dict(id=f'repeat-{i}', case='04', kind='confirmation', repeat=i,
                            manifest=manifest, source_parent_id='discovery') for i in (1, 2, 3)]
            source = dict(id='discovery', manifest=manifest, request_file='request.json', proof_root='proofs')
            for name, value in (('contract', dict(shots=[source])), ('report', {}), ('audit', {})):
                (directory/(name+'.json')).write_text(json.dumps(value))
            contract = dict(shots=entries, home={}, scene={}, prior=dict(records=[]),
                confirmation_from=dict(directory=str(directory),
                    **{n+'_sha256': sha(directory/(n+'.json')) for n in ('contract', 'report', 'audit')}))
            report = dict(records=[dict(id=s['id'], manifest=manifest,
                audit=dict(capture=True, released=True, invalid_physics=False, route='robot_assisted'),
                row=dict(route_class='robot_assisted')) for s in entries])
            with patch('sircus.mjlab.driven_path_protocol.extract_checked_path', return_value=manifest):
                source = plan._normalize_source(directory, contract, report, '04')
                self.assertEqual(source['observed_routes'], ['robot_assisted']*3)
                self.assertEqual(source['intended_route'], 'direct')
                report['records'][1]['audit']['capture'] = False
                with self.assertRaisesRegex(ValueError, 'audited valid capture'):
                    plan._normalize_source(directory, contract, report, '04')


if __name__ == '__main__':
    unittest.main()
