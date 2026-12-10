#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$TASK_ROOT"
TEST_PYTHON=${SIRCUS_PYTHON:-$TASK_ROOT/sircus/simulation/.venv/bin/python}
command -v "$TEST_PYTHON" >/dev/null || TEST_PYTHON=python3
"$TEST_PYTHON" -m unittest discover -s sircus/physical_trials -p 'test_*.py' -q
"$TEST_PYTHON" -m unittest discover -s sircus/simulation/tests -p 'test_*.py' -q
"$TEST_PYTHON" -m unittest discover -s sircus/isaac/tests -p 'test_*.py' -q
"$TEST_PYTHON" -m unittest discover -s sircus/mjlab/tests -p 'test_*.py' -q
node --test sircus/simulation/tests/test_study_panel.mjs sircus/isaac/tests/test_preview_diagnostic.mjs sircus/isaac/tests/test_plane_panel.mjs sircus/isaac/tests/test_catalogue_panel.mjs sircus/isaac/tests/test_distance_catalogue_panel.mjs sircus/isaac/tests/test_bucket_grid_panel.mjs sircus/isaac/tests/test_parallel_panel.mjs sircus/isaac/tests/test_feasibility_panel.mjs sircus/mjlab/tests/test_interface_ui.mjs sircus/mjlab/tests/test_expanded_ui.mjs sircus/mjlab/tests/test_stable_ui.mjs sircus/mjlab/tests/test_contact_ui.mjs sircus/mjlab/tests/test_corrected_ui.mjs sircus/mjlab/tests/test_window_ui.mjs sircus/mjlab/tests/test_planner_grid_ui.mjs sircus/mjlab/tests/test_benchmark_ui.mjs sircus/mjlab/tests/test_calibrated_benchmark_ui.mjs sircus/mjlab/tests/test_replay650_ui.mjs sircus/mjlab/tests/test_clean650_ui.mjs sircus/mjlab/tests/test_xy650_ui.mjs sircus/mjlab/tests/test_tilt650_ui.mjs sircus/mjlab/tests/test_impact650_ui.mjs sircus/mjlab/tests/test_policy64_ui.mjs sircus/mjlab/tests/test_policy64_diagnosis_ui.mjs sircus/mjlab/tests/test_physics_ensemble_ui.mjs sircus/mjlab/tests/test_ensemble_flight_diagnosis_ui.mjs sircus/mjlab/tests/test_consistent_flight_ui.mjs sircus/mjlab/tests/test_flight_residual_ui.mjs sircus/mjlab/tests/test_gap_flight_ui.mjs sircus/mjlab/tests/test_arm_clearance_ui.mjs sircus/mjlab/tests/test_clearance_diagnosis_ui.mjs sircus/mjlab/tests/test_clearance_horizon_ui.mjs sircus/mjlab/tests/test_table_assisted_scoring_ui.mjs sircus/mjlab/tests/test_coverage_training_ui.mjs sircus/mjlab/tests/test_coverage_recovery_ui.mjs sircus/mjlab/tests/test_recovery_regression_ui.mjs sircus/mjlab/tests/test_regression_drop_gap_ui.mjs sircus/mjlab/tests/test_regression_ik_ui.mjs sircus/mjlab/tests/test_corrected_imitation_ui.mjs sircus/mjlab/tests/test_imitation_regression_ui.mjs sircus/mjlab/tests/test_gripper_yaw_ui.mjs sircus/mjlab/tests/test_yaw_tilt_gap_ui.mjs sircus/mjlab/tests/test_fixed35_imitation_ui.mjs sircus/mjlab/tests/test_fixed35_recovery_ui.mjs
node --test sircus/mjlab/tests/test_interactive_physics_ui.mjs sircus/mjlab/tests/test_fast_planning_ui.mjs sircus/mjlab/tests/test_interactive_fast_ui.mjs sircus/mjlab/tests/test_arm_check_speed_ui.mjs sircus/mjlab/tests/test_direct_path_first_ui.mjs sircus/mjlab/tests/test_stalled_reference_ui.mjs sircus/mjlab/tests/test_hybrid_miss_correction_ui.mjs sircus/mjlab/tests/test_board_pose_recovery_ui.mjs sircus/mjlab/tests/test_board_fallback_ui.mjs sircus/mjlab/tests/test_guarded_board_fallback_ui.mjs sircus/mjlab/tests/test_parallel_board_ui.mjs sircus/mjlab/tests/test_nearby_transfer_ui.mjs sircus/mjlab/tests/test_link_clearance_ui.mjs sircus/mjlab/tests/test_clear_shot_range_ui.mjs
node --test sircus/mjlab/tests/test_approach_comparison_ui.mjs
node --test sircus/mjlab/tests/test_preserved_shot_ui.mjs
node --test sircus/mjlab/tests/test_bucket_approach_ui.mjs
node --test sircus/mjlab/tests/test_expanded_selector_ui.mjs sircus/mjlab/tests/test_expanded_selector_replay_ui.mjs
node --test sircus/mjlab/tests/test_placement_aim_ui.mjs
node --test sircus/mjlab/tests/test_uncertain_flight_ui.mjs
node --test sircus/mjlab/tests/test_revised_rule_ui.mjs
node --test sircus/mjlab/tests/test_revised_interactive_ui.mjs
node --test sircus/mjlab/tests/test_driven_motion_ui.mjs
node --test sircus/mjlab/tests/test_driven_recovery_ui.mjs
node --test sircus/mjlab/tests/test_driven_last_miss_ui.mjs
node --test sircus/mjlab/tests/test_driven_fresh50_ui.mjs
cd sircus/two-arm
for test in check_bucket_physics.py check_physics.py check_bucket_native.py check_training_data.py check_guard.py check_capture_scoring.py check_orientation_height.py check_scene_study.py check_published_study.py; do
 "$TEST_PYTHON" "$test"
done
