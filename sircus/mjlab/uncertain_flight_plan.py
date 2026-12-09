"""Opt-in selection of a supported flight over an unsupported incumbent.

The finite-board predictor, contact model, coefficients and native capture
scoring are unchanged. This only changes the choice between two authenticated,
already-checked commands; it neither changes a command nor runs a native drop.
"""
from __future__ import annotations

import copy
import math

from .benchmark_verify import digest
from .board_recontact_plan import (
    BoardRecontactRanker,
    MINIMUM_IMPROVEMENT_M,
    SELECTION_VERSION as PREVIOUS_SELECTION_VERSION,
    VERSION as FORECAST_VERSION,
    description as forecast_description,
    select_predictions as previous_select_predictions,
)
from .postik_ranker_plan import physical_request

VERSION = 'sircus-supported-flight-over-unknown-v1'
# Reuse the existing 5 mm selection margin, not fitted to any capture outcome.
UNKNOWN_BASELINE_MINIMUM_MARGIN_M = MINIMUM_IMPROVEMENT_M


def description():
    return dict(
        version=VERSION,
        previous_selection_version=PREVIOUS_SELECTION_VERSION,
        forecast_version=FORECAST_VERSION,
        forecast=forecast_description(),
        minimum_improvement_m=MINIMUM_IMPROVEMENT_M,
        unknown_baseline_minimum_margin_m=UNKNOWN_BASELINE_MINIMUM_MARGIN_M,
        threshold_source='Existing 5 mm selection margin, reused unchanged; not fitted to outcomes',
        both_supported_policy='Unchanged: challenger positive and more than 5 mm above baseline',
        unknown_baseline_policy='Use supported challenger only when its absolute margin exceeds 5 mm',
        unsupported_challenger_policy='Preserve exact checked baseline',
        prediction_uses_observed_outcomes=False,
        forecast_changed=False,
        native_scoring_changed=False,
        scope='Selection between the same two checked commands; unknown does not mean a failed shot; no new IK or native probes',
    )


def _supported(prediction):
    score = prediction.get('score_m')
    return (prediction.get('supported') is True
            and type(score) in (float, int) and math.isfinite(score))


def select_predictions(baseline, expanded, predictions):
    """Change only the unknown-baseline/positive-supported-challenger branch.

    Delegate proof validation, finite-score sanitation and all other decisions
    to the frozen previous selector. A baseline without a usable forecast has
    no numerical comparison margin; it is not assigned a zero or failure score.
    """
    result = previous_select_predictions(baseline, expanded, predictions)
    a, b = (result['predictions'][name] for name in ('current', 'expanded'))
    baseline_supported, challenger_supported = _supported(a), _supported(b)
    new_branch = not baseline_supported and challenger_supported
    if new_branch and b['score_m'] > UNKNOWN_BASELINE_MINIMUM_MARGIN_M:
        result.update(
            selected='expanded',
            request=copy.deepcopy(expanded),
            reason='supported_challenger_margin_exceeds_threshold_with_unknown_baseline',
            selected_command_sha256=digest(physical_request(expanded)),
        )
    result.update(
        version=VERSION,
        previous_selection_version=PREVIOUS_SELECTION_VERSION,
        forecast_version=FORECAST_VERSION,
        unknown_baseline_minimum_margin_m=UNKNOWN_BASELINE_MINIMUM_MARGIN_M,
        decision_branch='unknown_baseline_supported_challenger' if new_branch else 'unchanged_previous_rule',
        baseline_forecast_supported=baseline_supported,
        challenger_forecast_supported=challenger_supported,
    )
    return result


class UncertainFlightRanker(BoardRecontactRanker):
    """Use the exact inherited predictor with the opt-in selection rule."""

    def select(self, baseline, expanded):
        return select_predictions(baseline, expanded,
            dict(current=self.predict(baseline), expanded=self.predict(expanded)))
