from __future__ import annotations

import numpy as np
from data.physionet2019.records import PatientRecord
from features.stay_level import StayLevelBundle, build_stay_level_features


def build_completion_tree_bundle(
    record: PatientRecord,
    completed_dynamic: np.ndarray,
    *,
    include_counts: bool = True,
    include_rule: bool = True,
) -> StayLevelBundle:
    """Tree-shaped features from completed dynamics; counts use real mask."""
    return build_stay_level_features(
        record,
        include_counts=include_counts,
        include_rule=include_rule,
        include_mask_delta=False,
        include_channel_b=False,
        filled_dynamic=completed_dynamic,
    )
