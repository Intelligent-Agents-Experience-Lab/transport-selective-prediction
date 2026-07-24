from __future__ import annotations

import numpy as np
import pandas as pd

from transport_selective.adaptation import _split_target


def test_target_adaptation_split_is_disjoint_exhaustive_and_class_valid() -> None:
    frame = pd.DataFrame(
        {
            "patient_id": [f"p{index:03d}" for index in range(100)],
            "outcome": [0, 1] * 50,
        }
    )

    labelled, evaluation = _split_target(
        frame, fraction=0.20, sampling_seed=112, max_attempts=100
    )

    assert len(labelled) == 20
    assert len(evaluation) == 80
    assert set(labelled).isdisjoint(evaluation)
    assert set(np.concatenate([labelled, evaluation])) == set(range(100))
    assert set(frame.iloc[labelled]["outcome"]) == {0, 1}
    assert set(frame.iloc[evaluation]["outcome"]) == {0, 1}

