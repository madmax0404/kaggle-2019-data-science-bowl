from __future__ import annotations

import pandas as pd

from dsbowl.data import RawData
from dsbowl.features import FeatureBuilder


def make_raw() -> RawData:
    common_cols = {
        "event_id": ["0", "1", "2", "3"],
        "game_session": ["train_game", "train_game", "train_assess", "train_assess"],
        "installation_id": ["0001"] * 4,
        "timestamp": pd.to_datetime(
            [
                "2019-01-01T00:00:01Z",
                "2019-01-01T00:05:01Z",
                "2019-01-02T00:00:01Z",
                "2019-01-02T00:03:01Z",
            ]
        ),
        "event_data": [
            "{}",
            "{}",
            '{"correct": true}',
            '{"correct": false}',
        ],
        "event_count": [1, 1, 1, 1],
        "event_code": [2000, 2000, 4100, 4100],
        "game_time": [10, 20, 30, 60],
        "title": [
            "Sandcastle Builder (Activity)",
            "Sandcastle Builder (Activity)",
            "Mushroom Sorter (Assessment)",
            "Mushroom Sorter (Assessment)",
        ],
        "type": ["Game", "Game", "Assessment", "Assessment"],
        "world": ["MAGMAPEAK"] * 4,
    }
    train = pd.DataFrame(common_cols)
    test = train.iloc[0:0].copy()
    train_labels = pd.DataFrame(
        {
            "game_session": ["train_assess"],
            "installation_id": ["0001"],
            "accuracy_group": [2],
        }
    )
    specs = pd.DataFrame({"dummy": []})
    sample_submission = pd.DataFrame({
        "installation_id": ["0001"],
        "accuracy_group": [0],
    })

    return RawData(
        train=train,
        test=test,
        train_labels=train_labels,
        specs=specs,
        sample_submission=sample_submission,
    )


def test_feature_builder_creates_assessment_rows():
    raw = make_raw()
    builder = FeatureBuilder(top_event_codes=5, top_titles=3).fit(raw)
    X, y = builder.build_training_set(raw)

    assert not X.empty
    assert len(X) == len(y) == 1
    row = X.iloc[0].to_dict()

    assert row["assessment_attempts"] == 2.0
    assert row["assessment_correct"] == 1.0
    assert row["history_assessments"] == 0.0
    assert int(y.iloc[0]) == 2
