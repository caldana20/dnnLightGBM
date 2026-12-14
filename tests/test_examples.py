import csv
from pathlib import Path

import pytest

from dnnlightgbm import RankingData

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.mark.parametrize(
    "dataset, sizes",
    [
        ("bike_sharing", [(486, 11539), (123, 2952), (122, 2888)]),
        ("online_retail", [(173, 10380), (52, 3120), (59, 3540)]),
    ],
)
def test_example_splits(dataset, sizes):
    previous = ""
    schema = None
    for split, (queries, rows) in zip(("train", "valid", "test"), sizes):
        path = EXAMPLES / "datasets" / dataset / f"{split}.csv"
        with path.open() as f:
            days = [row["query_id"] for row in csv.DictReader(f)]
        assert days == sorted(days) and previous < days[0]
        previous = days[-1]
        data = RankingData.from_csv(path)
        assert len(data.group) == queries and len(data.features) == rows
        assert schema is None or data.feature_names == schema
        schema = data.feature_names
        assert not set(schema).intersection(
            ("cnt", "casual", "registered", "score", "label", "label2")
        )
