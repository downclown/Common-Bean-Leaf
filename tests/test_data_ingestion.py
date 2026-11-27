import pandas as pd

from src.components.data_ingestion import DataIngestion


def test_split_is_disjoint_stratified_and_complete(tiny_cfg):
    res = DataIngestion(tiny_cfg).run(force=True)
    df = res.splits
    assert len(df) == 5 * 24
    parts = {s: set(df[df.split == s].filepath) for s in ("train", "val", "test")}
    assert not (parts["train"] & parts["val"])
    assert not (parts["train"] & parts["test"])
    assert not (parts["val"] & parts["test"])
    # every class appears in every split
    for s in parts:
        assert df[df.split == s].label.nunique() == 5
    frac = df.split.value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.03 and abs(frac["test"] - 0.15) < 0.03


def test_split_is_persisted_and_reused(tiny_cfg):
    first = DataIngestion(tiny_cfg).run(force=True).splits
    again = DataIngestion(tiny_cfg).run().splits
    pd.testing.assert_frame_equal(first.sort_values("filepath").reset_index(drop=True),
                                  again.sort_values("filepath").reset_index(drop=True))
