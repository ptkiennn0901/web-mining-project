"""Raw-corpus asserts: counts, row order, and the vote leak that rules out useful/funny/cool.

    python -m pytest tests/ -q
"""
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from load_data import load_processed                 # noqa: E402

EXPECTED = dict(n_rows=67395, n_fake=8919, n_users=38063, n_products=201,
                hotel=5854, restaurant=61541)


@pytest.fixture(scope="module")
def df():
    return load_processed()


def test_counts(df):
    assert len(df) == EXPECTED["n_rows"]
    assert int(df.label.sum()) == EXPECTED["n_fake"]
    assert df.user_id.nunique() == EXPECTED["n_users"]
    assert df.product_id.nunique() == EXPECTED["n_products"]
    assert df.domain.value_counts().to_dict() == {
        "restaurant": EXPECTED["restaurant"], "hotel": EXPECTED["hotel"]}


def test_row_id_and_dates(df):
    assert df.row_id.tolist() == list(range(len(df)))
    assert df.date.dt.year.between(2004, 2012).all()
    assert df.star.between(1, 5).all()
    assert df.text.notna().all() and (df.text.str.len() > 0).all()


def test_votes_leak_the_label(df):
    """The finding the whole design rests on: no flagged review has a vote."""
    assert df.loc[df.label == 1, ["useful", "funny", "cool"]].to_numpy().sum() == 0
    assert df.loc[df.label == 0].pipe(
        lambda d: (d[["useful", "funny", "cool"]].sum(axis=1) > 0).mean()) > 0.49
