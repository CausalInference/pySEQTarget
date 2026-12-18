"""Post-expansion excused weights use P(uncensored) in every arm."""

import polars as pl
import pytest

from pySEQTarget import SEQopts, SEQuential
from pySEQTarget.data import load_data


@pytest.mark.filterwarnings("ignore")
def test_uncensored_rows_get_the_probability_of_staying_uncensored():
    s = SEQuential(
        load_data("SEQdata"),
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="censoring",
        parameters=SEQopts(
            weighted=True,
            weight_preexpansion=False,
            excused=True,
            excused_colnames=["excusedZero", "excusedOne"],
        ),
    )
    s.expand()
    s.fit()
    # Uncensored rows on their baseline arm, which that arm's models predict
    own_col = (
        pl.when(pl.col("tx_init_bas") == 0)
        .then(pl.col("excusedZero"))
        .otherwise(pl.col("excusedOne"))
    )
    rows = s.DT.filter(
        (pl.col("switch") == 0)
        & (pl.col("followup") > 0)
        & (pl.col("tx_init") == pl.col("tx_init_bas"))
        & (own_col == 0)
    )
    medians = rows.group_by("tx_init_bas").agg(
        pl.col("numerator").median(), pl.col("denominator").median()
    )
    # Switching is rare, so P(uncensored) is near 1 in both arms
    assert medians.height == 2
    assert (medians["numerator"] > 0.5).all()
    assert (medians["denominator"] > 0.5).all()


def _excused_run(**opts):
    s = SEQuential(
        load_data("SEQdata"),
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="censoring",
        parameters=SEQopts(
            weighted=True,
            weight_preexpansion=False,
            excused=True,
            km_curves=True,
            **opts,
        ),
    )
    s.expand()
    s.fit()
    return s


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "opts",
    [
        dict(excused_colnames=[None, "excusedOne"]),
        dict(excused_followup=[None, 6]),
    ],
)
def test_an_arm_with_no_excuse_is_still_weighted(opts):
    # Arm 0 has no excuse, so its trials are censored at every switch and
    # need weights
    DT = _excused_run(**opts).DT
    arm0 = DT.filter(
        (pl.col("followup") > 0)
        & pl.col("outcome").is_not_null()
        & (pl.col("tx_init_bas") == 0)
        & (pl.col("tx_init") == 0)
    )
    assert arm0["denominator"].is_not_null().all()
    assert arm0["numerator"].is_not_null().all()
    assert arm0["denominator"].mean() > 0.5
    assert not (arm0["weight"] == 1).all()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "opts, expected",
    [
        (
            dict(excused_colnames=[None, "excusedOne"]),
            [0.156408, 0.725933, 0.212492, 0.871549],
        ),
        (
            dict(excused_colnames=["excusedZero", "excusedOne"]),
            [0.175295, 0.844728, 0.213185, 0.867494],
        ),
    ],
)
def test_post_expansion_excused_risks_match_seqtarget(opts, expected):
    # SEQTaRget with the same excused.cols and post-expansion weights
    s = _excused_run(**opts)
    s.survival()
    risk = s.km_data.filter(
        (pl.col("estimate") == "risk") & pl.col("followup").is_in([10, 60])
    ).sort("tx_init", "followup")
    assert risk["pred"].to_list() == pytest.approx(expected, abs=1e-6)
