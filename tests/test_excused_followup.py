import warnings

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pySEQTarget import SEQopts, SEQuential
from pySEQTarget.data import load_data


def _run(method="censoring", survival=True, **opts):
    s = SEQuential(
        load_data("SEQdata").with_columns(pl.lit(1).alias("one")),
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method=method,
        parameters=SEQopts(km_curves=True, seed=1, **opts),
    )
    with warnings.catch_warnings():
        # excused is set to True for the excuse
        warnings.simplefilter("ignore", UserWarning)
        s.expand()
    if survival:
        s.fit()
        s.survival()
    return s


def _censored(DT, arm):
    return DT.filter(pl.col("tx_init_bas") == arm)["switch"].sum()


def test_excused_followup_excuses_switches_from_that_followup_on():
    DT = _run(survival=False, excused_followup=[None, 6]).DT
    treated = DT.filter(pl.col("tx_init_bas") == 1)
    # stopping before follow-up 6 is still censored, from 6 on it is not
    assert treated["switch"].sum() > 0
    assert treated.filter(pl.col("followup") >= 6)["switch"].sum() == 0
    # trials continue after a stop at follow-up 6 or later
    stopped = (pl.col("tx_init") == 0) & (pl.col("followup") >= 6)
    assert treated.filter(stopped).height > 0
    # None leaves the other arm's switches censored as before
    assert _censored(DT, 0) == _censored(_run(survival=False).DT, 0)


def test_excused_followup_zero_matches_an_excuse_column_that_is_always_one():
    opts = dict(weighted=True, weight_preexpansion=False)
    a = _run(excused_followup=[None, 0], **opts)
    b = _run(excused_colnames=[None, "one"], **opts)
    np.testing.assert_allclose(
        a.outcome_model[0]["outcome"].params, b.outcome_model[0]["outcome"].params
    )
    assert_frame_equal(a.km_data, b.km_data)


def test_excused_followup_combines_with_excused_colnames():
    both = _run(
        survival=False,
        excused_colnames=[None, "excusedOne"],
        excused_followup=[None, 6],
    )
    col_only = _run(survival=False, excused_colnames=[None, "excusedOne"])
    fup_only = _run(survival=False, excused_followup=[None, 6])
    assert _censored(both.DT, 1) <= min(
        _censored(col_only.DT, 1), _censored(fup_only.DT, 1)
    )


@pytest.mark.parametrize(
    "opts, expected",
    [
        (dict(), [0.152999, 0.660773, 0.217913, 0.884319]),
        (
            dict(excused_colnames=[None, None]),
            [0.148896, 0.556299, 0.217980, 0.884243],
        ),
        (
            dict(excused_colnames=[None, "excusedOne"]),
            [0.148674, 0.552735, 0.216610, 0.878075],
        ),
    ],
)
def test_excused_followup_matches_seqtarget(opts, expected):
    # SEQTaRget with excused.followup = c(NA, 6) on the same analysis; the
    # weighted ones are post-expansion
    s = _run(
        excused_followup=[None, 6],
        weighted=bool(opts),
        weight_preexpansion=False,
        **opts,
    )
    risk = s.km_data.filter(
        (pl.col("estimate") == "risk") & pl.col("followup").is_in([10, 60])
    ).sort("tx_init", "followup")
    assert risk["pred"].to_list() == pytest.approx(expected, abs=1e-6)


def test_excused_followup_is_validated():
    with pytest.raises(ValueError, match="excused_followup"):
        SEQopts(excused_followup=[None, -1])
    with pytest.raises(ValueError, match="excused_followup"):
        SEQopts(excused_followup=["a", "b"])
    with pytest.raises(ValueError, match="weight_preexpansion=False"):
        _run(survival=False, excused_followup=[None, 6], weighted=True)
    with pytest.raises(ValueError, match="method='censoring'"):
        _run("ITT", survival=False, excused_followup=[None, 6])
    with pytest.raises(ValueError, match="more values than treatment_level"):
        _run(survival=False, excused_followup=[None, 6, 6])
