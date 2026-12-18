import importlib

import numpy as np
import pytest

from pySEQTarget import SEQopts, SEQuential
from pySEQTarget.data import load_data

# the package __init__ rebinds the name "SEQuential" to the class, so import
# the module object explicitly to monkeypatch its module-level _outcome_fit.
seqmod = importlib.import_module("pySEQTarget.SEQuential")


def test_ITT_hazard():
    data = load_data("SEQdata")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="ITT",
        parameters=SEQopts(hazard_estimate=True),
    )
    s.expand()
    s.fit()
    s.hazard()


def test_bootstrap_hazard():
    data = load_data("SEQdata")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="ITT",
        parameters=SEQopts(hazard_estimate=True, bootstrap_nboot=2, seed=42),
    )
    s.expand()
    s.bootstrap()
    s.fit()
    s.hazard()


def test_subgroup_hazard():
    data = load_data("SEQdata")

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="ITT",
        parameters=SEQopts(hazard_estimate=True, subgroup_colname="sex"),
    )
    s.expand()
    s.bootstrap()
    s.fit()
    s.hazard()


def test_hazard_survives_skipped_bootstrap_replicate(monkeypatch):
    # When a bootstrap replicate fails to fit (singular matrix -> LinAlgError),
    # fit() skips it, so outcome_model has fewer entries than _boot_samples.
    # hazard() must still pair each resample with its own model and not crash
    # with an IndexError. Regression for the glum-backend short-course failure.
    data = load_data("SEQdata")

    real_outcome_fit = seqmod._outcome_fit
    fail_on = 2  # _current_boot_idx of the replicate to fail (sample index 1)

    def flaky_outcome_fit(seq_self, *args, **kwargs):
        if getattr(seq_self, "_current_boot_idx", None) == fail_on:
            raise np.linalg.LinAlgError("A singular matrix detected: injected for test")
        return real_outcome_fit(seq_self, *args, **kwargs)

    monkeypatch.setattr(seqmod, "_outcome_fit", flaky_outcome_fit)

    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="ITT",
        parameters=SEQopts(bootstrap_nboot=4, seed=42, hazard_estimate=True),
    )
    s.expand()
    s.bootstrap()
    with pytest.warns(UserWarning):
        s.fit()

    # One replicate skipped: effective nboot drops and the failed sample index
    # (fail_on - 1) is absent from the success map.
    assert s.bootstrap_nboot == 3
    assert len(s.outcome_model) == 4  # main fit + 3 successful replicates
    assert s._boot_sample_idx == [0, 2, 3]

    # Must not raise IndexError and must produce a finite HR with CI.
    s.hazard()
    hr = s.hazard_ratio
    assert hr["Hazard ratio"][0] is not None and np.isfinite(hr["Hazard ratio"][0])
    assert hr["LCI"][0] is not None
    assert hr["UCI"][0] is not None


def _dose_response_model(**opts):
    return SEQuential(
        load_data("SEQdata"),
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="dose-response",
        parameters=SEQopts(weighted=True, weight_preexpansion=True, **opts),
    )


def test_dose_response_hazard_estimate_rejected_at_construction():
    # The counterfactual hazard simulation only sets the baseline treatment,
    # but the dose-response outcome model depends on cumulative dose — both
    # arms would simulate identical outcomes and the HR would silently be ~1.
    with pytest.raises(ValueError, match="dose-response"):
        _dose_response_model(hazard_estimate=True)


def test_dose_response_hazard_call_rejected():
    # hazard() can be called regardless of the hazard_estimate flag, so the
    # method itself must refuse too.
    s = _dose_response_model()
    s.expand()
    s.fit()
    with pytest.raises(NotImplementedError, match="dose-response"):
        s.hazard()


def _compevent_hazard(data, compevent, **opts):
    s = SEQuential(
        data,
        id_col="ID",
        time_col="time",
        eligible_col="eligible",
        treatment_col="tx_init",
        outcome_col="outcome",
        time_varying_cols=["N", "L", "P"],
        fixed_cols=["sex"],
        method="ITT",
        parameters=SEQopts(
            hazard_estimate=True, compevent_colname=compevent, seed=1, **opts
        ),
    )
    s.expand()
    if opts.get("bootstrap_nboot"):
        s.bootstrap()
    s.fit()
    s.hazard()
    return s.hazard_ratio


@pytest.mark.parametrize("weighted", [False, True])
def test_fine_gray_and_cause_specific_match_survival_finegray(weighted):
    # Reference values from R: survival::finegray() then agreg.fit(), and
    # coxph.fit() with the competing event as censoring, on the same data
    from types import SimpleNamespace

    import pandas as pd

    from pySEQTarget.analysis._hazard import _log_hrs

    i = np.arange(60)
    event, tx = i % 3, (i // 2) % 2
    sim = pd.DataFrame(
        {
            "followup": np.where(event == 0, 9, (i * 7 % 10) // (1 + tx)),
            "event": event,
            "tx": tx,
            "w": 0.5 + (i % 5) / 4,
        }
    )
    self = SimpleNamespace(cox_package="lifelines", followup_max=9)
    got = _log_hrs(self, sim, "tx", "w" if weighted else None, compevent=True)
    expected = [0.10872011, 0.28326608] if weighted else [0.10442983, 0.27569018]
    np.testing.assert_allclose(got, expected, atol=1e-6)


def test_competing_event_reports_fine_gray_and_cause_specific():
    hr = _compevent_hazard(load_data("SEQdata_LTFU"), "LTFU", bootstrap_nboot=2)
    assert hr["Model"].to_list() == ["Fine-Gray", "Cause-specific"]
    for col in ("Hazard ratio", "LCI", "UCI"):
        assert hr[col].is_finite().all()
    assert (hr["LCI"] < hr["Hazard ratio"]).all()
    assert (hr["Hazard ratio"] < hr["UCI"]).all()


def test_fine_gray_equals_cause_specific_without_competing_events():
    import polars as pl

    data = load_data("SEQdata").with_columns(pl.lit(0).alias("ce_zero"))
    hr = _compevent_hazard(data, "ce_zero")
    fine_gray, cause_specific = hr["Hazard ratio"].to_list()
    assert abs(fine_gray - cause_specific) < 1e-10


def test_multinomial_competing_event_hazard_ratios():
    hr = _compevent_hazard(
        load_data("SEQdata_LTFU"),
        "LTFU",
        compevent_model="multinomial",
        bootstrap_nboot=2,
    )
    assert hr["Model"].to_list() == ["Fine-Gray", "Cause-specific"]
    for col in ("Hazard ratio", "LCI", "UCI"):
        assert hr[col].is_finite().all()
