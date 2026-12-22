import re

import numpy as np  # noqa: F401 - formulas are evaluated here, e.g. np.log(x)
import pandas as pd
import polars as pl
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pandas.api.types import is_numeric_dtype

from ..helpers._check_design import _check_design
from ..helpers._fix_categories import _cast_fixed_categories
from ..helpers._spline import _bake_spline_knots
from ..weighting._weight_stats import _weight_bounds
from ._compevent import _event_rows


def _followup_spline_term(df):
    """The followup spline before its knots are baked; centred, so the spline
    is not collinear with the intercept."""
    return f'cr(followup, df={df}, constraints="center")'


def _apply_spline_formula(formula, indicator_squared, spline):
    # Mark interactions first, so dropping the bare followup terms below
    # cannot reach into the spline, which contains "followup" itself
    mark = "_SPLINE_"
    formula = re.sub(r"(\w+)\s*\*\s*followup\b", rf"\1*{mark}", formula)
    formula = re.sub(r"\bfollowup\s*\*\s*(\w+)", rf"{mark}*\1", formula)
    formula = re.sub(rf"\bfollowup{re.escape(indicator_squared)}\b", "", formula)
    formula = re.sub(r"\bfollowup\b", "", formula)

    formula = re.sub(r"\s+", " ", formula)
    formula = re.sub(r"\+\s*\+", "+", formula)
    formula = re.sub(r"^\s*\+\s*|\s*\+\s*$", "", formula).strip()
    formula = formula.replace(mark, spline)

    if formula:
        return f"{formula} + {spline}"
    return spline


def _categorical_tv_columns(self, df_pd):
    """
    Names of the categorical (non-numeric) time-varying covariate columns
    present in ``df_pd``, including their baseline (``indicator_baseline``)
    versions used by the outcome model.
    """
    cols = []
    for col in self.time_varying_cols or []:
        for variant in (col, f"{col}{self.indicator_baseline}"):
            if variant in df_pd.columns and not is_numeric_dtype(df_pd[variant]):
                cols.append(variant)
    return cols


def _cast_categories(self, df_pd):
    if self.treatment_col in df_pd.columns:
        df_pd[self.treatment_col] = df_pd[self.treatment_col].astype("category")
    tx_bas = f"{self.treatment_col}{self.indicator_baseline}"
    if tx_bas in df_pd.columns:
        df_pd[tx_bas] = df_pd[tx_bas].astype("category")

    if self.followup_class and not self.followup_spline:
        df_pd["followup"] = df_pd["followup"].astype("category")
        squared_col = f"followup{self.indicator_squared}"
        if squared_col in df_pd.columns:
            df_pd[squared_col] = df_pd[squared_col].astype("category")

    _cast_fixed_categories(self.fixed_cols, df_pd)

    # Stable factor encoding for categorical time-varying covariates: fix the
    # level set from the full expanded data (captured on the non-bootstrap
    # pass) so a bootstrap resample cannot realise a different set of levels —
    # otherwise a level absent from the resample would be unknown to that fit
    # and crash counterfactual prediction with NaNs.
    tv_cat_cols = _categorical_tv_columns(self, df_pd)
    if getattr(self, "_current_boot_idx", None) is None:
        cats = getattr(self, "_covariate_categories", {})
        for col in tv_cat_cols:
            cats[col] = sorted(df_pd[col].dropna().unique().tolist())
        self._covariate_categories = cats
    cats = getattr(self, "_covariate_categories", {})
    for col in tv_cat_cols:
        if col in cats:
            df_pd[col] = pd.Categorical(df_pd[col], categories=cats[col])

    return df_pd


def _outcome_fit(
    self,
    df: pl.DataFrame,
    outcome: str,
    formula: str,
    weighted: bool = False,
    weight_col: str = "weight",
    start_params=None,
):
    if weighted:
        lower, upper = _weight_bounds(self)
        df = df.with_columns(
            pl.col(weight_col).clip(lower_bound=lower, upper_bound=upper)
        )

    if self.method == "censoring":
        df = df.filter(pl.col("switch") != 1)
    rows = _event_rows(self, outcome, df)
    if rows is not None:
        df = df.filter(pl.Series(rows))

    df_pd = _cast_categories(self, df.to_pandas())

    if self.followup_spline:
        if getattr(self, "_current_boot_idx", None) is None:
            self._followup_spline_knots = _bake_spline_knots(
                _followup_spline_term(self.followup_spline_df), self.DT
            )
        formula = _apply_spline_formula(
            formula, self.indicator_squared, self._followup_spline_knots
        )

    if getattr(self, "_current_boot_idx", None) is None:
        _check_design(formula, df_pd)
    full_formula = f"{outcome} ~ {formula}"
    var_weights = df_pd[weight_col] if weighted else None

    match getattr(self, "glm_package", "statsmodels"):
        case "glum":
            from ..helpers._glum_fit import _fit_glum

            # Per-instance cache of patsy design infos, keyed by formula. The
            # main fit populates it; bootstrap replicates skip the formula
            # parse and reuse the cached column structure. Cleared on the
            # main-fit pass so a second fit() call with a different formula
            # doesn't hit stale entries.
            if getattr(self, "_current_boot_idx", None) is None:
                self._patsy_design_cache = {}
            cache = self.__dict__.setdefault("_patsy_design_cache", {})

            return _fit_glum(
                full_formula,
                df_pd,
                var_weights=var_weights,
                start_params=start_params,
                design_cache=cache,
            )

        case "torch":
            from ..helpers._torch_fit import _fit_torch

            return _fit_torch(
                full_formula,
                df_pd,
                var_weights=var_weights,
                start_params=start_params,
            )
    # default
    glm_kwargs = {
        "formula": full_formula,
        "data": df_pd,
        "family": sm.families.Binomial(),
    }
    if var_weights is not None:
        glm_kwargs["var_weights"] = var_weights

    model = smf.glm(**glm_kwargs)

    # Drop warm-start coefs unless the design matrix columns match exactly
    # by name — bootstrap resamples can shift categorical reference levels or
    # column ordering, in which case the cached coefs are meaningless and
    # IRLS can diverge into NaN/Inf and crash LAPACK.
    if start_params is not None:
        sp_values, sp_names = start_params
        if list(model.exog_names) != list(sp_names):
            start_params = None
        else:
            start_params = sp_values

    try:
        model_fit = model.fit(start_params=start_params)
    except Exception:
        if start_params is not None:
            model_fit = model.fit()
        else:
            raise
    return model_fit
