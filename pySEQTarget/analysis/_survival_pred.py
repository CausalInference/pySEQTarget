import numpy as np
import polars as pl
from patsy import PatsyError, dmatrix

from ..expansion._selection import _selection_weight
from ..helpers._bootstrap import _rescale_boot
from ..helpers._fix_categories import (_fix_categories_for_predict,
                                       _model_design_info)
from ..helpers._predict_model import _safe_predict
from ._outcome_fit import _cast_categories
from ._subgroup_fit import _warn_missing_subgroup


def _store_boot_risks(obj, treatment_val, TxDT, boot_cols, is_survival=False):
    """Store per-bootstrap mean risks per followup for paired RD/RR CI computation."""
    if not boot_cols:
        return
    df = TxDT.select(["followup"] + boot_cols)
    if is_survival:
        df = df.with_columns([(1 - pl.col(c)).alias(c) for c in boot_cols])
    obj._boot_risks[treatment_val] = (
        df.unpivot(
            index="followup",
            on=boot_cols,
            variable_name="_col",
            value_name="risk",
        )
        .with_columns(
            pl.col("_col").str.extract(r"(\d+)$").cast(pl.Int32).alias("boot_idx")
        )
        .drop("_col")
    )


def _build_design_matrix(design_info, data):
    """
    Build a design matrix from a cached design_info, applying the same
    category-alignment fallback that _safe_predict uses on mismatch.
    """
    try:
        return np.asarray(dmatrix(design_info, data))
    except PatsyError as e:
        if "mismatching levels" not in str(e):
            raise

        # Reuse the existing fix by wrapping design_info in a stub object
        class _Stub:
            class model:
                class data:
                    pass

        stub = _Stub()
        stub.model.data.design_info = design_info
        fixed = _fix_categories_for_predict(stub, data.copy())
        return np.asarray(dmatrix(design_info, fixed))


def _same_state(a, b):
    """Deep equality of memorised transform state (dicts, arrays, objects)."""
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_same_state(a[k], b[k]) for k in a)
        )
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and np.array_equal(a, b)
    if hasattr(a, "__dict__"):
        return type(a) is type(b) and _same_state(vars(a), vars(b))
    return a == b


def _transform_state(design_info):
    """What stateful transforms such as center() or cr() memorised at fit."""
    return {
        f.name(): fi.state.get("transforms", {})
        for f, fi in design_info.factor_infos.items()
        if isinstance(fi.state, dict)
    }


def _cached_predict(model, X_cached, ref_dinfo, data):
    """
    Predict using a pre-built design matrix when the model's design matches the
    reference — same columns and same memorised transform state — falling back
    to patsy via _safe_predict otherwise (e.g. a resample that dropped a level).
    """
    dinfo = _model_design_info(model)
    if list(dinfo.column_names) == list(ref_dinfo.column_names) and _same_state(
        _transform_state(dinfo), _transform_state(ref_dinfo)
    ):
        probs = np.asarray(model.predict(X_cached, transform=False))
        if not np.any(np.isnan(probs)):
            return np.clip(probs, 0, 1)
    return _safe_predict(model, data)


def _get_outcome_predictions(self, TxDT, val=None):
    data = _cast_categories(self, TxDT.to_pandas())
    predictions = {"outcome": []}
    if self.compevent_colname is not None:
        predictions["compevent"] = []

    # Pre-build the design matrix once using the main fit's design_info.
    # Each bootstrap model that shares the same column structure can then
    # reuse it, skipping patsy entirely on the predict path.
    main = self.outcome_model[0]
    main_dict = main[val] if val is not None else main
    main_outcome = self._offloader.load_model(main_dict["outcome"])
    outcome_dinfo = _model_design_info(main_outcome)
    X_outcome = _build_design_matrix(outcome_dinfo, data)

    X_compevent = compevent_dinfo = None
    if self.compevent_colname is not None:
        main_compevent = self._offloader.load_model(main_dict["compevent"])
        compevent_dinfo = _model_design_info(main_compevent)
        X_compevent = _build_design_matrix(compevent_dinfo, data)

    for boot_model in self.outcome_model:
        if val is not None and val not in boot_model:
            continue
        model_dict = boot_model[val] if val is not None else boot_model
        outcome_model = self._offloader.load_model(model_dict["outcome"])
        predictions["outcome"].append(
            _cached_predict(outcome_model, X_outcome, outcome_dinfo, data)
        )

        if self.compevent_colname is not None:
            compevent_model = self._offloader.load_model(model_dict["compevent"])
            predictions["compevent"].append(
                _cached_predict(compevent_model, X_compevent, compevent_dinfo, data)
            )

    return predictions


def _pred_risk(self):
    has_subgroups = self.subgroup_colname is not None and bool(self.outcome_model)

    self._boot_risks = {}

    if not has_subgroups:
        return _calculate_risk(self, self.DT, val=None)

    all_risks = []
    original_DT = self.DT

    for val in self._unique_subgroups:
        _warn_missing_subgroup(self, val)
        subgroup_DT = original_DT.filter(pl.col(self.subgroup_colname) == val)
        risk = _calculate_risk(self, subgroup_DT, val)
        all_risks.append(risk)

    self.DT = original_DT
    return pl.concat(all_risks)


def _calculate_risk(self, data, val=None):
    a = 1 - self.bootstrap_CI
    lci = a / 2
    uci = 1 - lci

    # Predict the hazard on the full followup grid starting at 0 — the first
    # interval of every trial, where an event can already occur. Curve labels
    # are shifted +1 after the cumulative product (below) so that followup=k
    # means "survival/risk after k elapsed intervals", giving rows
    # 0..followup_max+1. This matches SEQTaRget (R); starting the grid at 1
    # silently dropped the first interval's hazard and ended one step short.
    followup_range = list(range(0, self.followup_max + 1))

    SDT = (
        data.with_columns([pl.struct([self.id_col, "trial"]).alias("TID")])
        .group_by("TID")
        .first()
        .drop(["followup", f"followup{self.indicator_squared}"])
        .with_columns([pl.lit(followup_range).alias("followup")])
        .explode("followup", empty_as_null=True)
        .with_columns(
            [(pl.col("followup") ** 2).alias(f"followup{self.indicator_squared}")]
        )
    ).sort([self.id_col, "trial", "followup"])

    # Standardize over the ID-trials before selection_random: weight the kept
    # ID-trials by the inverse of their selection probability, taken from the
    # observed baseline treatment before it is set to each arm below
    sel_w = _selection_weight(self)
    if sel_w is not None:
        SDT = SDT.with_columns(sel_w.alias("_sel_w"))

        def _mean(col):
            return (pl.col(col) * pl.col("_sel_w")).sum() / pl.col("_sel_w").sum()

    else:

        def _mean(col):
            return pl.col(col).mean()

    def _boot_summary(frame, cols, main, name):
        # Rescale to the full sample size (m-out-of-n bootstrap) for the SE and
        # percentile CI of each curve. _store_boot_risks() takes the draws
        # before this: _risk_estimates() rescales the RD and log RR itself.
        return (
            frame.select(["followup", main] + cols)
            .unpivot(
                index=["followup", main],
                on=cols,
                variable_name="bootID",
                value_name=name,
            )
            .with_columns(
                _rescale_boot(pl.col(name), pl.col(main), self.bootstrap_sample).alias(
                    name
                )
            )
            .drop(main)
            .group_by("followup")
        )

    risks = []
    for treatment_val in self.treatment_level:
        TxDT = SDT.with_columns(
            [
                pl.lit(treatment_val).alias(
                    f"{self.treatment_col}{self.indicator_baseline}"
                )
            ]
        )

        if self.method == "dose-response":
            if treatment_val == self.treatment_level[0]:
                TxDT = TxDT.with_columns(
                    [pl.lit(0.0).alias("dose"), pl.lit(0.0).alias("dose_sq")]
                )
            else:
                TxDT = TxDT.with_columns(
                    [
                        pl.col("followup").alias("dose"),
                        pl.col(f"followup{self.indicator_squared}").alias("dose_sq"),
                    ]
                )

        preds = _get_outcome_predictions(self, TxDT, val=val)

        # Drop original data columns — only followup and TID needed from here
        TxDT = TxDT.select(
            ["followup", "TID"] + (["_sel_w"] if sel_w is not None else [])
        )

        pred_series = [pl.Series("pred_outcome", preds["outcome"][0])]

        if self.bootstrap_nboot > 0:
            for boot_idx, pred in enumerate(preds["outcome"][1:], start=1):
                pred_series.append(pl.Series(f"pred_outcome_{boot_idx}", pred))

        if self.compevent_colname is not None:
            pred_series.append(pl.Series("pred_ce", preds["compevent"][0]))
            if self.bootstrap_nboot > 0:
                for boot_idx, pred in enumerate(preds["compevent"][1:], start=1):
                    pred_series.append(pl.Series(f"pred_ce_{boot_idx}", pred))

        outcome_names = [s.name for s in pred_series if "outcome" in s.name]
        ce_names = [s.name for s in pred_series if "ce" in s.name]

        TxDT = TxDT.with_columns(pred_series)

        if self.compevent_colname is not None:
            for out_col, ce_col in zip(outcome_names, ce_names):
                surv_col = out_col.replace("pred_outcome", "surv")
                cce_col = out_col.replace("pred_outcome", "cce")
                inc_col = out_col.replace("pred_outcome", "inc")

                # An outcome in interval k needs the trial free of both events
                # through interval k - 1, so the event-free survival is lagged
                TxDT = TxDT.with_columns(
                    [
                        (1 - pl.col(out_col)).cum_prod().over("TID").alias(surv_col),
                        ((1 - pl.col(out_col)) * (1 - pl.col(ce_col)))
                        .cum_prod()
                        .shift(1, fill_value=1.0)
                        .over("TID")
                        .alias(cce_col),
                    ]
                ).with_columns(
                    [
                        (pl.col(out_col) * (1 - pl.col(ce_col)) * pl.col(cce_col))
                        .cum_sum()
                        .over("TID")
                        .alias(inc_col)
                    ]
                )

            surv_names = [n.replace("pred_outcome", "surv") for n in outcome_names]
            inc_names = [n.replace("pred_outcome", "inc") for n in outcome_names]
            TxDT = (
                TxDT.group_by("followup")
                .agg([_mean(col).alias(col) for col in surv_names + inc_names])
                .sort("followup")
                .with_columns(pl.col("followup") + 1)
            )
            main_col = "surv"
            boot_cols = [col for col in surv_names if col != "surv"]
            if val is None:
                _store_boot_risks(
                    self, treatment_val, TxDT, boot_cols, is_survival=True
                )
        else:
            TxDT = (
                TxDT.with_columns(
                    [
                        (1 - pl.col(col)).cum_prod().over("TID").alias(col)
                        for col in outcome_names
                    ]
                )
                .group_by("followup")
                .agg([_mean(col).alias(col) for col in outcome_names])
                .sort("followup")
                .with_columns([(1 - pl.col(col)).alias(col) for col in outcome_names])
                .with_columns(pl.col("followup") + 1)
            )
            main_col = "pred_outcome"
            boot_cols = [col for col in outcome_names if col != "pred_outcome"]
            if val is None:
                _store_boot_risks(self, treatment_val, TxDT, boot_cols)

        if boot_cols:
            risk = (
                _boot_summary(TxDT, boot_cols, main_col, "risk")
                .agg(
                    [
                        pl.col("risk").std().cast(pl.Float64).alias("SE"),
                        pl.col("risk").quantile(lci).cast(pl.Float64).alias("LCI"),
                        pl.col("risk").quantile(uci).cast(pl.Float64).alias("UCI"),
                    ]
                )
                .join(TxDT.select(["followup", main_col]), on="followup")
            )

            if self.bootstrap_CI_method == "se":
                from scipy.stats import norm

                z = norm.ppf(1 - a / 2)
                risk = risk.with_columns(
                    [
                        (pl.col(main_col) - z * pl.col("SE")).alias("LCI"),
                        (pl.col(main_col) + z * pl.col("SE")).alias("UCI"),
                    ]
                )

            fup0_val = 1.0 if self.compevent_colname else 0.0

            if self.compevent_colname is not None:
                inc_boot_cols = [col for col in inc_names if col != "inc"]
                if inc_boot_cols:
                    inc_risk = (
                        _boot_summary(TxDT, inc_boot_cols, "inc", "inc_val")
                        .agg(
                            [
                                pl.col("inc_val")
                                .std()
                                .cast(pl.Float64)
                                .alias("inc_SE"),
                                pl.col("inc_val")
                                .quantile(lci)
                                .cast(pl.Float64)
                                .alias("inc_LCI"),
                                pl.col("inc_val")
                                .quantile(uci)
                                .cast(pl.Float64)
                                .alias("inc_UCI"),
                            ]
                        )
                        .join(TxDT.select(["followup", "inc"]), on="followup")
                    )
                    if self.bootstrap_CI_method == "se":
                        inc_risk = inc_risk.with_columns(
                            [
                                (pl.col("inc") - z * pl.col("inc_SE")).alias("inc_LCI"),
                                (pl.col("inc") + z * pl.col("inc_SE")).alias("inc_UCI"),
                            ]
                        )
                    risk = risk.join(inc_risk, on="followup")
                    final_cols = [
                        "followup",
                        main_col,
                        "SE",
                        "LCI",
                        "UCI",
                        "inc",
                        "inc_SE",
                        "inc_LCI",
                        "inc_UCI",
                    ]
                    risk = risk.select(final_cols).with_columns(
                        pl.lit(treatment_val).alias(self.treatment_col)
                    )

                    fup0 = pl.DataFrame(
                        {
                            "followup": [0],
                            main_col: [fup0_val],
                            "SE": [0.0],
                            "LCI": [fup0_val],
                            "UCI": [fup0_val],
                            "inc": [0.0],
                            "inc_SE": [0.0],
                            "inc_LCI": [0.0],
                            "inc_UCI": [0.0],
                            self.treatment_col: [treatment_val],
                        }
                    ).with_columns(
                        [
                            pl.col("followup").cast(pl.Int64),
                            pl.col(self.treatment_col).cast(pl.Int32),
                        ]
                    )
                else:
                    risk = risk.select(
                        ["followup", main_col, "SE", "LCI", "UCI"]
                    ).with_columns(pl.lit(treatment_val).alias(self.treatment_col))
                    fup0 = pl.DataFrame(
                        {
                            "followup": [0],
                            main_col: [fup0_val],
                            "SE": [0.0],
                            "LCI": [fup0_val],
                            "UCI": [fup0_val],
                            self.treatment_col: [treatment_val],
                        }
                    ).with_columns(
                        [
                            pl.col("followup").cast(pl.Int64),
                            pl.col(self.treatment_col).cast(pl.Int32),
                        ]
                    )
            else:
                risk = risk.select(
                    ["followup", main_col, "SE", "LCI", "UCI"]
                ).with_columns(pl.lit(treatment_val).alias(self.treatment_col))
                fup0 = pl.DataFrame(
                    {
                        "followup": [0],
                        main_col: [fup0_val],
                        "SE": [0.0],
                        "LCI": [fup0_val],
                        "UCI": [fup0_val],
                        self.treatment_col: [treatment_val],
                    }
                ).with_columns(
                    [
                        pl.col("followup").cast(pl.Int64),
                        pl.col(self.treatment_col).cast(pl.Int32),
                    ]
                )
        else:
            fup0_val = 1.0 if self.compevent_colname else 0.0
            risk = TxDT.select(["followup", main_col]).with_columns(
                pl.lit(treatment_val).alias(self.treatment_col)
            )
            fup0 = pl.DataFrame(
                {
                    "followup": [0],
                    main_col: [fup0_val],
                    self.treatment_col: [treatment_val],
                }
            ).with_columns(
                [
                    pl.col("followup").cast(pl.Int64),
                    pl.col(self.treatment_col).cast(pl.Int32),
                ]
            )

            if self.compevent_colname is not None:
                risk = risk.join(TxDT.select(["followup", "inc"]), on="followup")
                fup0 = fup0.with_columns([pl.lit(0.0).alias("inc")])

        risks.append(pl.concat([fup0, risk]))
    out = pl.concat(risks)

    if self.compevent_colname is not None:
        has_ci = "SE" in out.columns

        surv_cols = ["followup", self.treatment_col, "surv"]
        if has_ci:
            surv_cols.extend(["SE", "LCI", "UCI"])
        surv_out = (
            out.select(surv_cols)
            .rename({"surv": "pred"})
            .with_columns(pl.lit("survival").alias("estimate"))
        )

        risk_cols = ["followup", self.treatment_col, (1 - pl.col("surv")).alias("pred")]
        if has_ci:
            risk_cols.extend(
                [
                    pl.col("SE"),
                    (1 - pl.col("UCI")).alias("LCI"),
                    (1 - pl.col("LCI")).alias("UCI"),
                ]
            )
        risk_out = out.select(risk_cols).with_columns(pl.lit("risk").alias("estimate"))

        inc_cols = ["followup", self.treatment_col, pl.col("inc").alias("pred")]
        if has_ci:
            inc_cols.extend(
                [
                    pl.col("inc_SE").alias("SE"),
                    pl.col("inc_LCI").alias("LCI"),
                    pl.col("inc_UCI").alias("UCI"),
                ]
            )
        inc_out = out.select(inc_cols).with_columns(
            pl.lit("incidence").alias("estimate")
        )

        out = pl.concat([surv_out, risk_out, inc_out])
    else:
        out = out.rename({"pred_outcome": "pred"}).with_columns(
            pl.lit("risk").alias("estimate")
        )

    if val is not None:
        out = out.with_columns(pl.lit(val).alias(self.subgroup_colname))

    return out


def _calculate_survival(self, risk_data):
    if (risk_data["estimate"] == "survival").any():
        return risk_data.clear()
    if self.bootstrap_nboot > 0:
        surv = risk_data.with_columns(
            [
                (1 - pl.col("pred")).alias("pred"),
                (1 - pl.col("UCI")).alias("LCI"),
                (1 - pl.col("LCI")).alias("UCI"),
            ]
        ).with_columns(pl.lit("survival").alias("estimate"))
    else:
        surv = risk_data.with_columns(
            [(1 - pl.col("pred")).alias("pred"), pl.lit("survival").alias("estimate")]
        )
    return surv


def _clamp(data):
    """Clamp prediction and CI columns to [0, 1] bounds."""
    cols = ["pred", "LCI", "UCI"]
    exists = [c for c in cols if c in data.columns]

    return data.with_columns([pl.col(col).clip(0.0, 1.0) for col in exists])
