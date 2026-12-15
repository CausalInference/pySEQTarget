import datetime
import tempfile
import time
import warnings
from collections import Counter
from dataclasses import asdict
from typing import List, Literal, Optional

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from .analysis import (_calculate_hazard, _calculate_survival, _clamp,
                       _create_endoffup, _eof_counts, _eof_estimate,
                       _eof_frame, _eof_summary, _outcome_fit, _pred_risk,
                       _risk_estimates, _slim_model, _subgroup_fit)
from .error import _check_arms, _data_checker, _param_checker
from .expansion import _binder, _diagnostics, _dynamic, _random_selection
from .helpers import (Offloader, _bake_model_formulas, _col_string,
                      _format_time, bootstrap_loop)
from .helpers._fix_categories import _cast_fixed_categories
from .initialization import (_cense_denominator, _cense_numerator,
                             _denominator, _numerator, _outcome)
from .plot import _survival_plot
from .SEQopts import SEQopts
from .SEQoutput import SEQoutput
from .weighting import (_fit_denominator, _fit_LTFU, _fit_numerator,
                        _fit_visit, _offload_weights, _weight_bind,
                        _weight_predict, _weight_setup, _weight_stats)

# Default seed used when the user supplies none, so an unseeded run is
# deterministic across processes (matching SEQTaRget's capture of .Random.seed).
_DEFAULT_SEED = 0


def _collect_models(self, kind):
    """One model per replicate, main fit first; keyed by subgroup for subgroup analyses."""
    if self.subgroup_colname is None:
        return [models[kind] for models in self.outcome_model]
    return {
        val: [models[val][kind] for models in self.outcome_model if val in models]
        for val in self._unique_subgroups
    }


def _condensed_fit(self):
    from .condense import condense

    c = self.condensed = condense(
        self, self._store, gold_fraction=self.condense_gold_fraction
    )
    self.weight_stats = c.weight_stats
    self.diagnostics = c.diagnostics
    weights = c.fit_weights()
    for name in ("cense_numerator", "cense_denominator"):
        if name in weights:
            setattr(self, f"{name}_model", weights[name])
    for kind in ("numerator", "denominator"):
        levels = range(len(self.treatment_level))
        models = [weights.get(f"{kind}_{i}") for i in levels]
        if any(m is not None for m in models):
            setattr(self, f"{kind}_model", models)
    if self.end_of_fup:
        return {"eof": None}
    if self.bootstrap_nboot > 0:
        c.bootstrap(self.bootstrap_nboot, self.bootstrap_sample)
    kinds = ["outcome"] + (["compevent"] if self.compevent_colname else [])
    if self.subgroup_colname is None:
        return {kind: c.fit(kind) for kind in kinds}
    self._unique_subgroups = c.census.subgroups
    return {
        val: {kind: c.fit(kind, subgroup=val) for kind in kinds}
        for val in c.census.subgroups
    }


class SEQuential:
    """
    Primary class initializer for SEQuential target trial emulation

    :param data: Data for analysis
    :param id_col: Column name for unique patient IDs
    :param time_col: Column name for observational time points
    :param eligible_col: Column name for analytical eligibility
    :param treatment_col: Column name specifying treatment per time_col
    :param outcome_col: Column name specifying outcome per time_col
    :param time_varying_cols: Time-varying column names as covariates (BMI, Age, etc.)
    :param fixed_cols: Fixed column names as covariates (Sex, YOB, etc.). Numeric
        columns enter as continuous; supply categorical ones as string or Categorical
    :param method: Method for analysis ['ITT', 'dose-response', or 'censoring']
    :param parameters: Parameters to augment analysis, specified with ``pySEQTarget.SEQopts``
    :type parameters: Optional[SEQopts] or None
    """

    def __init__(
        self,
        data: pl.DataFrame,
        id_col: str,
        time_col: str,
        eligible_col: str,
        treatment_col: str,
        outcome_col: str,
        time_varying_cols: Optional[List[str]] = None,
        fixed_cols: Optional[List[str]] = None,
        method: Literal["ITT", "dose-response", "censoring"] = "ITT",
        parameters: Optional[SEQopts] = None,
    ) -> None:
        self.data = data
        self.id_col = id_col
        self.time_col = time_col
        self.eligible_col = eligible_col
        self.treatment_col = treatment_col
        self.outcome_col = outcome_col
        # Normalize the documented-Optional covariate lists to [] once, so the
        # many downstream `for col in self.fixed_cols` / set() sites need no
        # None guards.
        self.time_varying_cols = time_varying_cols if time_varying_cols else []
        self.fixed_cols = fixed_cols if fixed_cols else []
        self.method = method

        self._time_initialized = datetime.datetime.now()

        if parameters is None:
            parameters = SEQopts()

        for name, value in asdict(parameters).items():
            setattr(self, name, value)

        # Mirror SEQTaRget (R): always pin a concrete seed so the Monte-Carlo
        # hazard simulation is reseeded before each run and is reproducible.
        # R captures .Random.seed when none is given, which is fixed in a fresh
        # process, so an unseeded R run is deterministic across runs. We match
        # that with a fixed default seed rather than falling back to the global,
        # never-reseeded np.random — which let hazard estimates change silently
        # between otherwise identical runs.
        if self.seed is None:
            self.seed = _DEFAULT_SEED
            if self.verbose:
                print(f"No seed supplied; using default seed {self.seed}")
        self._rng = np.random.RandomState(self.seed)

        self._offloader = Offloader(enabled=self.offload, dir=self.offload_dir)

        if self.covariates is None:
            self.covariates = _outcome(self)

        if not self.weight_stabilized and (not self.weighted or self.method == "ITT"):
            warnings.warn(
                "'weight_stabilized=False' only affects the treatment weights of a "
                "weighted, non-ITT analysis and has no effect here",
                UserWarning,
                stacklevel=2,
            )

        if self.weighted:
            if not self.weight_stabilized and self.method != "ITT":
                # No numerator model is fit; "1" is for display only
                if self.numerator is not None:
                    warnings.warn(
                        "'numerator' is ignored when weight_stabilized=False",
                        UserWarning,
                        stacklevel=2,
                    )
                self.numerator = "1"
            elif self.numerator is None:
                self.numerator = _numerator(self)

            if self.denominator is None:
                self.denominator = _denominator(self)

            if self.cense_colname is not None or self.visit_colname is not None:
                if self.cense_numerator is None:
                    self.cense_numerator = _cense_numerator(self)

                if self.cense_denominator is None:
                    self.cense_denominator = _cense_denominator(self)

        _param_checker(self)
        _data_checker(self)

    def __getstate__(self):
        # The glum design-info cache (_outcome_fit) holds patsy DesignInfo
        # objects, which can't be pickled (patsy #26). It is a per-process speed
        # cache rebuilt lazily on first fit, so drop it when crossing a process
        # boundary (parallel bootstrap / offload); workers repopulate it. Without
        # this, parallel=True + glm_package="glum" crashes on pickling.
        state = self.__dict__.copy()
        state.pop("_patsy_design_cache", None)
        return state

    def expand(self):
        """
        Creates the sequential, emulated target trial structure.
        If ``expand_only`` is set in parameters, returns the expanded dataset as a
        :class:`polars.DataFrame` and skips all subsequent analysis steps.
        """
        start = time.perf_counter()

        if self.condense:
            # expansion happens in batches at fit
            from .condense import RecordStore

            # removed when the analysis no longer holds it
            path = tempfile.mkdtemp(
                prefix="seq_record_", dir=self.offload_dir if self.offload else None
            )
            self._store = RecordStore.write(
                self.data, self.id_col, path, temporary=True
            )
            self.DT = None
            self._expansion_time = _format_time(start, time.perf_counter())
            return

        if self.verbose:
            n, m = self.data.shape
            print(f"Full dataset: {n:,} observations, {m} variables")
            n_elig = self.data.filter(pl.col(self.eligible_col) == 1).shape[0]
            print(f"Eligible observations: {n_elig:,}")

        kept = [
            self.cense_colname,
            self.cense_eligible_colname,
            self.compevent_colname,
            self.visit_colname,
            self.subgroup_colname,
            *self.weight_eligible_colnames,
            *self.excused_colnames,
        ]

        self.data = self.data.with_columns(
            [
                pl.when(pl.col(self.treatment_col).is_in(self.treatment_level))
                .then(self.eligible_col)
                .otherwise(0)
                .alias(self.eligible_col),
                pl.col(self.treatment_col).shift(1).over([self.id_col]).alias("tx_lag"),
                pl.lit(False).alias("switch"),
            ]
        ).with_columns(
            [
                pl.when(pl.col(self.time_col) == 0)
                .then(pl.lit(False))
                .otherwise(
                    (pl.col("tx_lag").is_not_null())
                    & (pl.col("tx_lag") != pl.col(self.treatment_col))
                )
                .cast(pl.Int8)
                .alias("switch")
            ]
        )

        self.DT = _binder(
            self,
            kept_cols=_col_string(
                [
                    self.covariates,
                    self.numerator,
                    self.denominator,
                    self.cense_numerator,
                    self.cense_denominator,
                ]
            ).union(kept),
        )

        if self.verbose:
            n, m = self.DT.shape
            print(f"Expanded dataset: {n:,} observations, {m} variables")

        if self.method == "dose-response" or (
            self.method == "censoring" and not self.expand_only
        ):
            _dynamic(self)
        if self.selection_random:
            _random_selection(self)
            if self.verbose:
                n, m = self.DT.shape
                print(f"Sampled expanded dataset: {n:,} observations, {m} variables")
        _diagnostics(self)

        if self.verbose:
            n, m = self.DT.shape
            print(f"Final analysis dataset: {n:,} observations, {m} variables")
            # Under censoring the outcome model is fit only on the un-censored
            # rows (switch != 1, matching _outcome_fit); the rest are retained in
            # the dataset but artificially censored. Report the split so the
            # count lines up with implementations that print only the modelled
            # rows (e.g. Stata seqtte).
            if self.method == "censoring" and "switch" in self.DT.columns:
                n_censored = self.DT.filter(pl.col("switch") == 1).height
                print(
                    f"  entering outcome model (uncensored): {n - n_censored:,}\n"
                    f"  artificially censored (treatment switch): {n_censored:,}"
                )

        end = time.perf_counter()
        self._expansion_time = _format_time(start, end)

        if self.expand_only:
            return self.DT

    def bootstrap(self, **kwargs) -> None:
        """
        Internally sets up bootstrapping - creating a list of IDs to use per iteration
        """
        allowed = {
            "bootstrap_nboot",
            "bootstrap_sample",
            "bootstrap_CI",
            "bootstrap_CI_method",
        }
        for key, value in kwargs.items():
            if key in allowed:
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown argument: {key}")
        if self.condense:
            return
        UIDs = (
            self.DT.select(pl.col(self.id_col))
            .unique()
            .sort(self.id_col)
            .to_series()
            .to_list()
        )
        NIDs = len(UIDs)

        if self.verbose:
            n_sample = round(self.bootstrap_sample * NIDs)
            n_obs_sample = round(self.bootstrap_sample * len(self.DT))
            print(
                f"Bootstrapping with {self.bootstrap_sample * 100:.4g}% of "
                f"{NIDs:,} subjects "
                f"({n_sample:,} subjects, ~{n_obs_sample:,} observations per resample) "
                f"{self.bootstrap_nboot} times"
            )

        self._boot_samples = []
        for _ in range(self.bootstrap_nboot):
            sampled_IDs = self._rng.choice(
                UIDs, size=int(self.bootstrap_sample * NIDs), replace=True
            )
            id_counts = Counter(sampled_IDs)
            self._boot_samples.append(id_counts)

    @bootstrap_loop
    def fit(self) -> None:
        """
        Fits weight models (numerator, denominator, censoring) and outcome models (outcome, competing event)
        """
        if (
            self.bootstrap_nboot > 0
            and not self.condense
            and not hasattr(self, "_boot_samples")
        ):
            raise ValueError(
                "Bootstrap sampling not found. Please run the 'bootstrap' method before fitting with bootstrapping."
            )
        if self.condense:
            return _condensed_fit(self)

        boot_idx = None
        if hasattr(self, "_current_boot_idx"):
            boot_idx = self._current_boot_idx

        # Fix every cr(x, df = N) term's knots from the full data the model is
        # fit on, so each replicate builds the same basis as the main fit.
        if boot_idx is None:
            _check_arms(self)
            _bake_model_formulas(self)

        if self.weighted:
            # With weight_preexpansion the weight models are fit on the
            # un-resampled pre-expansion data, so every bootstrap replicate
            # would refit bit-identical models and re-predict identical
            # weights. Cache the predicted weight frame from the main fit and
            # reuse it on replicates; only the join onto the resampled DT
            # (_weight_bind) and the resulting weight stats differ.
            cached_WDT = (
                getattr(self, "_main_weight_WDT", None)
                if boot_idx is not None and self.weight_preexpansion
                else None
            )
            if cached_WDT is not None:
                _weight_bind(self, cached_WDT)
                self.weight_stats = _weight_stats(self)
            else:
                WDT_pl = _weight_setup(self)
                if not self.weight_preexpansion and not self.excused:
                    WDT_pl = WDT_pl.filter(pl.col("followup") > 0)

                # The weight-fit helpers (_fit_LTFU etc.) use pandas-style
                # indexing and pass pandas frames to glum/statsmodels, so we
                # convert once. The fits don't mutate WDT_pd - they store
                # models on `self` - so we keep the original polars frame for
                # the downstream steps rather than paying a pl.from_pandas()
                # round-trip per replicate.
                WDT_pd = _cast_fixed_categories(self.fixed_cols, WDT_pl.to_pandas())

                _fit_LTFU(self, WDT_pd)
                _fit_visit(self, WDT_pd)
                # A subject's first row has no previous treatment (tx_lag is a fill)
                tx_WDT_pd = (
                    WDT_pd[WDT_pd.groupby(self.id_col).cumcount() > 0]
                    if self.weight_preexpansion
                    else WDT_pd
                )
                _fit_numerator(self, tx_WDT_pd)
                _fit_denominator(self, tx_WDT_pd)

                if self.offload:
                    _offload_weights(self, boot_idx)

                del WDT_pd
                WDT = _weight_predict(self, WDT_pl)
                if self.weight_preexpansion and boot_idx is None:
                    self._main_weight_WDT = WDT
                _weight_bind(self, WDT)
                self.weight_stats = _weight_stats(self)

        is_boot = boot_idx is not None
        start = getattr(self, "_outcome_start_params", None) if is_boot else None

        if self.end_of_fup:
            # An end-of-follow-up outcome is a weighted average read at a single
            # follow-up time, not a fitted model — skip the outcome model.
            est = _eof_estimate(self)
            if not is_boot:
                # Counted from the same data as the estimate so the two always
                # reconcile; only the main fit populates the diagnostics.
                DT_eof = _eof_frame(self)
                diag = dict(getattr(self, "diagnostics", None) or {})
                diag["unique_eof"] = _eof_counts(self, DT_eof, unique=True)
                diag["nonunique_eof"] = _eof_counts(self, DT_eof, unique=False)
                if self.end_of_fup_type == "continuous":
                    # Mean/SD of the analysed measurements stands in for the
                    # (suppressed) outcome count tables for continuous outcomes
                    diag["eof_summary"] = _eof_summary(self, DT_eof)
                self.diagnostics = diag
            return {"eof": est}

        if self.subgroup_colname is not None:
            models_list = _subgroup_fit(self, start_params=start)
            if is_boot:
                for sg in models_list.values():
                    for m in sg.values():
                        _slim_model(m)
            else:
                self._outcome_start_params = {
                    val: {
                        key: (m.params.values, list(m.model.exog_names))
                        for key, m in sg.items()
                    }
                    for val, sg in models_list.items()
                }
            return models_list

        start_outcome = (start or {}).get("outcome")
        start_compevent = (start or {}).get("compevent")

        models = {
            "outcome": _outcome_fit(
                self,
                self.DT,
                self.outcome_col,
                self.covariates,
                self.weighted,
                "weight",
                start_params=start_outcome,
            )
        }
        if self.compevent_colname is not None:
            models["compevent"] = _outcome_fit(
                self,
                self.DT,
                self.compevent_colname,
                self.covariates,
                self.weighted,
                "weight",
                start_params=start_compevent,
            )

        if is_boot:
            # Replicate models are kept until the end of the run; drop their
            # per-row data so memory does not grow with bootstrap_nboot
            for m in models.values():
                _slim_model(m)
        else:
            self._outcome_start_params = {
                k: (m.params.values, list(m.model.exog_names))
                for k, m in models.items()
            }

        if self.offload:
            offloaded_models = {}
            for key, model in models.items():
                offloaded_models[key] = self._offloader.save_model(model, key, boot_idx)
            return offloaded_models
        return models

    def survival(self, **kwargs) -> None:
        """
        Uses fit outcome models (outcome, competing event) to estimate risk, survival, and incidence curves
        """
        allowed = {"bootstrap_CI", "bootstrap_CI_method"}
        for key, val in kwargs.items():
            if key in allowed:
                setattr(self, key, val)
            else:
                raise ValueError(f"Unknown or misplaced argument: {key}")

        if self.end_of_fup:
            raise ValueError(
                "Survival curves are not available with end_of_fup=True; use "
                "the 'end_of_followup' method instead."
            )

        if not hasattr(self, "outcome_model") or not self.outcome_model:
            raise ValueError(
                "Outcome model not found. Please run the 'fit' method before calculating survival."
            )

        start = time.perf_counter()

        if self.condense:
            out = self.condensed.survival(
                CI=self.bootstrap_CI,
                CI_method=self.bootstrap_CI_method,
                risk_times=self.risk_times,
            )
            self.km_data = out.pop("km_data")
            self.risk_estimates = out
            self._survival_time = _format_time(start, time.perf_counter())
            return

        risk_data = _pred_risk(self)
        surv_data = _calculate_survival(self, risk_data)
        self.km_data = _clamp(pl.concat([risk_data, surv_data]))
        self.risk_estimates = _risk_estimates(self)

        if hasattr(self, "_boot_risks"):
            del self._boot_risks

        end = time.perf_counter()
        self._survival_time = _format_time(start, end)

    def end_of_followup(self) -> None:
        """
        Assembles the end-of-follow-up estimates (``end_of_fup=True``):
        the per-arm weighted proportion or mean read at ``end_of_fup_time``
        (``eof_data``) and the pairwise between-arm contrasts
        (``eof_comparison``), with bootstrap confidence intervals when
        bootstrapped. Contrasts are paired by bootstrap iteration, so the
        interval accounts for the correlation between arms.
        """
        start = time.perf_counter()

        if not self.end_of_fup:
            raise ValueError(
                "End-of-follow-up estimates were not created as a result of "
                "end_of_fup=False."
            )
        if not hasattr(self, "outcome_model") or not self.outcome_model:
            raise ValueError(
                "End-of-follow-up estimates not found. Please run the 'fit' "
                "method before assembling them."
            )

        if self.condense:
            eof = self.condensed.end_of_followup(
                self.bootstrap_nboot,
                self.bootstrap_sample,
                CI=self.bootstrap_CI,
                CI_method=self.bootstrap_CI_method,
            )
        else:
            eof = _create_endoffup(self)
        self.eof_data = eof["eof_data"]
        self.eof_comparison = eof["eof_comparison"]

        end = time.perf_counter()
        self._eof_time = _format_time(start, end)

    def hazard(self) -> None:
        """
        Uses fit outcome models (outcome, competing event) to estimate hazard ratios.
        With a competing event there are two rows, labelled in the ``Model``
        column: the Fine-Gray (subdistribution) hazard ratio, and the
        cause-specific one, which treats the competing event as censoring
        """
        start = time.perf_counter()

        if self.end_of_fup:
            raise ValueError(
                "Hazard ratios are not available with end_of_fup=True; use "
                "the 'end_of_followup' method instead."
            )

        if self.method == "dose-response":
            raise NotImplementedError(
                "Hazard ratio estimation is not supported for method='dose-response': "
                "the counterfactual simulation only sets the baseline treatment, but "
                "the dose-response outcome model depends on the cumulative dose, so "
                "both arms would simulate identical outcomes (HR ≈ 1)."
            )

        if not hasattr(self, "outcome_model") or not self.outcome_model:
            raise ValueError(
                "Outcome model not found. Please run the 'fit' method before calculating hazard ratio."
            )
        if self.condense:
            self.hazard_ratio = self.condensed.hazard(
                CI=self.bootstrap_CI, CI_method=self.bootstrap_CI_method
            )
        else:
            self.hazard_ratio = _calculate_hazard(self)

        end = time.perf_counter()
        self._hazard_time = _format_time(start, end)

    def plot(self, **kwargs) -> None:
        """
        Shows a plot specific to plot_type
        """
        allowed = {"plot_type", "plot_colors", "plot_title", "plot_labels"}
        for key, val in kwargs.items():
            if key in allowed:
                setattr(self, key, val)
            else:
                raise ValueError(f"Unknown or misplaced argument: {key}")
        self.km_graph = _survival_plot(self)
        plt.show()

    def collect(self) -> SEQoutput:
        """
        Collects all results currently created into ``SEQoutput`` class
        """
        self._time_collected = datetime.datetime.now()

        generated = [
            "numerator_model",
            "denominator_model",
            "outcome_model",
            "hazard_ratio",
            "risk_estimates",
            "km_data",
            "km_graph",
            "diagnostics",
            "_survival_time",
            "_hazard_time",
            "_model_time",
            "_expansion_time",
            "weight_stats",
            "eof_data",
            "eof_comparison",
        ]
        for attr in generated:
            if not hasattr(self, attr):
                setattr(self, attr, None)

        # Options ==========================
        base = SEQopts()

        for name, value in vars(self).items():
            if name in asdict(base).keys():
                setattr(base, name, value)

        # Timing =========================
        time = {
            "start_time": self._time_initialized,
            "expansion_time": self._expansion_time,
            "model_time": self._model_time,
            "survival_time": self._survival_time,
            "hazard_time": self._hazard_time,
            "collection_time": self._time_collected,
        }

        if self.end_of_fup:
            # No outcome model is fit for an end-of-follow-up outcome
            outcome_models = None
            compevent_models = None
        elif self.outcome_model is not None:
            outcome_models = _collect_models(self, "outcome")
            if self.compevent_colname is not None:
                compevent_models = _collect_models(self, "compevent")
            else:
                compevent_models = None
        else:
            # collect() before fit(): no models to report, but the rest of the
            # output (diagnostics, timings) is still valid.
            outcome_models = None
            compevent_models = None

        if self.risk_estimates is None:
            risk_ratio = risk_difference = None
        else:
            risk_ratio = self.risk_estimates["risk_ratio"]
            risk_difference = self.risk_estimates["risk_difference"]

        output = SEQoutput(
            options=base,
            method=self.method,
            numerator_models=self.numerator_model,
            denominator_models=self.denominator_model,
            outcome_models=outcome_models,
            compevent_models=compevent_models,
            weight_statistics=self.weight_stats,
            hazard=self.hazard_ratio,
            km_data=self.km_data,
            km_graph=self.km_graph,
            risk_ratio=risk_ratio,
            risk_difference=risk_difference,
            eof_data=self.eof_data,
            eof_comparison=self.eof_comparison,
            time=time,
            diagnostic_tables=self.diagnostics,
        )

        return output
