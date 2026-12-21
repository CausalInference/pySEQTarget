import multiprocessing
import os
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Union


@dataclass
class SEQopts:
    """
    Parameter builder for ``pySEQTarget.SEQuential`` analysis

    :param bootstrap_nboot: Number of bootstraps to perform
    :param bootstrap_sample: Proportion of subjects drawn (with replacement) in each bootstrap
        resample, in (0, 1], default ``0.8``. Values below ``1`` give an m-out-of-n bootstrap, which
        is faster on large data; the bootstrap estimates are rescaled by ``sqrt(bootstrap_sample)``
        around the full-data estimate (ratios on the log scale) so that standard errors and
        confidence intervals refer to the full sample size
    :param bootstrap_CI: If bootstrapped, confidence interval level
    :param bootstrap_CI_method: If bootstrapped, confidence interval method ['SE' or 'percentile']
    :param cense_colname: Column name for censoring effect (LTFU, etc.)
    :param cense_denominator: Override to specify denominator patsy formula for
        censoring models; "1" or "" indicate intercept only model
    :param cense_numerator: Override to specify numerator patsy formula for censoring models
    :param cense_eligible_colname: Column name to identify which rows are eligible for censoring model fitting
    :param compevent_colname: Column name specifying a competing event to the outcome
    :param compevent_model: How the outcome and competing event are modelled when
        ``compevent_colname`` is set. ``"binomial"`` (default) fits a pooled logistic
        model for each event on the same rows; ``"multinomial"`` fits a multinomial
        pooled logistic model for the three-level event (none, outcome, competing
        event), the discrete-time analogue of Aalen-Johansen, as two baseline-category
        logits. A row with both events counts as a competing event
    :param condense: Boolean to fit on a few reweighted rows per ID in place of the
        full expansion, which is then built a batch of IDs at a time (requires torch),
        default ``False``
    :param condense_gold_fraction: With ``condense=True``, the share of IDs, in (0, 1],
        expanded exactly for the pilot fits that the condensed rows are matched at
        (at most 5000 IDs), default ``0.1``. Increase it if the pilot fits are
        separated, which is more likely with few IDs or events
    :param covariates: Override to specify the outcome patsy formula for outcome model fitting
    :param denominator: Override to specify the patsy formula for denominator weight
        model fitting. A single string fits the same model in every treatment arm.
        A list with one formula per ``treatment_level`` (in ``treatment_level``
        order) fits a separate denominator model, with its own covariates, in each
        arm; this is only supported for post-expansion weights
        (``weight_preexpansion=False``).
    :param end_of_fup: Boolean to estimate an end-of-follow-up outcome — one measured
        at a single follow-up time rather than as a time-to-event — instead of fitting
        a survival outcome model, default ``False``. The estimate is the weighted
        average of the outcome within each baseline treatment arm, weighted by the
        period-trial-specific weight at the time the outcome is taken. Incompatible
        with ``km_curves`` and ``hazard_estimate``. Results are assembled with
        ``SEQuential.end_of_followup()``.
    :param end_of_fup_time: The follow-up time ``k`` (in follow-up periods since trial
        enrollment) at which the end-of-follow-up outcome is evaluated. Required when
        ``end_of_fup=True``
    :param end_of_fup_type: Type of end-of-follow-up outcome, either ``'binary'`` (the
        default, giving the weighted proportion in each arm) or ``'continuous'``
        (giving the weighted mean)
    :param end_of_fup_window: Half-width of the window used when a trial-period has no
        outcome measurement at exactly ``end_of_fup_time``, default ``0`` (no window).
        Those trial-periods fall back to the measurement nearest to ``k`` within
        ``[k - window, k + window]`` (ties — measurements equally far either side of
        ``k`` — are broken toward the later measurement, so that at least ``k`` of
        follow-up has elapsed); any with no measurement anywhere in the window are
        censored, i.e. excluded from the average
    :param excused: Boolean to allow excused conditions when method is censoring
    :param excused_colnames: Column names (at the same length of treatment_level) specifying excused conditions, default ``[]``
    :param excused_followup: Follow-up times, one per ``treatment_level`` in the same
        order; a switch away from ``treatment_level[i]`` is excused from follow-up
        ``excused_followup[i]`` onwards, e.g. ``[None, 6]`` excuses stopping treatment
        from 6 periods after starting. ``None`` sets no follow-up excuse for that level.
        Combines with ``excused_colnames``, needs ``method="censoring"`` and, when
        weighted, ``weight_preexpansion=False``. Default ``[]``
    :param expand_only: If True, ``SEQuential.expand()`` returns the expanded dataset and skips weighting,
        modelling, and survival steps
    :param glm_package: Backend for fitting logistic (outcome/competing-event)
        models ["statsmodels", "glum", or "torch"], default "statsmodels".
    :param followup_class: Boolean to force followup values to be treated as classes
    :param followup_include: Boolean to force regular followup values into model covariates
    :param followup_spline: Boolean to force followup values to be fit to cubic spline
    :param followup_spline_df: Degrees of freedom for the followup cubic spline, default ``4``
    :param followup_max: Maximum allowed followup in analysis
    :param followup_min: Minimum allowed followup in analysis
    :param hazard_estimate: Boolean to create hazard estimates
    :param indicator_baseline: How to indicate baseline columns in models
    :param indicator_squared: How to indicate squared columns in models
    :param km_curves: Boolean to create survival, risk, and incidence (if applicable) estimates
    :param ncores: Number of cores to use if running in parallel, default ``max(1, cpu_count() - 1)``
    :param numerator: Override to specify the patsy formula for numerator weight
        models; "1" or "" indicate intercept only model. A single string fits the
        same model in every treatment arm. A list with one formula per
        ``treatment_level`` (in ``treatment_level`` order) fits a separate
        numerator model, with its own covariates, in each arm; this is only
        supported for post-expansion weights (``weight_preexpansion=False``).
    :param offload: Boolean to offload intermediate model data to disk
    :param offload_dir: Directory to offload intermediate model data
    :param parallel: Boolean to run bootstrap replicates in parallel. Worker processes are
        started with ``spawn`` on every platform, so in a script the code that runs the
        analysis must be under ``if __name__ == "__main__":`` (not needed in Jupyter or the REPL)
    :param plot_colors: List of colors for KM plots, if applicable, default ``["#F8766D", "#00BFC4", "#555555"]``
    :param plot_labels: List of length treat_level to specify treatment labeling, default ``[]``
    :param plot_title: Plot title
    :param plot_type: Type of plot to show ["risk", "survival" or "incidence" if compevent is specified]
    :param risk_times: Followup times at which to report risk difference and risk ratio when ``km_curves = True``.
        Each requested time is snapped to the latest available followup at or before it, and the maximum
        followup is always included. Defaults to ``None`` (report at the maximum followup only).
    :param seed: RNG seed
    :param selection_first_trial: Boolean to only use first trial for analysis (similar to non-expanded)
    :param selection_sample: Proportion of the ID-trials starting on the first level of
        ``treatment_level`` to keep when ``selection_random=True``, in (0, 1], default ``0.8``
    :param selection_random: Boolean to randomly subsample the ID-trials starting on the first
        level of ``treatment_level`` (e.g. the untreated), keeping a proportion ``selection_sample``
        of them, sampled without replacement, and all other ID-trials. This reduces computation.
        The models are fit on the kept ID-trials unweighted - selection depends only on baseline
        treatment, which the outcome model conditions on - while the risks and hazard ratios are
        standardized with the kept ID-trials of the first level weighted by
        ``1 / selection_sample``, so they refer to all ID-trials (the weighted hazard-ratio Cox
        fit always uses lifelines, as scikit-survival's Cox model takes no weights). Selection is
        made once, from ``seed``; bootstrap confidence intervals, which resample subjects from the
        kept ID-trials, include the variability it adds
    :param subgroup_colname: Column name for subgroups to share the same weighting but different outcome model fits
    :param treatment_level: List of eligible treatment levels within treatment_col, default ``[0, 1]``
    :param trial_include: Boolean to force trial values into model covariates
    :param visit_colname: Column name specifying visit number
    :param weight_eligible_colnames: List of column names of length
        treatment_level to identify which rows are eligible for weight fitting, default ``[]``
    :param weight_fit_method: The fitting method to be used ["newton", "bfgs", "lbfgs", "nm"], default "newton"
    :param weight_min: Minimum weight
    :param weight_max: Maximum weight
    :param weight_lag_condition: Boolean to fit weights based on their treatment lag
    :param weight_p99: Boolean to force weight min and max to be 1st and 99th percentile respectively
    :param weight_preexpansion: Boolean to fit weights on preexpanded data
    :param weight_stabilized: Boolean to use stabilized IP weights, default ``True``.
        ``False`` fits no numerator models, so the treatment weights are cumulative
        products of ``1 / denominator`` and any ``numerator`` is ignored; LTFU and
        visit weights keep their numerators
    :param weight_spline: Boolean to model time in the default weight models with a
        centred natural cubic spline (patsy's ``cr()``) instead of a quadratic,
        making the baseline hazard a flexible function of time, default ``False``.
        Ignored for weight models given an explicit ``numerator``/``denominator``/
        ``cense_*`` formula — write ``cr(..., constraints="center")`` terms into those
        directly
    :param weight_spline_df: Degrees of freedom for ``cr()`` when ``weight_spline=True``,
        at least ``2``. Default ``4``
    :param verbose: Boolean to print dataset size summaries and bootstrap information
    :param weighted: Boolean to weight analysis
    """

    bootstrap_nboot: int = 0
    bootstrap_sample: float = 0.8
    bootstrap_CI: float = 0.95
    bootstrap_CI_method: Literal["se", "percentile"] = "se"
    cense_colname: Optional[str] = None
    cense_denominator: Optional[str] = None
    cense_numerator: Optional[str] = None
    cense_eligible_colname: Optional[str] = None
    compevent_colname: Optional[str] = None
    compevent_model: Literal["binomial", "multinomial"] = "binomial"
    condense: bool = False
    condense_gold_fraction: float = 0.1
    covariates: Optional[str] = None
    cox_package: Literal["lifelines", "scikit-survival"] = "lifelines"
    denominator: Optional[Union[str, List[str]]] = None
    end_of_fup: bool = False
    end_of_fup_time: Optional[float] = None
    end_of_fup_type: Literal["binary", "continuous"] = "binary"
    end_of_fup_window: float = 0.0
    excused: bool = False
    excused_colnames: List[str] = field(default_factory=lambda: [])
    excused_followup: List[Optional[float]] = field(default_factory=lambda: [])
    expand_only: bool = False
    glm_package: Literal["statsmodels", "glum", "torch"] = "statsmodels"
    followup_class: bool = False
    followup_include: bool = True
    followup_max: int = None
    followup_min: int = 0
    followup_spline: bool = False
    followup_spline_df: int = 4
    hazard_estimate: bool = False
    indicator_baseline: str = "_bas"
    indicator_squared: str = "_sq"
    km_curves: bool = False
    ncores: Optional[int] = None
    numerator: Optional[Union[str, List[str]]] = None
    offload: bool = False
    offload_dir: str = "_seq_models"
    parallel: bool = False
    plot_colors: List[str] = field(
        default_factory=lambda: ["#F8766D", "#00BFC4", "#555555"]
    )
    plot_labels: List[str] = field(default_factory=lambda: [])
    plot_title: str = None
    plot_type: Literal["risk", "survival", "incidence"] = "survival"
    risk_times: Optional[List[float]] = None
    seed: Optional[int] = None
    selection_first_trial: bool = False
    selection_sample: float = 0.8
    selection_random: bool = False
    subgroup_colname: str = None
    treatment_level: List[int] = field(default_factory=lambda: [0, 1])
    trial_include: bool = True
    visit_colname: str = None
    weight_eligible_colnames: List[str] = field(default_factory=lambda: [])
    weight_fit_method: Literal["newton", "bfgs", "lbfgs", "nm"] = "newton"
    weight_min: float = 0.0
    weight_max: float = None
    weight_lag_condition: bool = True
    weight_p99: bool = False
    weight_preexpansion: bool = True
    weight_stabilized: bool = True
    weight_spline: bool = False
    weight_spline_df: int = 4
    verbose: bool = False
    weighted: bool = False

    def _validate_bools(self):
        bools = [
            "condense",
            "end_of_fup",
            "excused",
            "expand_only",
            "followup_class",
            "followup_include",
            "followup_spline",
            "hazard_estimate",
            "km_curves",
            "parallel",
            "selection_first_trial",
            "selection_random",
            "trial_include",
            "verbose",
            "weight_lag_condition",
            "weight_p99",
            "weight_preexpansion",
            "weight_stabilized",
            "weight_spline",
            "weighted",
        ]
        for i in bools:
            if not isinstance(getattr(self, i), bool):
                raise TypeError(f"{i} must be a boolean value.")

    def _validate_ranges(self):
        if not isinstance(self.bootstrap_nboot, int) or self.bootstrap_nboot < 0:
            raise ValueError("bootstrap_nboot must be a positive integer.")
        if self.ncores < 1 or not isinstance(self.ncores, int):
            raise ValueError("ncores must be a positive integer.")
        if not (0.0 < self.bootstrap_sample <= 1.0):
            raise ValueError("bootstrap_sample must be between 0 (exclusive) and 1.")
        if not (0.0 < self.bootstrap_CI < 1.0):
            raise ValueError("bootstrap_CI must be between 0 and 1.")
        if not (0.0 < self.selection_sample <= 1.0):
            raise ValueError("selection_sample must be between 0 (exclusive) and 1.")
        if not (0.0 < self.condense_gold_fraction <= 1.0):
            raise ValueError(
                "condense_gold_fraction must be between 0 (exclusive) and 1."
            )
        if self.weight_max is not None and self.weight_max <= self.weight_min:
            raise ValueError(
                f"weight_min ({self.weight_min}) must be less than weight_max ({self.weight_max})."
            )
        if self.followup_max is not None and self.followup_max <= self.followup_min:
            raise ValueError(
                f"followup_min ({self.followup_min}) must be less than followup_max ({self.followup_max})."
            )
        if self.risk_times is not None:
            times = (
                self.risk_times
                if isinstance(self.risk_times, (list, tuple))
                else [self.risk_times]
            )
            if any(not isinstance(t, (int, float)) or t < 0 for t in times):
                raise ValueError("risk_times values must be non-negative numbers.")
        if any(
            t is not None
            and (isinstance(t, bool) or not isinstance(t, (int, float)))
            or (t is not None and t < 0)
            for t in self.excused_followup
        ):
            raise ValueError(
                "excused_followup values must be non-negative follow-up times or None."
            )

        if self.end_of_fup:
            if self.end_of_fup_time is None or not isinstance(
                self.end_of_fup_time, (int, float)
            ):
                raise ValueError(
                    "end_of_fup_time must be a single non-missing follow-up time "
                    "when end_of_fup=True."
                )
            if self.end_of_fup_time < 0:
                raise ValueError("end_of_fup_time must be non-negative.")
            if not isinstance(self.end_of_fup_window, (int, float)) or (
                self.end_of_fup_window < 0
            ):
                raise ValueError(
                    "end_of_fup_window must be a single non-negative number."
                )

    def _validate_choices(self):
        if self.plot_type not in ["risk", "survival", "incidence"]:
            raise ValueError(
                "plot_type must be either 'risk', 'survival', or 'incidence'."
            )
        if self.bootstrap_CI_method not in ["se", "percentile"]:
            raise ValueError("bootstrap_CI_method must be one of 'se' or 'percentile'")
        if self.glm_package not in ["statsmodels", "glum", "torch"]:
            raise ValueError("glm_package must be 'statsmodels', 'glum', or 'torch'")
        if self.cox_package not in ["lifelines", "scikit-survival"]:
            raise ValueError("cox_package must be 'lifelines' or 'scikit-survival'")
        if self.end_of_fup_type not in ["binary", "continuous"]:
            raise ValueError("end_of_fup_type must be 'binary' or 'continuous'")
        if self.compevent_model not in ["binomial", "multinomial"]:
            raise ValueError("compevent_model must be 'binomial' or 'multinomial'")

    def _validate_formulas(self):
        # A list where a single formula is expected only fails much further
        # downstream, so name the offending argument here. Only numerator and
        # denominator may be per-arm lists (length checked in _param_checker).
        for i in ("covariates", "cense_numerator", "cense_denominator"):
            attr = getattr(self, i)
            if attr is not None and not isinstance(attr, str):
                raise TypeError(
                    f"{i} must be a single patsy formula string or None, but a "
                    f"{type(attr).__name__} was supplied."
                )
        for i in ("numerator", "denominator"):
            attr = getattr(self, i)
            if attr is None or isinstance(attr, str):
                continue
            if not isinstance(attr, (list, tuple)):
                raise TypeError(
                    f"{i} must be a patsy formula string, None, or one formula "
                    f"per treatment_level, but a {type(attr).__name__} was supplied."
                )
            if len(attr) == 0:
                raise ValueError(
                    f"{i} must be a patsy formula string, None, or one formula "
                    "per treatment_level, but an empty sequence was supplied."
                )

    def _normalize_formulas(self):
        for i in (
            "covariates",
            "numerator",
            "denominator",
            "cense_numerator",
            "cense_denominator",
        ):
            attr = getattr(self, i)
            if attr is None:
                continue
            if isinstance(attr, list):
                # Per-treatment-level formulas (numerator/denominator): strip
                # whitespace from each element, leaving None entries untouched.
                setattr(
                    self,
                    i,
                    ["".join(a.split()) if isinstance(a, str) else a for a in attr],
                )
            else:
                setattr(self, i, "".join(attr.split()))

    def __post_init__(self):
        if self.ncores is None:
            self.ncores = max(1, multiprocessing.cpu_count() - 1)
        self._validate_bools()
        self._validate_ranges()
        self._validate_choices()
        self._validate_formulas()
        self._normalize_formulas()

        if self.offload:
            os.makedirs(self.offload_dir, exist_ok=True)
