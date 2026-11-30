def _check_arms(self, present=None):
    """
    Raises before fitting if some treatment level starts no trial in the
    expanded data, so the arms cannot be compared (e.g. ``selection_first_trial``
    when every first eligible trial starts on the same treatment).

    :param present: Baseline treatment values seen, default those in ``self.DT``
    """
    if present is None:
        tx_bas = f"{self.treatment_col}{self.indicator_baseline}"
        present = self.DT[tx_bas].unique().to_list()
    present = {str(v) for v in present}
    missing = [str(lvl) for lvl in self.treatment_level if str(lvl) not in present]
    if missing:
        msg = (
            f"No trials in the expanded data start on treatment level(s) "
            f"{', '.join(missing)} of '{self.treatment_col}', so the arms cannot "
            "be compared"
        )
        if self.selection_first_trial:
            msg += (
                ". With selection_first_trial=True only each ID's first eligible "
                "trial is kept"
            )
        raise ValueError(msg)
