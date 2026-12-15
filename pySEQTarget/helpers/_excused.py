def _excused_followup_col(level):
    """Expanded-data column holding the follow-up excuse of a treatment level."""
    return f"excused_followup_{level}"


def _excused_cols(self):
    """
    The excuse column of each treatment level in the expanded data: the one
    ``excused_followup`` builds where it is set, else ``excused_colnames``'.
    """
    followup = list(getattr(self, "excused_followup", None) or [])
    followup += [None] * (len(self.treatment_level) - len(followup))
    names = list(self.excused_colnames)
    names += [None] * (len(self.treatment_level) - len(names))
    return [
        _excused_followup_col(level) if fup is not None else name
        for level, fup, name in zip(self.treatment_level, followup, names)
    ]
