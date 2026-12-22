import numpy as np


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


def _before_excuse(self, frame):
    """
    Rows of a weight frame (pandas, in follow-up order within each trial) that
    come before any excused switch in their trial. Once a switch is excused no
    later switch in that trial is censored, so with post-expansion weights the
    rows at and after it say nothing about the probability of censoring; left
    in, an initiator who stops with an excuse would enter the untreated arm's
    models.
    """
    if not self.excused or self.weight_preexpansion or "isExcused" not in frame:
        return np.ones(len(frame), bool)
    excused = frame["isExcused"].fillna(False).astype(int)
    count = excused.groupby([frame[self.id_col], frame["trial"]]).cumsum()
    return count.to_numpy() == 0
