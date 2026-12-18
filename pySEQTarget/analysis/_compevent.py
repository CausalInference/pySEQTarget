import numpy as np


def _multinomial(self):
    return self.compevent_colname is not None and self.compevent_model == "multinomial"


def _event_rows(self, outcome, frame):
    """
    Mask of the rows of ``frame`` (polars or pandas) a model of ``outcome`` is
    fit on, or None for all of them. The multinomial model fits each event
    against neither event, so the outcome model drops rows with a competing
    event, and the competing event model drops rows with only the outcome; a
    row with both is a competing event.
    """
    if not _multinomial(self) or outcome not in (
        self.outcome_col,
        self.compevent_colname,
    ):
        return None
    y = np.asarray(frame[self.outcome_col], float) == 1
    d = np.asarray(frame[self.compevent_colname], float) == 1
    return ~d if outcome == self.outcome_col else ~(y & ~d)


def _softmax_hazards(p_outcome, p_compevent):
    """
    Hazards of the outcome and competing event from the multinomial model's two
    baseline-category logits: exp(eta_Y) / (1 + exp(eta_Y) + exp(eta_D)), which
    in their probabilities is p_Y (1 - p_D) / (1 - p_Y p_D), and likewise for D.
    Works on numpy arrays and polars expressions alike.
    """
    total = 1 - p_outcome * p_compevent
    return p_outcome * (1 - p_compevent) / total, p_compevent * (1 - p_outcome) / total


def _compevent_hazards(p_outcome, p_compevent, multinomial):
    """
    Per-interval hazards of the outcome with no competing event, and of staying
    free of both events, from the outcome and competing event models'
    probabilities. Works on numpy arrays and polars expressions alike.
    """
    if multinomial:
        h_outcome, h_compevent = _softmax_hazards(p_outcome, p_compevent)
        return h_outcome, 1 - h_outcome - h_compevent
    return p_outcome * (1 - p_compevent), (1 - p_outcome) * (1 - p_compevent)
