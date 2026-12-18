import polars as pl

from ..helpers._excused import _excused_cols, _excused_followup_col


def _followup_excuses(self):
    """
    Columns excusing a switch away from a level from its ``excused_followup``
    on, or wherever the level's ``excused_colnames`` column excuses it.
    """
    out = []
    for i, level in enumerate(self.treatment_level):
        fup = self.excused_followup[i] if i < len(self.excused_followup) else None
        if fup is None:
            continue
        excuse = pl.col("followup") >= fup
        col = self.excused_colnames[i]
        if col is not None:
            excuse = excuse | (pl.col(col) == 1).fill_null(False)
        out.append(excuse.cast(pl.Int8).alias(_excused_followup_col(level)))
    return out


def _dynamic(self):
    """
    Handles special cases for the data from the _mapper -> _binder pipeline
    """
    if self.method == "dose-response":
        DT = self.DT.with_columns(
            pl.col(self.treatment_col)
            .cum_sum()
            .over([self.id_col, "trial"])
            .alias("dose")
        ).with_columns([(pl.col("dose") ** 2).alias(f"dose{self.indicator_squared}")])
        self.DT = DT

    elif self.method == "censoring":
        DT = self.DT.sort([self.id_col, "trial", "followup"]).with_columns(
            pl.col(self.treatment_col)
            .shift(1)
            .over([self.id_col, "trial"])
            .alias("tx_lag")
        )

        switch = (
            pl.when(pl.col("followup") == 0)
            .then(pl.lit(False))
            .otherwise(pl.col("tx_lag") != pl.col(self.treatment_col))
        )
        is_excused = pl.lit(False)
        if self.excused:
            DT = DT.with_columns(_followup_excuses(self))
            conditions = []
            for val, colname in zip(self.treatment_level, _excused_cols(self)):
                if colname is not None:
                    # Column i excuses a switch away from level i, as in the weight models
                    conditions.append(
                        (pl.col(colname) == 1) & (pl.col("tx_lag") == val)
                    )

            if conditions:
                excused = pl.any_horizontal(conditions)
                is_excused = switch & excused

        DT = DT.with_columns(
            [switch.alias("switch"), is_excused.alias("isExcused")]
        ).sort([self.id_col, "trial", "followup"])

        if self.excused:
            excused_cumsum = (
                pl.col("isExcused").cast(pl.Int8).cum_sum().over([self.id_col, "trial"])
            )
            DT = DT.with_columns(
                pl.when(excused_cumsum > 0)
                .then(pl.lit(False))
                .otherwise(pl.col("switch"))
                .alias("switch")
            )

        DT = DT.filter(
            (pl.col("switch").cum_max().shift(1, fill_value=False)).over(
                [self.id_col, "trial"]
            )
            == 0
        ).with_columns(pl.col("switch").cast(pl.Int8).alias("switch"))

        self.DT = DT.drop(["tx_lag"])
