"""Other-leave buffer: forecast total logged hours and the other-leave share of them, then convert to hours."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vacation_forecasting.sarima import sarima_pag_forecast

# Leave codes outside sick, contingency, vacation, restricted and statutory holiday.
OTHER_LEAVE_CODES = frozenset({"160", "110", "156", "161", "135", "141", "142", "129", "125", "150", "143", "120"})


def monthly_other_leave(rows: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    """Total logged hours, other-leave hours and other-leave percent of total per month (0 where no hours)."""
    total = rows.groupby("month")["hours"].sum().reindex(months, fill_value=0.0)
    other = (
        rows.loc[rows["trc_code"].isin(OTHER_LEAVE_CODES)]
        .groupby("month")["hours"]
        .sum()
        .reindex(months, fill_value=0.0)
    )
    pct = (other / total.where(total > 0)).fillna(0.0) * 100
    return pd.DataFrame({"total_hours": total, "other_leave_hours": other, "other_pct": pct})


def other_leave_buffer(rows: pd.DataFrame, months: pd.DatetimeIndex, future_months: pd.DatetimeIndex) -> pd.DataFrame:
    """Buffer hours per future month: forecast total hours x forecast other-leave percent / 100."""
    history = monthly_other_leave(rows, months)
    steps = len(future_months)
    total_forecast = sarima_pag_forecast(history["total_hours"], steps)
    pct_forecast = sarima_pag_forecast(history["other_pct"], steps)
    return pd.DataFrame(
        {
            "month": future_months,
            "total_hours_forecast": total_forecast,
            "other_leave_pct_forecast": pct_forecast,
            "buffer_hours": total_forecast * pct_forecast / 100,
        }
    )


def other_leave_days_by_month(rows: pd.DataFrame, months: pd.DatetimeIndex, hours_per_day: float) -> pd.Series:
    """Other-leave days per month (hours / hours_per_day), 0 where there is none."""
    hours = rows.loc[rows["trc_code"].isin(OTHER_LEAVE_CODES)].groupby("month")["hours"].sum()
    return (hours / hours_per_day).reindex(pd.DatetimeIndex(months), fill_value=0.0)


def other_leave_share_forecast(history_share: pd.Series, months: pd.DatetimeIndex) -> pd.Series:
    """SARIMA forecast of a monthly percent series for `months`, which must come after the history."""
    months = pd.DatetimeIndex(months)
    first = history_share.index.max() + pd.DateOffset(months=1)
    horizon = pd.date_range(first, months.max(), freq="MS")
    forecast = pd.Series(sarima_pag_forecast(history_share, len(horizon)), index=horizon)
    return forecast.reindex(months)


def fiscal_pct(numerator, denominator, fiscal_year) -> pd.Series:
    """Percent per fiscal year from summed numerator and denominator, not an average of monthly percents."""
    frame = pd.DataFrame(
        {"num": np.asarray(numerator, dtype=float), "den": np.asarray(denominator, dtype=float), "fy": np.asarray(fiscal_year)}
    )
    sums = frame.groupby("fy")[["num", "den"]].sum()
    return sums["num"] / sums["den"].where(sums["den"] > 0) * 100
