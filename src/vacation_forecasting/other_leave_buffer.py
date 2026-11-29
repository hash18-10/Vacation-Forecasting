"""Other-leave buffer: forecast total logged hours and the other-leave share of them, then convert to hours."""

from __future__ import annotations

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
