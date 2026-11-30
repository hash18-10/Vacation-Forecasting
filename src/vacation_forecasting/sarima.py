"""SARIMA on the PAG monthly vacation-hours series, with allocation to employees.

The model is fitted on PAG totals only. Each employee's share of a forecast month is their vacation hours in the
trailing 12 months, so the employee rows sum to the PAG forecast.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from vacation_forecasting.employee_features import KEY, add_employee_features

SARIMA_MODEL = "sarima"
_SPECS = {
    "arima": {"order": (1, 0, 1), "seasonal_order": (0, 0, 0, 0), "trend": "c"},
    "sarima": {"order": (0, 0, 0), "seasonal_order": (0, 1, 1, 12), "trend": "n"},
}
_MIN_MONTHS = {"arima": 12, "sarima": 24}


def sarima_pag_forecast(train: pd.Series, steps: int) -> np.ndarray:
    """Fit the configured SARIMA spec on `train` and forecast `steps` months, floored at 0. Falls back to ARIMA on short series."""
    name = SARIMA_MODEL if len(train) >= _MIN_MONTHS[SARIMA_MODEL] else "arima"
    spec = _SPECS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(
            train.to_numpy(dtype=float),
            order=spec["order"],
            seasonal_order=spec["seasonal_order"],
            trend=spec["trend"],
        ).fit(disp=False)
    return np.clip(np.asarray(fit.forecast(steps=steps), dtype=float), 0.0, None)


def sarima_headcount_forecast(
    vacation_hours: pd.Series, employees: pd.Series, future_headcount: pd.Series, scale: float = 1.0
) -> np.ndarray:
    """SARIMA on vacation hours per employee, multiplied by the future headcount and `scale`."""
    counts = employees.reindex(vacation_hours.index).to_numpy(dtype=float)
    rate = np.where(counts > 0, vacation_hours.to_numpy(dtype=float) / np.where(counts > 0, counts, 1.0), 0.0)
    per_employee = sarima_pag_forecast(pd.Series(rate, index=vacation_hours.index), len(future_headcount))
    return per_employee * future_headcount.to_numpy(dtype=float) * scale


def headcount_scale(vacation_hours: pd.Series, employees: pd.Series, horizon: int = 12, origins: int = 12) -> float:
    """Actual / forecast ratio over rolling holdouts, correcting the bias of headcount-scaled forecasts."""
    n = len(vacation_hours)
    actual_total = 0.0
    forecast_total = 0.0
    for start in range(max(n - horizon - origins + 1, 1), n - horizon + 1):
        train = vacation_hours.iloc[:start]
        train_counts = employees.iloc[:start]
        test = vacation_hours.iloc[start : start + horizon]
        held = pd.Series(float(train_counts.iloc[-1]), index=test.index)
        forecast = sarima_headcount_forecast(train, train_counts, held)
        actual_total += float(test.sum())
        forecast_total += float(forecast.sum())
    if forecast_total <= 0.0:
        return 1.0
    return actual_total / forecast_total


def sarima_future(future_frame: pd.DataFrame, pag_forecast: pd.Series) -> pd.DataFrame:
    """Split each month's PAG forecast across employees by trailing-12-month vacation hours.

    Months with no trailing vacation hours are split equally across the employees active in that month.
    Returns the same columns as `seasonal_naive_future`.
    """
    feats = add_employee_features(future_frame)
    employees = feats.loc[
        feats["is_future"],
        KEY + ["location", "vacation_same_month_last_year", "vacation_prev12_sum"],
    ].copy()
    weight = employees["vacation_prev12_sum"].fillna(0.0).clip(lower=0.0)
    month_total = weight.groupby(employees["month"]).transform("sum")
    month_count = employees.groupby("month")["member_id"].transform("count")
    share = (weight / month_total.replace(0.0, np.nan)).fillna(1.0 / month_count)
    employees["forecast"] = share * employees["month"].map(pag_forecast).fillna(0.0)
    return employees[KEY + ["location", "forecast", "vacation_same_month_last_year", "vacation_prev12_sum"]].reset_index(
        drop=True
    )
