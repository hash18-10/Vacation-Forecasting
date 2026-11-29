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

SEASONAL_PERIOD = 12
_ORDER_GRID = ((0, 0), (0, 1), (1, 0), (1, 1))
_SEASONAL_GRID = (0, 1)


def sarima_pag_forecast(train: pd.Series, steps: int) -> np.ndarray:
    """Fit the lowest-AIC non-seasonally-differenced SARIMA on `train` and forecast `steps` months, floored at 0."""
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p, q in _ORDER_GRID:
            for big_p in _SEASONAL_GRID:
                try:
                    fit = SARIMAX(
                        train.to_numpy(dtype=float),
                        order=(p, 0, q),
                        seasonal_order=(big_p, 0, 0, SEASONAL_PERIOD),
                        trend="c",
                    ).fit(disp=False)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                if best is None or fit.aic < best.aic:
                    best = fit
    if best is None:
        raise ValueError("SARIMA could not be fitted to the PAG series")
    return np.clip(np.asarray(best.forecast(steps=steps), dtype=float), 0.0, None)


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
