import numpy as np
import pandas as pd
import pytest

from vacation_forecasting import other_leave_buffer as olb


@pytest.fixture
def rows():
    return pd.DataFrame(
        {
            "month": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-01", "2025-02-01"]),
            "hours": [90.0, 10.0, 900.0, 0.0],
            "trc_code": ["160", "10100", "109", "160"],
        }
    )


def test_monthly_other_leave_percent_uses_total_hours(rows):
    months = pd.DatetimeIndex(["2025-01-01", "2025-02-01"])
    table = olb.monthly_other_leave(rows, months)
    assert table.loc[months[0], "total_hours"] == 1000.0
    assert table.loc[months[0], "other_leave_hours"] == 90.0
    assert table.loc[months[0], "other_pct"] == pytest.approx(9.0)
    assert table.loc[months[1], "other_pct"] == 0.0


def test_buffer_is_total_forecast_times_pct_forecast(rows, monkeypatch):
    months = pd.DatetimeIndex(["2025-01-01", "2025-02-01"])
    future = pd.DatetimeIndex(["2025-03-01", "2025-04-01"])
    answers = iter([np.array([500.0, 600.0]), np.array([2.0, 4.0])])
    monkeypatch.setattr(olb, "sarima_pag_forecast", lambda train, steps: next(answers))

    out = olb.other_leave_buffer(rows, months, future)

    assert out["buffer_hours"].tolist() == pytest.approx([10.0, 24.0])
    assert out["month"].tolist() == list(future)


def test_other_leave_days_ignores_contingency_and_work_codes(rows):
    months = pd.DatetimeIndex(["2025-01-01", "2025-02-01"])
    days = olb.other_leave_days_by_month(rows, months, hours_per_day=9.0)
    assert days.tolist() == pytest.approx([10.0, 0.0])


def test_fiscal_pct_sums_before_dividing():
    pct = olb.fiscal_pct([10.0, 0.0, 5.0], [100.0, 100.0, 50.0], [2025, 2025, 2026])
    assert pct.loc[2025] == pytest.approx(5.0)
    assert pct.loc[2026] == pytest.approx(10.0)
