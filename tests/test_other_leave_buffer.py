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
