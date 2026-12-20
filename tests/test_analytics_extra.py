import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.analytics import AnalyticsEngine, FactoryDataStore
from core.llm_parser import ShiftCatalog
from schemas import QuerySpec


@pytest.fixture(scope="session")
def engine():
    return AnalyticsEngine(store=FactoryDataStore())


@pytest.fixture(scope="session")
def catalog():
    return ShiftCatalog()


def test_order_status_partition_active_plus_completed_equals_all(engine, catalog):
    """Сумма факта по active и completed заказам должна в точности равняться all."""
    base = catalog.resolve_new_window("shift", 5, "all")
    wmap = {i + 1: sid for i, sid in enumerate(base)}

    res_all = engine.execute(
        QuerySpec(base_shift_ids=base, active_shift_ids=base, shift_window_map=wmap, order_status="all")
    )
    res_act = engine.execute(
        QuerySpec(base_shift_ids=base, active_shift_ids=base, shift_window_map=wmap, order_status="active")
    )
    res_cmp = engine.execute(
        QuerySpec(base_shift_ids=base, active_shift_ids=base, shift_window_map=wmap, order_status="completed")
    )

    assert res_all.has_data and res_act.has_data and res_cmp.has_data
    assert (
        res_act.kpi_summary["fact_qty"] + res_cmp.kpi_summary["fact_qty"] == res_all.kpi_summary["fact_qty"]
    )
    assert (
        res_act.kpi_summary["plan_qty"] + res_cmp.kpi_summary["plan_qty"] == res_all.kpi_summary["plan_qty"]
    )
    assert (
        res_act.kpi_summary["downtime_min"] + res_cmp.kpi_summary["downtime_min"]
        == res_all.kpi_summary["downtime_min"]
    )


def test_compare_day_vs_night_shift_types(engine, catalog):
    """Сравнение дневных и ночных смен за 14 дней."""
    base = catalog.resolve_new_window("day", 14, "all")
    spec = QuerySpec(
        intent="compare",
        compare_with="shift_types",
        group_by=["shift_type"],
        base_shift_ids=base,
        active_shift_ids=base,
    )
    res = engine.execute(spec)
    assert res.has_data
    assert len(res.table_rows) == 2
    labels = {r["label"] for r in res.table_rows}
    assert labels == {"Дневные смены", "Ночные смены"}


def test_cross_shift_downtime_split_integrity(engine, catalog):
    """
    Кросс-сменный простой 03.12 19:40–20:25 (45 мин) на S-201:
    - в общем окне склеивается в 45 мин;
    - в дневных сменах даёт ровно 20 мин (19:40–20:00);
    - в ночных сменах даёт ровно 25 мин (20:00–20:25).
    """
    all_10d = catalog.resolve_new_window("day", 10, "all")
    day_10d = catalog.filter_within_window(all_10d, "day")
    night_10d = catalog.filter_within_window(all_10d, "night")

    def _find_event(shift_ids):
        spec = QuerySpec(
            intent="downtime_events",
            machines=["S-201"],
            base_shift_ids=shift_ids,
            active_shift_ids=shift_ids,
        )
        res = engine.execute(spec)
        return [
            e
            for e in res.downtime_events
            if e["start_ts"].startswith("2026-12-03 19:40") or e["start_ts"].startswith("2026-12-03 20:00")
        ]

    ev_all = _find_event(all_10d)
    ev_day = _find_event(day_10d)
    ev_night = _find_event(night_10d)

    assert any(e["duration_min"] == 45 for e in ev_all)
    assert any(e["duration_min"] == 20 for e in ev_day)
    assert any(e["duration_min"] == 25 for e in ev_night)


def test_focus_shift_out_of_window_returns_graceful_empty(engine):
    """Если попросили «в смене 99» при окне из 5 смен — аккуратное has_data=False без падения."""
    spec = QuerySpec(
        intent="hourly",
        base_shift_ids=[116, 117, 118, 119, 120],
        active_shift_ids=[],
        shift_window_map={1: 116, 2: 117, 3: 118, 4: 119, 5: 120},
        focus_shift_no=99,
    )
    res = engine.execute(spec)
    assert res.has_data is False
    assert res.error_message is not None


def test_zero_production_machine_has_none_defect_rate(engine):
    """Полностью простоявший станок (fact=0, defect=0) обязан иметь defect_rate_pct=None, а не 0%."""
    fake_prod = pd.DataFrame(
        [
            {
                "id": 1,
                "shift_id": 120,
                "machine_id": "S-102",
                "workshop": "Участок А",
                "line": "Линия А",
                "work_date": "2026-12-08",
                "shift_type": "day",
                "plan_qty": 100,
                "fact_qty": 0,
                "defect_qty": 0,
                "defect_reason": "none",
                "run_minutes": 0,
            }
        ]
    )
    fake_dt = pd.DataFrame(
        columns=[
            "shift_id",
            "machine_id",
            "workshop",
            "line",
            "work_date",
            "shift_type",
            "duration_min",
            "loss_qty",
        ]
    )
    agg = engine._group_metrics(fake_prod, fake_dt, ["machine"], {120: "Смена 5 (08.12, день)"})
    assert len(agg) == 1
    assert pd.isna(agg.iloc[0]["defect_rate_pct"]) or agg.iloc[0]["defect_rate_pct"] is None
    assert agg.iloc[0]["plan_dev_pct"] == -100.0
    assert agg.iloc[0]["utilization_pct"] == 0.0
