import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.analytics import AnalyticsEngine, FactoryDataStore, safe_div_pct
from core.llm_parser import ShiftCatalog
from schemas import QuerySpec


@pytest.fixture(scope="session")
def store():
    return FactoryDataStore()


@pytest.fixture(scope="session")
def engine(store):
    return AnalyticsEngine(store=store)


@pytest.fixture(scope="session")
def catalog():
    return ShiftCatalog()


def _make_spec(catalog: ShiftCatalog, **kwargs) -> QuerySpec:
    spec = QuerySpec(**kwargs)
    if not spec.active_shift_ids and spec.mode != "unsupported":
        spec.base_shift_ids = catalog.resolve_new_window(spec.period_unit, spec.period_n, spec.shift_type)
        spec.shift_window_map = {i + 1: sid for i, sid in enumerate(spec.base_shift_ids)}
        spec.active_shift_ids = list(spec.base_shift_ids)
        if spec.focus_shift_no is not None:
            sid = spec.shift_window_map.get(spec.focus_shift_no)
            spec.active_shift_ids = [sid] if sid else []
    return spec


def test_tz_scenario_1_lagging_last_5_shifts(engine, catalog):
    """Сценарий 1: отставание от плана + брак за последние 5 смен."""
    spec = _make_spec(
        catalog,
        intent="plan_fact",
        period_unit="shift",
        period_n=5,
        group_by=["shift", "workshop"],
        rank_by="plan_dev",
        sort_ascending=True,
        only_lagging=True,
    )
    res = engine.execute(spec)
    assert res.has_data
    assert len(res.table_rows) == 15  # 5 смен * 3 участка

    # Первая строка — Смена 2 (06.12, ночь), Участок А: -28%, брак 16%
    top1 = res.table_rows[0]
    assert "Смена 2" in top1["label"] and "Участок А" in top1["label"]
    assert -28.5 <= top1["plan_dev_pct"] <= -27.5
    assert 15.5 <= top1["defect_rate_pct"] <= 16.5

    # Вторая строка — Смена 4 (07.12, ночь), Участок Б: -23%, брак 13%
    top2 = res.table_rows[1]
    assert "Смена 4" in top2["label"] and "Участок Б" in top2["label"]
    assert -23.5 <= top2["plan_dev_pct"] <= -22.5
    assert 12.5 <= top2["defect_rate_pct"] <= 13.5

    # Атрибуция причинности сработала для обоих лидеров отставания
    assert len(res.top_problems) >= 2
    assert res.top_problems[0].caused_by_downtime is True
    assert res.top_problems[1].caused_by_downtime is True
    assert res.top_problems[0].incident_note is not None
    assert res.kpi_summary["lagging_groups_count"] >= 2
    assert "SELECT" in res.equivalent_sql


def test_tz_scenario_2_hourly_shift3_s102(engine, catalog):
    """Сценарий 2: почасовая динамика в смене 3 на S-102 + cumsum/rolling + простой 45 мин."""
    spec = _make_spec(
        catalog,
        intent="hourly",
        period_unit="shift",
        period_n=5,
        focus_shift_no=3,
        machines=["S-102"],
        group_by=["shift", "machine"],
    )
    res = engine.execute(spec)
    assert res.has_data
    assert len(res.hourly_rows) == 12
    assert -22.5 <= res.kpi_summary["plan_dev_pct"] <= -21.5
    assert 13.5 <= res.kpi_summary["defect_rate_pct"] <= 14.5

    # Проверяем монотонность cumsum и совпадение итога с общим фактом
    cum_facts = [r["cum_fact_qty"] for r in res.hourly_rows]
    assert cum_facts == sorted(cum_facts)
    assert cum_facts[-1] == res.kpi_summary["fact_qty"]

    # Проверяем rolling(3) на 3-м часе
    first3_avg = round(sum(r["fact_qty"] for r in res.hourly_rows[:3]) / 3.0, 1)
    assert res.hourly_rows[2]["rolling_3h_fact"] == first3_avg

    # Проверяем наличие эталонного простоя 14:00-14:45 (45 мин)
    h14 = next(r for r in res.hourly_rows if r["timestamp"].endswith("14:00:00"))
    assert h14["downtime_min"] == 45
    assert any(e["duration_min"] == 45 and "14:00" in e["start_ts"] for e in res.downtime_events)


def test_tz_scenario_3_top3_machines_by_defect_rate(engine, catalog):
    """Сценарий 3: топ-3 станка по доле брака за последние 5 смен."""
    spec = _make_spec(
        catalog,
        intent="defects",
        period_unit="shift",
        period_n=5,
        group_by=["machine"],
        rank_by="defect_rate",
        sort_ascending=False,
        top_n=3,
    )
    res = engine.execute(spec)
    assert res.has_data
    assert len(res.table_rows) == 3
    rates = [r["defect_rate_pct"] for r in res.table_rows]
    assert rates == sorted(rates, reverse=True)


def test_tz_scenario_4_downtimes_over_30_min_and_cross_hour_merge(engine, catalog):
    """Сценарий 4: список простоев > 30 мин + склейка кросс-часового события 14:20-15:05 (45 мин)."""
    spec = _make_spec(
        catalog,
        intent="downtime_events",
        period_unit="day",
        period_n=10,
        min_downtime_min=30,
        rank_by="downtime",
        sort_ascending=False,
    )
    res = engine.execute(spec)
    assert res.has_data
    assert all(e["duration_min"] >= 30 for e in res.downtime_events)
    assert all(r["Длительность, мин"] >= 30 for r in res.table_rows)

    # Проверяем, что кросс-часовой простой 01.12 14:20-15:05 склеился обратно в 45 мин
    cross_hour = [
        e
        for e in res.downtime_events
        if e["machine_id"] == "S-101" and e["start_ts"] == "2026-12-01 14:20:00"
    ]
    assert len(cross_hour) == 1
    assert cross_hour[0]["duration_min"] == 45
    assert cross_hour[0]["end_ts"] == "2026-12-01 15:05:00"


def test_tz_scenario_5_prev_week_and_long_window_and_db_start(engine, catalog):
    """Сценарий 5: сравнение с прошлой неделей (<=7 дн, >7 дн без самопересечения, начало БД)."""
    # 5a. 7 дней -> сдвиг ровно 7 дней
    spec_7d = _make_spec(
        catalog,
        intent="compare",
        period_unit="day",
        period_n=7,
        compare_with="prev_week",
        group_by=["workshop"],
    )
    res_7d = engine.execute(spec_7d)
    assert res_7d.has_data
    assert res_7d.comparison_available is True
    assert res_7d.kpi_summary["comparison_offset_days"] == 7
    assert len(res_7d.comparison_rows) == 3

    # 5b. 10 дней (> 7) -> сдвиг ровно 10 дней (без самопересечения)
    spec_10d = _make_spec(
        catalog,
        intent="compare",
        period_unit="day",
        period_n=10,
        compare_with="prev_week",
        group_by=["workshop"],
    )
    res_10d = engine.execute(spec_10d)
    assert res_10d.comparison_available is True
    assert res_10d.kpi_summary["comparison_offset_days"] == 10

    # 5c. Самые первые 7 дней базы (shift_id 1..14) -> нет предыдущего периода, НЕ нули
    spec_early = QuerySpec(
        intent="compare",
        period_unit="day",
        period_n=7,
        compare_with="prev_week",
        group_by=["workshop"],
        base_shift_ids=list(range(1, 15)),
        active_shift_ids=list(range(1, 15)),
        shift_window_map={i + 1: i + 1 for i in range(14)},
    )
    res_early = engine.execute(spec_early)
    assert res_early.has_data
    assert res_early.comparison_available is False
    assert "отсутствуют" in res_early.fallback_report_md.lower()


def test_edge_cases_zero_denominator_and_empty_and_unsupported(engine):
    """Краевые случаи: нулевой знаменатель -> None, пустая выборка, unsupported, defect_reason."""
    # plan=0 и fact+defect=0 -> строго None, а не 0
    assert safe_div_pct(0, 0) is None
    assert safe_div_pct(10, 0) is None
    assert safe_div_pct(0, 100) == 0.0

    # Пустая выборка (недостижимый порог простоя)
    spec_empty = QuerySpec(
        intent="downtime_events",
        base_shift_ids=[116, 117, 118, 119, 120],
        active_shift_ids=[116, 117, 118, 119, 120],
        min_downtime_min=500,
    )
    res_empty = engine.execute(spec_empty)
    assert res_empty.has_data is False
    assert res_empty.error_message is not None

    # Unsupported
    spec_unsup = QuerySpec(mode="unsupported", unsupported_reason="Станок S-999 не найден")
    res_unsup = engine.execute(spec_unsup)
    assert res_unsup.has_data is False
    assert "S-999" in (res_unsup.error_message or "")

    # Разбивка брака по причинам: сумма долей ≈ 100%
    spec_reasons = QuerySpec(
        intent="defects",
        group_by=["defect_reason"],
        base_shift_ids=list(range(101, 121)),
        active_shift_ids=list(range(101, 121)),
    )
    res_reasons = engine.execute(spec_reasons)
    assert res_reasons.has_data
    total_share = sum(r["defect_share_pct"] for r in res_reasons.table_rows)
    assert 99.5 <= total_share <= 100.5


def test_json_serialization_no_nan_or_numpy(engine, catalog):
    """Гарантия отсутствия NaN и numpy-типов во всём AnalyticsResult."""
    spec = _make_spec(catalog, intent="plan_fact", period_unit="shift", period_n=5)
    res = engine.execute(spec)
    raw_json = res.model_dump_json()
    assert "NaN" not in raw_json
    parsed = json.loads(raw_json)
    assert isinstance(parsed["kpi_summary"]["fact_qty"], int)
    assert len(parsed["allowed_numbers"]) > 0
