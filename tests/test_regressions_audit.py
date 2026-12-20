import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.analytics import AnalyticsEngine, FactoryDataStore
from core.llm_parser import ShiftCatalog
from core.llm_reporter import _trim_incomplete_tail, build_facts_payload, validate_report_numbers
from core.pre_parser import pre_parse
from schemas import QuerySpec


def test_preposition_v_not_parsed_as_workshop_or_line() -> None:
    assert pre_parse("Покажи брак по участкам в последние 5 смен").workshops is None
    assert pre_parse("Покажи брак по линиям в последние 5 смен").lines is None
    assert pre_parse("Простои с 120 минут").invalid_machines == []
    assert pre_parse("Покажи последние ночные смены").period_unit != "last_night"


def test_compare_defect_reason_prev_week_no_keyerror() -> None:
    eng = AnalyticsEngine(store=FactoryDataStore())
    sids = ShiftCatalog().resolve_new_window("day", 7, "all")
    res = eng.execute(
        QuerySpec(
            intent="defects",
            group_by=["defect_reason"],
            compare_with="prev_week",
            base_shift_ids=sids,
            active_shift_ids=sids,
        )
    )
    assert res.has_data is True


def test_sql_window_functions_and_downtime_orders_join() -> None:
    eng = AnalyticsEngine(store=FactoryDataStore())
    sids = ShiftCatalog().resolve_new_window("shift", 5, "all")
    res_h = eng.execute(
        QuerySpec(intent="hourly", base_shift_ids=sids, active_shift_ids=[sids[2]], machines=["S-102"])
    )
    assert "OVER (PARTITION BY p.shift_id ORDER BY p.timestamp" in res_h.equivalent_sql
    res_d = eng.execute(
        QuerySpec(intent="downtime_events", order_status="active", base_shift_ids=sids, active_shift_ids=sids)
    )
    assert "JOIN orders o" in res_d.equivalent_sql


def test_problem_fact_machine_interval_and_validator_entities() -> None:
    eng = AnalyticsEngine(store=FactoryDataStore())
    sids = ShiftCatalog().resolve_new_window("shift", 5, "all")
    res = eng.execute(
        QuerySpec(
            intent="plan_fact",
            base_shift_ids=sids,
            active_shift_ids=sids,
            shift_window_map={i + 1: x for i, x in enumerate(sids)},
        )
    )
    assert res.top_problems[0].top_machine is not None and res.top_problems[0].top_interval is not None
    assert "question" not in build_facts_payload(res)
    assert validate_report_numbers("Доля брака составила 14.25% по выборке.", [16.0]).is_valid is False
    assert (
        validate_report_numbers(
            "Простой S-301 в 09:40 в смене 4 дал 16.0%.", [16.0], reference_text="S-102 14:00 Смена 2"
        ).is_valid
        is False
    )


def test_healthy_plan_fact_no_false_problems() -> None:
    eng = AnalyticsEngine(store=FactoryDataStore())
    good = pd.DataFrame(
        [
            {
                "label": "Участок А",
                "plan_qty": 1000,
                "fact_qty": 1030,
                "plan_dev_pct": 3.0,
                "defect_rate_pct": 2.0,
                "downtime_min": 0,
                "downtime_loss_qty": 0.0,
            }
        ]
    )
    assert (
        eng._extract_top_problems(
            QuerySpec(intent="plan_fact", group_by=["workshop"]), good, pd.DataFrame(), {}
        )
        == []
    )


from core import llm_parser
from schemas import SpecPatch


def test_focus_shift_clears_on_shift_type_and_period_change(monkeypatch) -> None:
    cat = ShiftCatalog()
    base = cat.resolve_new_window("shift", 5, "all")
    prev = QuerySpec(
        intent="hourly",
        base_shift_ids=base,
        active_shift_ids=[base[2]],
        shift_window_map={i + 1: sid for i, sid in enumerate(base)},
        focus_shift_no=3,
        machines=["S-102"],
    )
    monkeypatch.setattr(
        llm_parser,
        "_call_ollama_patch",
        lambda q, p, model="m": (SpecPatch(mode="refine", shift_type="night"), llm_parser.ParseTiming()),
    )
    s1, _, _ = llm_parser.parse_query("Покажи только ночные смены", prev_spec=prev, catalog=cat)
    assert s1.focus_shift_no is None and len(s1.active_shift_ids) == 2
    monkeypatch.setattr(
        llm_parser,
        "_call_ollama_patch",
        lambda q, p, model="m": (SpecPatch(mode="refine"), llm_parser.ParseTiming()),
    )
    s2, _, _ = llm_parser.parse_query("А за 10 смен", prev_spec=prev, catalog=cat)
    assert s2.focus_shift_no is None and len(s2.active_shift_ids) == 10
    s3, _, _ = llm_parser.parse_query("В смене 3 только ночные", prev_spec=prev, catalog=cat)
    assert s3.focus_shift_no == 3 and s3.active_shift_ids == []


def test_rank_by_resets_and_prosto_adverb_safe(monkeypatch) -> None:
    cat = ShiftCatalog()
    base = cat.resolve_new_window("shift", 5, "all")
    prev = QuerySpec(
        intent="defects", rank_by="defect_rate", top_n=3, base_shift_ids=base, active_shift_ids=base
    )
    monkeypatch.setattr(
        llm_parser,
        "_call_ollama_patch",
        lambda q, p, model="m": (SpecPatch(mode="refine", intent="plan_fact"), llm_parser.ParseTiming()),
    )
    s1, _, _ = llm_parser.parse_query("Покажи выпуск по участкам", prev_spec=prev, catalog=cat)
    assert s1.rank_by == "plan_dev" and s1.sort_ascending is True
    monkeypatch.setattr(
        llm_parser,
        "_call_ollama_patch",
        lambda q, p, model="m": (SpecPatch(mode="new", intent="defects"), llm_parser.ParseTiming()),
    )
    s2, _, _ = llm_parser.parse_query("Просто покажи причины брака", prev_spec=None, catalog=cat)
    assert s2.intent == "defects"


def test_regex_trust_boundary_unsupported_and_ollama_fallback(monkeypatch) -> None:
    cat = ShiftCatalog()
    monkeypatch.setattr(
        llm_parser,
        "_call_ollama_patch",
        lambda q, p, model="m": (
            SpecPatch(
                mode="new", intent="defects", workshops=["Участок А"], focus_shift_no=5, only_lagging=True
            ),
            llm_parser.ParseTiming(),
        ),
    )
    s1, _, _ = llm_parser.parse_query("Покажи брак по участкам", prev_spec=None, catalog=cat)
    assert s1.workshops == [] and s1.focus_shift_no is None and s1.only_lagging is False
    monkeypatch.setattr(
        llm_parser,
        "_call_ollama_patch",
        lambda q, p, model="m": (
            SpecPatch(mode="unsupported", unsupported_reason="offtopic"),
            llm_parser.ParseTiming(),
        ),
    )
    s2, _, _ = llm_parser.parse_query("Какой курс доллара за последние 5 смен?", prev_spec=None, catalog=cat)
    assert s2.mode == "unsupported"

    def _boom(*_a, **_kw):
        raise ConnectionError("Ollama down")

    monkeypatch.setattr(llm_parser, "_call_ollama_patch", _boom)
    s3, _, t3 = llm_parser.parse_query(
        "Покажи простои длиннее 30 минут на станке S-102 за 5 смен", prev_spec=None, catalog=cat
    )
    assert (
        s3.mode == "new"
        and s3.intent == "downtime_events"
        and s3.machines == ["S-102"]
        and s3.min_downtime_min == 30
        and t3.skipped_llm is True
    )


def test_reporter_preposition_s_and_decimal_trim() -> None:
    v_ok = validate_report_numbers(
        "Потери с 120 шт. и с 150 мин, брак 16.0%.", [120.0, 150.0, 16.0], reference_text="S-102 14:00"
    )
    assert v_ok.is_valid is True
    v_bad = validate_report_numbers("Потери с 120 шт. при браке 16.0%.", [16.0], reference_text="S-102 14:00")
    assert v_bad.is_valid is False
    assert _trim_incomplete_tail("Выпуск снизился на участке А в смене 2. Отклонение 12.3").endswith(
        "в смене 2."
    )


def test_downtime_sql_exists_and_lowercase_workshop_and_total_groups() -> None:
    eng = AnalyticsEngine(store=FactoryDataStore())
    sids = ShiftCatalog().resolve_new_window("shift", 5, "all")
    res_d = eng.execute(
        QuerySpec(intent="downtime_events", order_status="active", base_shift_ids=sids, active_shift_ids=sids)
    )
    assert "EXISTS (SELECT 1 FROM production_hourly p JOIN orders o" in res_d.equivalent_sql
    assert pre_parse("Покажи брак по участку а").workshops == ["Участок А"]
    assert pre_parse("Покажи брак по участкам в последние 5 смен").workshops is None
    res_top = eng.execute(QuerySpec(intent="plan_fact", top_n=2, base_shift_ids=sids, active_shift_ids=sids))
    assert res_top.kpi_summary["total_groups_count"] == 15
