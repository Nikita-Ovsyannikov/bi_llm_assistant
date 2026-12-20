import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ENABLE_LLM_CACHE, LLM_MODEL, OLLAMA_HOST
from core.analytics import AnalyticsEngine, FactoryDataStore
from core.llm_parser import ShiftCatalog, parse_query, warmup_model
from core.llm_reporter import generate_validated_report, validate_report_numbers
from core.visuals import build_charts
from schemas import QuerySpec


# ==========================================
# Быстрые юнит-тесты валидатора чисел (для pytest)
# ==========================================
def test_validator_accepts_russian_dash_and_exact_numbers():
    allowed = [32124.0, 35400.0, 3276.0, -28.0, 28.0, 16.0, 310.0]
    text = (
        "В смене 2 на участке А выпуск - 32 124 шт., недовыполнение составило 3276 шт. "
        "Отклонение -28.0%, доля брака 16.0% из-за простоев на 310 мин на станке S-102."
    )
    res = validate_report_numbers(text, allowed)
    assert res.is_valid is True, f"Ложное срабатывание: {res.bad_numbers}"


def test_validator_rejects_hallucinated_number_and_wrong_sign():
    allowed = [-28.0, 28.0, 16.0]
    res_halluc = validate_report_numbers("Доля брака выросла до 42.5% на участке А.", allowed)
    assert res_halluc.is_valid is False
    assert "42.5" in res_halluc.bad_numbers

    res_sign = validate_report_numbers("Выпуск вырос на +28.0% по сравнению с планом.", [-28.0, 16.0])
    assert res_sign.is_valid is False
    assert "+28.0" in res_sign.bad_numbers


# ==========================================
# Полный сквозной E2E-прогон (16 запросов)
# ==========================================
E2E_SCENARIOS = [
    # (reset_context, query, expect_has_data, expect_mode)
    (
        True,
        "Покажи, где выпуск сильно отстаёт от плана и какой там процент брака за последние 5 смен",
        True,
        "new",
    ),
    (False, "Покажи только ночные смены", True, "refine"),
    (False, "А теперь только по участку А", True, "refine"),
    (False, "Выведи топ-3 станка по доле брака", True, "refine"),
    (True, "Покажи почасовую динамику выпуска в смене 3 на станке S-102", True, "new"),
    (True, "Покажи простои длиннее 30 минут с причиной за последние 5 смен", True, "new"),
    (True, "Сравни выпуск за последние 7 дней с прошлой неделей", True, "new"),
    (True, "Сравни дневные и ночные смены за последние 14 дней", True, "new"),
    (True, "Разбивка брака по причинам за 2 недели", True, "new"),
    (True, "Какая загрузка оборудования за последнюю неделю?", True, "new"),
    (True, "Покажи активные заказы и выполнение плана за 5 смен", True, "new"),
    (True, "Покажи выпуск по дням за последние 10 дней на участке Б", True, "new"),
    (True, "Что было на станке 201 прошлой ночью?", True, "new"),
    # Граничные и отказные сценарии
    (True, "Покажи простои длиннее 500 минут за 5 смен", False, "new"),
    (True, "Покажи брак на станке S-999 за 5 смен", False, "unsupported"),
    (True, "Добрый день, расскажи простой рецепт борща", False, "unsupported"),
]


def run_e2e(model: str) -> None:
    store = FactoryDataStore()
    engine = AnalyticsEngine(store=store)
    catalog = ShiftCatalog()

    print(f"Host: {OLLAMA_HOST} | Model: {model} | Cache: {'ON' if ENABLE_LLM_CACHE else 'OFF'}")
    warm = warmup_model(model)
    print(f"Прогрев модели: {warm:.0f} мс\n")

    prev_spec: QuerySpec | None = None
    parser_ms_list: list[float] = []
    engine_ms_list: list[float] = []
    reporter_ms_list: list[float] = []
    llm_report_ok = 0
    llm_report_fallback = 0
    errors: list[str] = []

    for idx, (reset_ctx, query, exp_data, exp_mode) in enumerate(E2E_SCENARIOS, start=1):
        if reset_ctx:
            prev_spec = None

        spec, _, p_timing = parse_query(query, prev_spec=prev_spec, catalog=catalog, model=model)
        if not p_timing.skipped_llm:
            parser_ms_list.append(p_timing.total_ms)

        t_eng = time.perf_counter()
        res = engine.execute(spec)
        figs = build_charts(res) if res.has_data else []
        eng_ms = (time.perf_counter() - t_eng) * 1000
        engine_ms_list.append(eng_ms)

        if spec.mode != "unsupported":
            prev_spec = spec

        rep_info = "n/a"
        if res.has_data:
            report_md, val = generate_validated_report(res, model=model)
            reporter_ms_list.append(val.duration_ms)
            if val.used_fallback:
                llm_report_fallback += 1
                rep_info = f"FALLBACK ({val.fallback_reason}) {val.duration_ms:.0f}ms"
            else:
                llm_report_ok += 1
                rep_info = f"LLM OK {val.duration_ms:.0f}ms"
            if not report_md.strip():
                errors.append(f"#{idx} пустой текст отчёта")

        ok_mode = spec.mode == exp_mode
        ok_data = res.has_data == exp_data
        ok_charts = (len(figs) >= 1) if exp_data else True
        status = "PASS" if (ok_mode and ok_data and ok_charts) else "FAIL"
        if status == "FAIL":
            errors.append(
                f"#{idx} '{query}' -> mode={spec.mode} (exp {exp_mode}), "
                f"has_data={res.has_data} (exp {exp_data}), charts={len(figs)}"
            )

        print(
            f"[{status}] #{idx:02d} | parser={p_timing.total_ms:5.0f}ms | "
            f"engine+viz={eng_ms:4.0f}ms | report={rep_info:<38} | {query[:52]}"
        )

    print("\n" + "=" * 76)
    print(f"E2E ИТОГ: {len(E2E_SCENARIOS) - len(errors)}/{len(E2E_SCENARIOS)} пройдено")
    if parser_ms_list:
        print(
            f"Parser (до таблицы/графиков): avg={np.mean(parser_ms_list):.0f} мс | p95={np.percentile(parser_ms_list, 95):.0f} мс"
        )
    if engine_ms_list:
        print(
            f"Analytics + Plotly:           avg={np.mean(engine_ms_list):.0f} мс | p95={np.percentile(engine_ms_list, 95):.0f} мс"
        )
    if reporter_ms_list:
        print(
            f"Reporter (стрим выводов):     avg={np.mean(reporter_ms_list):.0f} мс | p95={np.percentile(reporter_ms_list, 95):.0f} мс"
        )
        print(f"Валидатор чисел:              LLM OK = {llm_report_ok} | Fallback = {llm_report_fallback}")
    if errors:
        print("\nОШИБКИ:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=LLM_MODEL)
    run_e2e(p.parse_args().model)
