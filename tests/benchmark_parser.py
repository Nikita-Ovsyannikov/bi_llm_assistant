import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OLLAMA_HOST
from core.llm_parser import ShiftCatalog, parse_query, warmup_model
from schemas import QuerySpec

# 35 тестовых фраз:
# - 25 одиночных (5 сценариев ТЗ, падежи, опечатки, лат/кир, S-999, unsupported)
# - 2 многошаговые цепочки (10 фраз суммарно: new -> refine x3 -> new)
SINGLE_CASES = [
    # --- 5 базовых сценариев из ТЗ ---
    (
        "Покажи, где выпуск сильно отстаёт от плана и какой там процент брака за последние 5 смен",
        {"mode": "new", "intent": "plan_fact", "period_unit": "shift", "period_n": 5, "only_lagging": True},
    ),
    (
        "Покажи почасовую динамику выпуска в смене 3 на станке S-102",
        {"mode": "new", "intent": "hourly", "machines": ["S-102"], "focus_shift_no": 3},
    ),
    (
        "Выведи топ-3 станка по доле брака за последние 5 смен",
        {"mode": "new", "intent": "defects", "top_n": 3, "rank_by": "defect_rate", "group_by": ["machine"]},
    ),
    (
        "Покажи простои длиннее 30 минут с причиной за последние 5 смен",
        {"mode": "new", "intent": "downtime_events", "min_downtime_min": 30},
    ),
    (
        "Сравни выпуск за последние 7 дней с прошлой неделей",
        {
            "mode": "new",
            "intent": "compare",
            "compare_with": "prev_week",
            "period_unit": "day",
            "period_n": 7,
        },
    ),
    # --- Сущности, падежи, опечатки, латиница/кириллица ---
    (
        "Какая загрузка оборудования за последнюю неделю?",
        {"mode": "new", "intent": "utilization", "period_unit": "week", "period_n": 1},
    ),
    (
        "Статистика по станку с-102 за вчера",
        {"mode": "new", "machines": ["S-102"], "period_unit": "yesterday"},
    ),
    (
        "Что было на станке 201 прошлой ночью?",
        {"mode": "new", "machines": ["S-201"], "period_unit": "last_night", "shift_type": "night"},
    ),
    (
        "Покажи план и факт по участку A за последние 10 смен",
        {"mode": "new", "intent": "plan_fact", "workshops": ["Участок А"], "period_n": 10},
    ),
    (
        "Какой брак на линии A и линии Б за 3 дня?",
        {
            "mode": "new",
            "intent": "defects",
            "lines": ["Линия А", "Линия Б"],
            "period_unit": "day",
            "period_n": 3,
        },
    ),
    (
        "Отставание по участкам А и Б за 5 смен",
        {"mode": "new", "intent": "plan_fact", "workshops": ["Участок А", "Участок Б"], "period_n": 5},
    ),
    (
        "Покажи активные заказы и выполнение плана за неделю",
        {"mode": "new", "order_status": "active", "period_unit": "week"},
    ),
    (
        "Сводка по завершённым заказам за месяц",
        {"mode": "new", "order_status": "completed", "period_unit": "month"},
    ),
    (
        "Разбивка брака по причинам за 2 недели",
        {
            "mode": "new",
            "intent": "defects",
            "group_by": ["defect_reason"],
            "period_unit": "week",
            "period_n": 2,
        },
    ),
    (
        "Сравни дневные и ночные смены за последние 14 дней",
        {"mode": "new", "intent": "compare", "compare_with": "shift_types", "group_by": ["shift_type"]},
    ),
    (
        "Покажи выпуск по дням за последние 10 дней на участке Б",
        {"mode": "new", "workshops": ["Участок Б"], "group_by": ["day"], "period_n": 10},
    ),
    (
        "Последние 5 ночных смен: где самый большой брак?",
        {"mode": "new", "shift_type": "night", "period_unit": "shift", "period_n": 5, "active_len": 5},
    ),
    (
        "Выпуск по часам за вчера на линии А",
        {"mode": "new", "intent": "hourly", "lines": ["Линия А"], "period_unit": "yesterday"},
    ),
    (
        "Простои больше 40 мин на участке В за месяц",
        {"mode": "new", "intent": "downtime_events", "min_downtime_min": 40, "workshops": ["Участок В"]},
    ),
    (
        "Топ 2 станка по загрузке за 7 дней",
        {"mode": "new", "intent": "utilization", "top_n": 2, "period_n": 7},
    ),
    (
        "Динамика работы агрегата 301 за последние 3 смены",
        {"mode": "new", "machines": ["S-301"], "period_n": 3},
    ),
    # --- Отказы: несуществующий станок и нерелевантные вопросы ---
    ("Покажи брак на станке S-999 за 5 смен", {"mode": "unsupported"}),
    ("Что там с агрегатом 777 вчера?", {"mode": "unsupported"}),
    ("Какая погода завтра в Нижнем Новгороде?", {"mode": "unsupported"}),
    ("Напиши рецепт борща на 4 порции", {"mode": "unsupported"}),
]

# Цепочка 1 (5 шагов): new -> refine x3 -> new (проверка заморозки окна!)
CHAIN_1 = [
    (
        "Покажи, где выпуск отстаёт от плана и процент брака за последние 5 смен",
        {"mode": "new", "intent": "plan_fact", "active_len": 5, "base_len": 5},
    ),
    ("Покажи только ночные смены", {"mode": "refine", "shift_type": "night", "base_len": 5, "active_len": 2}),
    (
        "А теперь только по участку А",
        {"mode": "refine", "shift_type": "night", "workshops": ["Участок А"], "base_len": 5, "active_len": 2},
    ),
    (
        "Выведи топ-3 станка по доле брака",
        {"mode": "refine", "intent": "defects", "top_n": 3, "rank_by": "defect_rate"},
    ),
    (
        "Покажи загрузку всех станков за последнюю неделю",
        {"mode": "new", "intent": "utilization", "period_unit": "week", "machines": [], "workshops": []},
    ),
]

# Цепочка 2 (5 шагов): new -> refine x3 -> new
CHAIN_2 = [
    (
        "Сводка по выпуску за последние 6 смен",
        {"mode": "new", "intent": "plan_fact", "base_len": 6, "active_len": 6},
    ),
    (
        "Сравни с прошлой неделей",
        {"mode": "refine", "intent": "compare", "compare_with": "prev_week", "base_len": 6},
    ),
    (
        "Покажи простои длиннее 30 минут с причиной",
        {"mode": "refine", "intent": "downtime_events", "min_downtime_min": 30, "base_len": 6},
    ),
    ("Покажи только станок S-102", {"mode": "refine", "machines": ["S-102"], "base_len": 6}),
    (
        "Какой брак был вчера по активным заказам?",
        {
            "mode": "new",
            "intent": "defects",
            "period_unit": "yesterday",
            "order_status": "active",
            "machines": [],
        },
    ),
]


def check_expectations(spec: QuerySpec, expected: dict) -> list[str]:
    errors: list[str] = []
    for key, exp_val in expected.items():
        if key == "active_len":
            if len(spec.active_shift_ids) != exp_val:
                errors.append(f"active_len: got {len(spec.active_shift_ids)}, exp {exp_val}")
        elif key == "base_len":
            if len(spec.base_shift_ids) != exp_val:
                errors.append(f"base_len: got {len(spec.base_shift_ids)}, exp {exp_val}")
        else:
            actual = getattr(spec, key)
            if actual != exp_val:
                errors.append(f"{key}: got {actual!r}, exp {exp_val!r}")
    return errors


def run_benchmark(models: list[str]) -> None:
    catalog = ShiftCatalog()
    print(f"Ollama host: {OLLAMA_HOST}")
    print(f"Всего тестовых фраз: {len(SINGLE_CASES) + len(CHAIN_1) + len(CHAIN_2)}\n")

    summary_rows = []

    for model in models:
        print("=" * 72)
        print(f"МОДЕЛЬ: {model}")
        print("=" * 72)
        try:
            warm_ms = warmup_model(model)
            print(f"Прогрев модели: {warm_ms:.0f} мс")
        except Exception as e:
            print(f"[ОШИБКА] Не удалось запустить модель {model}: {e}\n")
            continue

        total = 0
        passed = 0
        latencies_ms: list[float] = []
        failures: list[str] = []

        # 1. Одиночные фразы
        for query, exp in SINGLE_CASES:
            total += 1
            spec, _, timing = parse_query(query, prev_spec=None, catalog=catalog, model=model)
            if not timing.skipped_llm:
                latencies_ms.append(timing.total_ms)
            errs = check_expectations(spec, exp)
            if not errs:
                passed += 1
            else:
                failures.append(f"[SINGLE] '{query}' -> {'; '.join(errs)}")

        # 2. Цепочки уточнений
        for chain_idx, chain in enumerate((CHAIN_1, CHAIN_2), start=1):
            prev: QuerySpec | None = None
            for step_idx, (query, exp) in enumerate(chain, start=1):
                total += 1
                spec, _, timing = parse_query(query, prev_spec=prev, catalog=catalog, model=model)
                if not timing.skipped_llm:
                    latencies_ms.append(timing.total_ms)
                errs = check_expectations(spec, exp)
                if not errs:
                    passed += 1
                else:
                    failures.append(f"[CHAIN {chain_idx}.{step_idx}] '{query}' -> {'; '.join(errs)}")
                prev = spec

        acc = passed / total * 100.0
        avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
        summary_rows.append((model, passed, total, acc, avg_ms, p95_ms))

        print(f"Точность: {passed}/{total} ({acc:.1f}%) | avg: {avg_ms:.0f} мс | p95: {p95_ms:.0f} мс")
        if failures:
            print("Ошибки:")
            for f in failures:
                print(f"  - {f}")
        print()

    if summary_rows:
        print("=" * 72)
        print("ИТОГОВАЯ ТАБЛИЦА БЕНЧМАРКА")
        print(f"{'Модель':<18} | {'Пройдено':<10} | {'Точность':<9} | {'Avg (мс)':<9} | {'p95 (мс)':<9}")
        print("-" * 72)
        for model, p, t, acc, avg_ms, p95_ms in summary_rows:
            print(f"{model:<18} | {f'{p}/{t}':<10} | {f'{acc:.1f}%':<9} | {avg_ms:<9.0f} | {p95_ms:<9.0f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Бенчмарк парсера BI-системы на 35 фразах.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen2.5:3b", "qwen3:4b", "gemma3:4b"],
        help="Список моделей Ollama для прогона",
    )
    args = parser.parse_args()
    run_benchmark(args.models)
