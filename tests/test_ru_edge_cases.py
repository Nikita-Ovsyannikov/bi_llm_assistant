import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.llm_parser import ShiftCatalog, parse_query
from core.pre_parser import pre_parse


@pytest.mark.parametrize(
    "query",
    [
        "",
        "     ",
        "??? !!! ...",
        "🔥🔥🔥",
        "Добрый день, как дела?",
        "Привет!",
        "Спокойной ночи",
        "Подскажи простой способ выучить Python",
        "Дай простой рецепт шарлотки",
        "Расскажи интересный факт о планетах",
        "Какие планы на выходные?",
        "Как зарегистрировать брак в ЗАГСе?",
        "Сравни iPhone и Samsung",
        "Какая погода была вчера?",
        "Поздравь с днём рождения",
    ],
)
def test_homonyms_greetings_and_garbage_blocked_without_llm(query):
    """Все омонимы, приветствия и пустой ввод обязаны отбиваться ДО вызова Ollama."""
    spec, _, timing = parse_query(query, prev_spec=None, catalog=ShiftCatalog())
    assert spec.mode == "unsupported", f"Пропущен оффтоп: {query!r}"
    assert timing.skipped_llm is True


def test_polite_greeting_does_not_break_valid_query_or_force_day_shift():
    """«Добрый день, покажи брак за 5 смен» — валидный запрос и НЕ фильтр «дневные смены»."""
    res = pre_parse("Добрый день, покажи брак за последние 5 смен")
    assert res.blocked_reason is None
    assert res.has_domain_signal is True
    assert res.shift_type is None
    assert res.period_unit == "shift"
    assert res.period_n == 5
    assert "defect_rate" in res.metrics


@pytest.mark.parametrize(
    "query, attr, expected",
    [
        ("Покажи отставание за последние пять смен", "period_n", 5),
        ("Выведи топ три станка по браку", "top_n", 3),
        ("Покажи простои длиннее получаса", "min_downtime_min", 30),
        ("Простои больше часа на участке А", "min_downtime_min", 60),
        ("Простои от сорока пяти минут", "min_downtime_min", 45),
        ("Что было в третьей смене на с-102?", "focus_shift_no", 3),
        ("Сводка по выпуску за пару дней", "period_n", 2),
        ("Сводка за две недели по участку Б", "period_n", 2),
        ("Покажи брак за сегодня", "period_unit", "day"),
        ("ПОКАЖИ БРАК НА СТАНКЕ S-102 ЗА 5 СМЕН!", "machines", ["S-102"]),
    ],
)
def test_russian_numerals_time_words_and_caps(query, attr, expected):
    res = pre_parse(query)
    assert res.blocked_reason is None
    assert res.has_domain_signal is True
    assert getattr(res, attr) == expected


def test_extreme_numbers_clamped_safely():
    """Экстремальные числа зажимаются в допустимые пределы, а не ломают схему."""
    r1 = pre_parse("Выпуск за последние 500 смен")
    assert r1.period_unit == "shift" and r1.period_n == 60

    r2 = pre_parse("Выпуск за 0 смен")
    assert r2.period_unit == "shift" and r2.period_n == 1

    r3 = pre_parse("Топ-0 станков по браку")
    assert r3.top_n == 1

    r4 = pre_parse("Топ-99 станков по браку")
    assert r4.top_n == 20

    r5 = pre_parse("Простои больше 0 минут")
    assert r5.min_downtime_min == 1


def test_short_period_followup_allowed_when_context_exists():
    """Короткое «А за вчера?» без контекста отбивается, а с контекстом имеет followup-сигнал."""
    res = pre_parse("А за вчера?")
    assert res.has_domain_signal is False
    assert res.has_followup_signal is True
    assert res.period_unit == "yesterday"

    # Без контекста — отказ до LLM
    spec_cold, _, timing = parse_query("А за вчера?", prev_spec=None, catalog=ShiftCatalog())
    assert spec_cold.mode == "unsupported"
    assert timing.skipped_llm is True
