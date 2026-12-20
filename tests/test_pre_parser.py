import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.llm_parser import ShiftCatalog
from core.pre_parser import pre_parse


@pytest.mark.parametrize(
    "query, expected_machines",
    [
        ("Станок S-102", ["S-102"]),
        ("станок S102", ["S-102"]),
        ("по с-102 за вчера", ["S-102"]),
        ("агрегат 201 и станок № 301", ["S-201", "S-301"]),
        ("С 103 сломался", ["S-103"]),
        ("покажи всех станков загрузку", ["all"]),
        ("все станки за неделю", ["all"]),
    ],
)
def test_machine_normalization(query, expected_machines):
    res = pre_parse(query)
    assert res.invalid_machines == []
    assert res.machines == expected_machines


@pytest.mark.parametrize(
    "query, expected_invalid",
    [
        ("Станок S-999", ["S-999"]),
        ("по с-000 за 5 смен", ["S-000"]),
        ("агрегат 104 и S-102", ["S-104"]),
        ("станок № 555", ["S-555"]),
    ],
)
def test_invalid_machines_caught_before_llm(query, expected_invalid):
    res = pre_parse(query)
    assert res.invalid_machines == expected_invalid


@pytest.mark.parametrize(
    "query, exp_workshops, exp_lines",
    [
        ("участок A", ["Участок А"], None),  # латинская A -> кириллическая А
        ("на уч. Б за вчера", ["Участок Б"], None),
        ("по участкам А и Б", ["Участок А", "Участок Б"], None),
        ("участок A и участок B", ["Участок А", "Участок В"], None),  # лат. B -> кир. В
        ("на линии A и линии Б", None, ["Линия А", "Линия Б"]),
        ("по всем участкам", ["all"], None),
        ("для всех линий", None, ["all"]),
    ],
)
def test_workshops_and_lines_normalization(query, exp_workshops, exp_lines):
    res = pre_parse(query)
    assert res.workshops == exp_workshops
    assert res.lines == exp_lines


def test_numbers_clamping_and_garbage_inputs():
    # Верхний предел длительности простоя — 720 мин (одна смена)
    res_big = pre_parse("простои больше 999 минут")
    assert res_big.min_downtime_min == 720

    # SQL-инъекция и мусор не роняют pre_parser и не находят ложных сущностей
    res_sql = pre_parse("SELECT * FROM production_hourly; DROP TABLE shifts; --")
    assert res_sql.machines is None
    assert res_sql.workshops is None
    assert res_sql.metrics == []
    assert res_sql.has_explicit_entities_or_period is False


def test_shift_catalog_window_freeze_semantics():
    """Проверка ключевого инварианта: refine режет замороженное окно, а new — сдвигает."""
    cat = ShiftCatalog()

    # Последние 5 смен всего (shift_id 116..120: 3 дневных + 2 ночных)
    base_5 = cat.resolve_new_window("shift", 5, "all")
    assert base_5 == [116, 117, 118, 119, 120]

    # Refine «только ночные» внутри этих 5 смен -> строго 2 смены (117, 119)
    refined_nights = cat.filter_within_window(base_5, "night")
    assert refined_nights == [117, 119]

    # Refine «только дневные» внутри этих 5 смен -> строго 3 смены (116, 118, 120)
    refined_days = cat.filter_within_window(base_5, "day")
    assert refined_days == [116, 118, 120]

    # Новый запрос «последние 5 ночных смен» -> ровно 5 ночных смен вглубь базы
    new_5_nights = cat.resolve_new_window("shift", 5, "night")
    assert len(new_5_nights) == 5
    assert new_5_nights == [111, 113, 115, 117, 119]

    # Вчера (07.12: дневная 118 и ночная 119) и прошлая ночь (119)
    assert cat.resolve_new_window("yesterday", 1, "all") == [118, 119]
    assert cat.resolve_new_window("last_night", 1, "night") == [119]
