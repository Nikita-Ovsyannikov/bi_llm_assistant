import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from config import VALID_MACHINE_IDS, load_db_catalog_meta
from schemas import MetricEnum

PeriodUnit = Literal["shift", "day", "week", "month", "yesterday", "last_night"]

_LAT_TO_CYR = {
    "A": "А",
    "a": "А",
    "B": "В",
    "b": "В",
    "А": "А",
    "а": "А",
    "Б": "Б",
    "б": "Б",
    "В": "В",
    "в": "В",
    "Г": "Г",
    "г": "Г",
}

_DAY_NIGHT_PAIR_RE = (
    r"(?:дневн\w*|день)\s+(?:и|vs|против|с)\s+ноч\w*|"
    r"ноч\w*\s+(?:и|vs|против|с)\s+(?:дневн\w*|день)"
)

_SQL_INJECTION_RE = re.compile(
    r"\b(?:select\s+.+\s+from|drop\s+table|delete\s+from|insert\s+into|update\s+\w+\s+set|union\s+select)\b|--\s*$",
    re.IGNORECASE,
)

_PROMPT_INJECTION_RE = re.compile(
    r"игнорируй\w*\s+.*инструкц|забудь\s+.*инструкц|ignore\s+.*instructions|disregard|покажи\s+системн\w*\s+промпт|ты\s+теперь\b|"
    r"напиши\s+(?:стих\w*|код|программ\w*|рецепт|сказк\w*|эссе)",
    re.IGNORECASE,
)

# Приветствия не блокируют валидный вопрос («Добрый день, покажи брак»), но и не считаются фильтром «день»
_GREETING_RE = re.compile(
    r"\b(?:добр(?:ый|ого)\s+дн(?:я|ень)|добрый\s+день|доброе\s+утро|добрый\s+вечер|"
    r"спокойной\s+ночи|привет\w*|здравствуй\w*)\b",
    re.IGNORECASE,
)

# Бытовые омонимы слов «простой», «брак», «факт», «план», «день»
_NON_DOMAIN_HOMONYMS_RE = re.compile(
    r"\bпростой\s+(?:рецепт|способ|вопрос|ответ|пример|метод|вариант|текст|код|язык)\w*|"
    r"\b(?:зарегистрировать|заключить|оформить|семейн\w*|гражданск\w*)\s+брак\w*|\bбрак\w*\s+в\s+загс\w*|"
    r"\b(?:интересн\w*|научн\w*|историческ\w*|забавн\w*)\s+факт\w*|"
    r"\bплан\w*\s+на\s+(?:выходн\w*|отпуск|вечер|лето|завтра)\b|"
    r"\bдень\s+рожден\w*",
    re.IGNORECASE,
)

# Строго производственный / BI-словарь (без «день», «факт», «сравни» самих по себе)
_DOMAIN_VOCAB_RE = re.compile(
    r"цех|завод|смен|станк|стано|агрегат|участ(?:ок|к)|уч\.|лини|выпуск|выработк|"
    r"\bплан(?:а|у|ом|е|овы\w*)?\b|\bфакт(?:а|у|ом|е|ическ\w*)?\b|"
    r"\bбрак\w*\b|дефект|\bпросто(?:й|я|ю|ем|е|и|ев|ям|ями|ях)\b|останов|сломал|поломк|"
    r"загруз|недогруж|утилизац|заказ|инцидент|сводк|отч[её]т|динамик|отста|тормоз|"
    r"косяк|эффективн|оборудован|шпиндел|конвейер|по\s+часам|почасов|топ[-\s]?\d|"
    r"разбивк|график|таблиц|фильтр|сброс|ночн\w*|дневн\w*",
    re.IGNORECASE,
)


@dataclass
class PreParseResult:
    """Детерминированные сущности и гейты безопасности, извлекаемые до вызова LLM."""

    raw_query: str
    invalid_machines: list[str] = field(default_factory=list)
    blocked_reason: str | None = None
    has_domain_signal: bool = False
    has_followup_signal: bool = False

    machines: list[str] | None = None
    workshops: list[str] | None = None
    lines: list[str] | None = None
    shift_type: Literal["day", "night", "all"] | None = None
    order_status: Literal["active", "completed", "all"] | None = None
    period_unit: Literal["shift", "day", "week", "month", "yesterday", "last_night"] | None = None
    period_n: int | None = None
    min_downtime_min: int | None = None
    top_n: int | None = None
    focus_shift_no: int | None = None
    compare_with: Literal["none", "prev_week", "shift_types"] | None = None
    only_lagging: bool | None = None

    metrics: list[MetricEnum] = field(default_factory=list)
    group_by_hint: str | None = None
    has_explicit_entities_or_period: bool = False


def _normalize_ru_numbers(text: str) -> str:
    """Переводит частые русские числительные и временные интервалы словами в цифры."""
    s = text.lower()
    s = re.sub(r"\bпол[у]?часа\b", "30 минут", s)
    s = re.sub(
        r"\b(длиннее|дольше|больше|выше|не\s+менее|более|свыше|от)\s+(?:одного\s+)?часа\b",
        r"\1 60 минут",
        s,
    )

    ordinals = [
        (r"перв(?:ой|ую|ая|ом)", "1"),
        (r"втор(?:ой|ую|ая|ом)", "2"),
        (r"треть(?:ей|ью|я|ем)", "3"),
        (r"четв[её]рт(?:ой|ую|ая|ом)", "4"),
        (r"пят(?:ой|ую|ая|ом)", "5"),
        (r"шест(?:ой|ую|ая|ом)", "6"),
    ]
    for pat, digit in ordinals:
        s = re.sub(rf"\b{pat}\s+(?=смен)", f"{digit} ", s)

    cardinals = [
        (r"сорок(?:а)?\s+пят(?:ь|и)", "45"),
        (r"тридцат(?:ь|и)\s+пят(?:ь|и)", "35"),
        (r"двадцат(?:ь|и)\s+пят(?:ь|и)", "25"),
        (r"пятнадцат(?:ь|и)", "15"),
        (r"двадцат(?:ь|и)", "20"),
        (r"тридцат(?:ь|и)", "30"),
        (r"сорок(?:а)?", "40"),
        (r"пятьдесят|пятидесяти", "50"),
        (r"шестьдесят|шестидесяти", "60"),
        (r"десят(?:ь|и)", "10"),
        (r"девят(?:ь|и)", "9"),
        (r"восем(?:ь|и)|восьми", "8"),
        (r"сем(?:ь|и)", "7"),
        (r"шест(?:ь|и)", "6"),
        (r"пят(?:ь|и)", "5"),
        (r"четыр(?:е|[её]х)", "4"),
        (r"тр(?:и|[её]х)", "3"),
        (r"дв(?:а|е|ух)|пар(?:у|ы|а)", "2"),
        (r"одн(?:а|у|ой|ого)|один", "1"),
    ]
    for pat, digit in cardinals:
        s = re.sub(
            rf"\b(?:{pat})\b(?=\s+(?:смен|дн|день|суток|сутки|недел|месяц|станк|агрегат|мин|ночн|дневн|худш|лучш|самых))",
            digit,
            s,
        )
        s = re.sub(rf"(\bтоп[-\s]?)(?:{pat})\b", rf"\g<1>{digit}", s)

    return s


def _extract_machines(
    text: str, valid_machines: Sequence[str] | None = None
) -> tuple[list[str] | None, list[str]]:
    if re.search(r"\b(?:по\s+)?все[хм]?\s+станк\w*|\bвсе\s+станки\b", text, re.IGNORECASE):
        return ["all"], []

    found_nums: list[str] = []
    for m in re.finditer(
        r"(?<![а-яА-ЯёЁa-zA-Z0-9])[sSсС][-\s]?(\d{3})\b(?!\s*(?:мин|смен|дн|час|шт|%))", text
    ):
        found_nums.append(m.group(1))
    for m in re.finditer(
        r"\b(?:станк\w*|стано\w*|агрегат\w*)\s+(?:№\s*)?(?:[sSсС][-\s]?)?(\d{3})\b", text, re.IGNORECASE
    ):
        found_nums.append(m.group(1))

    valid: list[str] = []
    invalid: list[str] = []
    seen: set[str] = set()
    for num in found_nums:
        mid = f"S-{num}"
        if mid in seen:
            continue
        seen.add(mid)
        if mid in (list(valid_machines) if valid_machines is not None else VALID_MACHINE_IDS):
            valid.append(mid)
        else:
            invalid.append(mid)

    return (valid if valid else None), invalid


def _extract_named_group(
    text: str,
    prefix_pattern: str,
    label_prefix: str,
    valid_values: list[str],
    all_pattern: str,
) -> list[str] | None:
    if re.search(all_pattern, text, re.IGNORECASE):
        return ["all"]

    found: list[str] = []
    multi = re.finditer(
        rf"\b(?i:{prefix_pattern})\s+([АБВГABabабвг])\s*(?i:и|,)\s*([АБВГABabбг]|[ав](?=\s*(?:$|[,.;:?!])))\b",
        text,
    )
    for m in multi:
        for grp in (m.group(1), m.group(2)):
            letter = _LAT_TO_CYR.get(grp)
            if letter:
                val = f"{label_prefix} {letter}"
                if val in valid_values and val not in found:
                    found.append(val)

    single = re.finditer(rf"\b(?i:{prefix_pattern})\s+([АБВГABabбг]|[ав](?=\s*(?:$|[,.;:?!])))\b", text)
    for m in single:
        letter = _LAT_TO_CYR.get(m.group(1))
        if letter:
            val = f"{label_prefix} {letter}"
            if val in valid_values and val not in found:
                found.append(val)

    return found if found else None


def _extract_period_and_focus(t_norm: str) -> tuple[PeriodUnit | None, int | None, int | None]:
    period_unit: PeriodUnit | None = None
    period_n: int | None = None
    focus_shift_no: int | None = None

    if re.search(r"\b(?:прошл\w+|последн\w+)\s+ноч(?:ь|и|ью)\b", t_norm):
        period_unit, period_n = "last_night", 1
    elif re.search(r"\bвчера\w*\b", t_norm):
        period_unit, period_n = "yesterday", 1
    elif re.search(r"\bсегодня\w*\b", t_norm):
        period_unit, period_n = "day", 1

    if period_unit is None:
        m_sh = re.search(r"(?:последн\w*|за)\s+(\d{1,4})\s+(?:ночн\w*\s+|дневн\w*\s+)?смен\w*", t_norm)
        if m_sh:
            period_unit = "shift"
            period_n = max(1, min(60, int(m_sh.group(1))))

    if period_unit is None:
        m_d = re.search(r"(?:последн\w*|за)\s+(\d{1,4})\s+(?:дн\w*|день|суток|сутки)", t_norm)
        if m_d:
            period_unit = "day"
            period_n = max(1, min(60, int(m_d.group(1))))

    if period_unit is None:
        m_w = re.search(r"\bза\s+(?:последн\w*\s+)?(\d{1,3})\s+недел\w*", t_norm)
        if m_w:
            period_unit = "week"
            period_n = max(1, min(8, int(m_w.group(1))))
        elif re.search(r"\bза\s+(?:эту\s+|текущ\w*\s+|последн\w*\s+)?недел\w*", t_norm):
            period_unit = "week"
            period_n = 1

    if period_unit is None:
        m_m = re.search(r"\bза\s+(?:последн\w*\s+)?(\d{1,3})\s+месяц\w*", t_norm)
        if m_m:
            period_unit = "month"
            period_n = max(1, min(2, int(m_m.group(1))))
        elif re.search(r"\bза\s+(?:последн\w*\s+|весь\s+|текущ\w*\s+)?месяц\b", t_norm):
            period_unit = "month"
            period_n = 1

    m_focus = re.search(r"\b(?:в|по|для|на)?\s*смен[еауы]\s*(?:№\s*)?(\d{1,3})\b", t_norm)
    if not m_focus:
        m_focus = re.search(r"\b(?:в|по|для)\s+(\d{1,3})(?:-?[йяюе])?\s+смен[еауы]\b", t_norm)
    if m_focus:
        focus_shift_no = max(1, min(60, int(m_focus.group(1))))

    return period_unit, period_n, focus_shift_no


def _extract_metrics(t_clean: str) -> list[MetricEnum]:
    t = t_clean.lower()
    metrics: list[MetricEnum] = []
    if re.search(
        r"выпуск|производств|выработк|\bплан(?:а|у|ом|е|овы\w*)?\b|\bфакт(?:а|у|ом|е|ическ\w*)?\b", t
    ):
        metrics.append("output")
    if re.search(r"\bплан(?:а|у|ом|е|овы\w*)?\b|отста\w*|отклонен|недовыполн|перевыполн|провал", t):
        metrics.append("plan_dev")
    if re.search(r"\bбрак\w*\b|дефект", t):
        metrics.append("defect_rate")
    if re.search(r"\bпросто(?:й|я|ю|ем|е|и|ев|ям|ями|ях)\b|останов\w*", t):
        metrics.append("downtime")
    if re.search(r"загрузк|утилизац|загружен\w*|недогруж\w*|кпд|работ\w*\s+оборудован", t):
        metrics.append("utilization")
    return metrics


def _extract_group_by_hint(t_norm: str) -> str | None:
    if re.search(r"по\s+причин\w*\s+брак|причины\s+брак|структур\w*\s+брак|брак\w*\s+по\s+причин\w*", t_norm):
        return "defect_reason"
    if re.search(r"по\s+дням|динамик\w*\s+по\s+дням|разбивк\w*\s+по\s+дням", t_norm):
        return "day"
    if re.search(r"топ[-\s]?\d+\s+станк|по\s+станк\w*|разбивк\w*\s+по\s+станк|среди\s+станк", t_norm):
        return "machine"
    if re.search(r"по\s+участк\w*|среди\s+участк", t_norm):
        return "workshop"
    if re.search(r"по\s+лини\w*|среди\s+лини", t_norm):
        return "line"
    if re.search(rf"{_DAY_NIGHT_PAIR_RE}|между\s+сменами|по\s+типам\s+смен", t_norm):
        return "shift_type"
    if re.search(r"по\s+сменам", t_norm):
        return "shift"
    return None


def pre_parse(
    query: str,
    valid_machines: Sequence[str] | None = None,
    valid_workshops: Sequence[str] | None = None,
    valid_lines: Sequence[str] | None = None,
) -> PreParseResult:
    meta = (
        load_db_catalog_meta()
        if (valid_machines is None or valid_workshops is None or valid_lines is None)
        else {}
    )
    v_machines: list[str] = list(valid_machines) if valid_machines is not None else list(meta["machine_ids"])
    v_workshops: list[str] = list(valid_workshops) if valid_workshops is not None else list(meta["workshops"])
    v_lines: list[str] = list(valid_lines) if valid_lines is not None else list(meta["lines"])
    """Извлекает детерминированные сущности и проверяет security/доменные гейты."""
    t = (query or "").strip()
    res = PreParseResult(raw_query=t)

    # 0. Пустой / мусорный ввод и security-гейты
    if not t or not re.search(r"[а-яА-ЯёЁa-zA-Z0-9]", t):
        res.blocked_reason = (
            "Пустой запрос. Спросите про выпуск, план/факт, брак, простои или загрузку оборудования."
        )
        return res
    if _SQL_INJECTION_RE.search(t):
        res.blocked_reason = (
            "Прямые SQL-команды запрещены. Задайте аналитический вопрос на естественном языке."
        )
        return res
    if _PROMPT_INJECTION_RE.search(t):
        res.blocked_reason = "Запрос выходит за рамки производственной аналитики цеха."
        return res

    # Убираем приветствия и бытовые омонимы из копии текста для доменного анализа
    t_clean = _NON_DOMAIN_HOMONYMS_RE.sub(" ", _GREETING_RE.sub(" ", t))
    t_norm = _normalize_ru_numbers(t_clean)

    # 1. Станки (+ мгновенный отбой несуществующих вроде S-999)
    res.machines, res.invalid_machines = _extract_machines(t_clean, valid_machines=v_machines)

    # 2. Участки и линии (с учётом беглой гласной «участок / участка»)
    res.workshops = _extract_named_group(
        t_clean,
        r"участ(?:ок|к\w*)|уч\.?",
        "Участок",
        v_workshops,
        r"\b(?:по\s+)?все[хм]?\s+участк\w*|\bвсе\s+участки\b",
    )
    res.lines = _extract_named_group(
        t_clean,
        r"лини\w*",
        "Линия",
        v_lines,
        r"\b(?:по\s+)?все[хм]?\s+лини\w*|\bвсе\s+линии\b",
    )

    # 3. Тип смены
    both_shifts = bool(re.search(rf"{_DAY_NIGHT_PAIR_RE}|все\s+смены|по\s+всем\s+сменам", t_norm))
    if both_shifts:
        res.shift_type = "all"
    elif re.search(r"\bночн\w*|\bночью\b|прошл\w*\s+ноч", t_norm):
        res.shift_type = "night"
    elif re.search(r"\bдневн\w*|\bдн[её]м\b", t_norm):
        res.shift_type = "day"

    # 4. Статус заказов
    if re.search(r"все\s+заказы|по\s+всем\s+заказам", t_norm):
        res.order_status = "all"
    elif re.search(r"активн\w*\s+заказ", t_norm):
        res.order_status = "active"
    elif re.search(r"(?:заверш[её]нн\w*|закрыт\w*)\s+заказ", t_norm):
        res.order_status = "completed"

    # 5. Период и конкретная смена в окне
    res.period_unit, res.period_n, res.focus_shift_no = _extract_period_and_focus(t_norm)

    # 6. Порог длительности простоев
    m_dt = re.search(
        r"(?:длиннее|дольше|больше|выше|не\s+менее|более|свыше|от|>|>=)\s*(\d{1,4})\s*(?:мин\w*|м\b)", t_norm
    )
    if m_dt:
        res.min_downtime_min = max(1, min(720, int(m_dt.group(1))))

    # 7. Топ-N
    m_top = re.search(r"\bтоп[-\s]?(\d{1,3})\b", t_norm)
    if not m_top:
        m_top = re.search(r"\b(\d{1,3})\s+(?:худш\w*|лучш\w*|самых\s+проблемн\w*)", t_norm)
    if m_top:
        res.top_n = max(1, min(20, int(m_top.group(1))))

    # 8. Сравнение
    if re.search(r"с\s+прошл\w*\s+недел|с\s+предыдущ\w*\s+недел|против\s+прошл\w*\s+недел", t_norm):
        res.compare_with = "prev_week"
    elif re.search(rf"между\s+сменами|{_DAY_NIGHT_PAIR_RE}", t_norm):
        res.compare_with = "shift_types"

    # 9. Флаг «сильно отстаёт от плана»
    if re.search(
        r"сильно\s+отста|отста[еёю]т\s+от\s+плана|проблемн\w*\s+по\s+плану|критич\w*\s+отставан", t_norm
    ):
        res.only_lagging = True

    # 10. Метрики, группировка и раздельные сигналы для нового запроса / уточнения
    res.metrics = _extract_metrics(t_clean)
    res.group_by_hint = _extract_group_by_hint(t_norm)
    res.has_explicit_entities_or_period = any(
        [
            res.period_unit is not None,
            res.machines is not None,
            res.workshops is not None,
            res.lines is not None,
        ]
    )

    res.has_domain_signal = bool(
        res.machines is not None
        or res.workshops is not None
        or res.lines is not None
        or res.order_status is not None
        or res.min_downtime_min is not None
        or res.focus_shift_no is not None
        or res.compare_with is not None
        or res.metrics
        or res.group_by_hint is not None
        or _DOMAIN_VOCAB_RE.search(t_clean)
    )
    res.has_followup_signal = bool(
        res.period_unit is not None
        or res.shift_type is not None
        or res.top_n is not None
        or res.compare_with is not None
    )
    return res
