from typing import Any, Literal

from pydantic import BaseModel, Field

MachineEnum = Literal["S-101", "S-102", "S-103", "S-201", "S-202", "S-301", "all"]
WorkshopEnum = Literal["Участок А", "Участок Б", "Участок В", "all"]
LineEnum = Literal["Линия А", "Линия Б", "Линия В", "Линия Г", "all"]
IntentEnum = Literal[
    "plan_fact",  # Общая сводка: план/факт, отклонение, брак, простои
    "hourly",  # Динамика выпуска по часам + зоны плана + простои
    "defects",  # Анализ брака (доля, топ станков, распределение по причинам)
    "downtime_events",  # Журнал событий простоев (напр. > 30 мин с причиной)
    "utilization",  # Загрузка оборудования
    "compare",  # Сравнение с прошлой неделей или между сменами (день/ночь)
]
MetricEnum = Literal["output", "plan_dev", "defect_rate", "downtime", "utilization"]
GroupByEnum = Literal["shift", "shift_type", "day", "workshop", "line", "machine", "defect_reason"]
ChartEnum = Literal["plan_fact_bar", "hourly_line_downtime", "defect_rate_bar", "utilization_bar"]


def _default_metrics() -> list[MetricEnum]:
    return ["output", "plan_dev", "defect_rate", "downtime"]


def _default_group_by() -> list[GroupByEnum]:
    return ["shift", "workshop"]


def _default_charts() -> list[ChartEnum]:
    return ["plan_fact_bar"]


# ==========================================
# КОНТРАКТ 1a: Что возвращает LLM Parser (маленький патч, 30-50 токенов)
# ==========================================
class SpecPatch(BaseModel):
    """Минимальный патч намерений, извлекаемый локальной LLM."""

    mode: Literal["new", "refine", "unsupported"] = Field(
        description="new — новый вопрос, refine — уточнение прошлого запроса, unsupported — вне предметной области"
    )
    intent: IntentEnum | None = None
    period_unit: Literal["shift", "day", "week", "month", "yesterday", "last_night"] | None = None
    period_n: int | None = Field(default=None, ge=1, le=60)
    shift_type: Literal["day", "night", "all"] | None = None
    workshops: list[WorkshopEnum] | None = None
    lines: list[LineEnum] | None = None
    machines: list[MachineEnum] | None = None
    order_status: Literal["active", "completed", "all"] | None = None
    min_downtime_min: int | None = Field(default=None, ge=1, le=720)
    compare_with: Literal["none", "prev_week", "shift_types"] | None = None
    rank_by: Literal["plan_dev", "defect_rate", "downtime", "utilization"] | None = None
    top_n: int | None = Field(default=None, ge=1, le=20)
    focus_shift_no: int | None = Field(
        default=None,
        ge=1,
        le=60,
        description="Номер смены внутри текущего окна выборки (напр. 3 для 'в смене 3')",
    )
    only_lagging: bool | None = Field(
        default=None, description="True, если просят показать только сильное отставание от плана"
    )
    unsupported_reason: str | None = Field(
        default=None, description="Краткое пояснение на русском, если mode == 'unsupported'"
    )


# ==========================================
# КОНТРАКТ 1b: Полный резолвленный запрос (собирает Python -> передаёт в Блок 2)
# ==========================================
class QuerySpec(BaseModel):
    """Полная детерминированная спецификация запроса после merge и regex-нормализации."""

    mode: Literal["new", "refine", "unsupported"] = "new"
    intent: IntentEnum = "plan_fact"
    raw_query: str = ""

    # Временное окно (Python один раз резолвит в base_shift_ids и хранит для refine)
    period_unit: Literal["shift", "day", "week", "month", "yesterday", "last_night"] = "shift"
    period_n: int = 5
    base_shift_ids: list[int] = Field(default_factory=list)
    active_shift_ids: list[int] = Field(default_factory=list)
    shift_window_map: dict[int, int] = Field(default_factory=dict)

    # Фильтры (пустой список = все значения)
    shift_type: Literal["day", "night", "all"] = "all"
    workshops: list[str] = Field(default_factory=list)
    lines: list[str] = Field(default_factory=list)
    machines: list[str] = Field(default_factory=list)
    order_status: Literal["active", "completed", "all"] = "all"
    min_downtime_min: int | None = None
    focus_shift_no: int | None = None
    only_lagging: bool = False

    # Выделенные сущности-метрики (видно в debug-JSON)
    metrics: list[MetricEnum] = Field(default_factory=_default_metrics)

    # Агрегация, сравнение и сортировка (вычисляется пресетом в Python, LLM не трогает)
    group_by: list[Literal["shift", "shift_type", "day", "workshop", "line", "machine", "defect_reason"]] = (
        Field(default_factory=_default_group_by)
    )
    compare_with: Literal["none", "prev_week", "shift_types"] = "none"
    rank_by: Literal["plan_dev", "defect_rate", "downtime", "utilization"] = "plan_dev"
    sort_ascending: bool = True
    top_n: int | None = None
    unsupported_reason: str | None = None


# ==========================================
# КОНТРАКТ 2: Блок 2 (Analytics) -> Блоки 3 (Visuals), 1b (Reporter), 4 (UI)
# ==========================================
class ProblemFact(BaseModel):
    """Детерминированный факт с атрибуцией причины (передаётся в шаблон и LLM-репортёр)."""

    entity_label: str
    plan_dev_pct: float | None = None
    defect_rate_pct: float | None = None
    downtime_min: int = 0
    downtime_loss_qty: float = 0.0
    primary_cause: str | None = None
    caused_by_downtime: bool = False
    incident_note: str | None = None
    recommended_action: str | None = None
    top_machine: str | None = None
    top_interval: str | None = None


class AnalyticsResult(BaseModel):
    """Единый результат Блока 2 для рендера UI, графиков и генерации выводов."""

    query_spec: QuerySpec
    has_data: bool = True
    error_message: str | None = None
    filter_chips: list[str] = Field(default_factory=list)
    equivalent_sql: str = ""

    # Основные данные
    table_rows: list[dict[str, Any]] = Field(default_factory=list)
    kpi_summary: dict[str, Any] = Field(default_factory=dict)

    # Данные для графиков (Блок 3)
    hourly_rows: list[dict[str, Any]] = Field(default_factory=list)
    downtime_events: list[dict[str, Any]] = Field(default_factory=list)
    comparison_rows: list[dict[str, Any]] = Field(default_factory=list)
    comparison_available: bool = False

    # Факты и числа для гибридного отчёта и валидатора цифр (Блок 1b)
    top_problems: list[ProblemFact] = Field(default_factory=list)
    baseline_summary: dict[str, Any] = Field(default_factory=dict)
    allowed_numbers: list[float] = Field(default_factory=list)
    fallback_report_md: str = ""

    recommended_charts: list[
        Literal[
            "plan_fact_bar",
            "hourly_line_downtime",
            "defect_rate_bar",
            "utilization_bar",
        ]
    ] = Field(default_factory=_default_charts)
