import hashlib
import inspect
import json
import logging
import os
import re
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

import ollama
import pandas as pd

from config import (
    AS_OF,
    CACHE_PATH,
    ENABLE_LLM_CACHE,
    LLM_MODEL,
    OLLAMA_HOST,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_OPTIONS,
    get_active_db_path,
    load_db_catalog_meta,
)
from core.pre_parser import PreParseResult, pre_parse
from schemas import IntentEnum, MetricEnum, QuerySpec, SpecPatch

log = logging.getLogger(__name__)
_REGEX_OWNED_FIELDS: tuple[str, ...] = (
    "machines",
    "workshops",
    "lines",
    "shift_type",
    "order_status",
    "period_unit",
    "period_n",
    "min_downtime_min",
    "top_n",
    "focus_shift_no",
    "only_lagging",
)

SYSTEM_PROMPT = """Ты — семантический парсер BI-системы производственного цеха.
Твоя задача — вернуть ТОЛЬКО JSON-патч SpecPatch (указывай только явно упомянутые поля, остальные оставляй null).

Справочник цеха:
- Участки: "Участок А", "Участок Б", "Участок В"
- Линии: "Линия А", "Линия Б", "Линия В", "Линия Г"
- Станки: "S-101", "S-102", "S-103", "S-201", "S-202", "S-301"

Правила заполнения:
1. mode:
   - "new" — самостоятельный запрос (или если нет предыдущего контекста).
   - "refine" — уточнение, фильтр, сортировка или смена разреза прошлого запроса ("покажи только ночные", "а по участку Б?", "сравни с прошлой неделей", "выведи топ-3 станка по браку").
   - "unsupported" — вопрос не про производство/цех/станки/смены/брак/простои/план/загрузку (погода, анекдоты, политика, рецепты, курсы валют и т.д.). В этом случае заполни unsupported_reason.
2. intent:
   - "plan_fact" — выполнение плана, отставание, общая сводка по сменам/участкам.
   - "hourly" — почасовая динамика выпуска, по часам, внутри смены.
   - "defects" — анализ брака, доля брака, топ станков по браку, причины брака.
   - "downtime_events" — список/журнал простоев, простои длиннее N минут с причинами.
   - "utilization" — загрузка оборудования / станков.
   - "compare" — сравнение с прошлой неделей или дневных/ночных смен.
3. Сброс фильтра: если пользователь просит "все смены" / "все участки" / "все станки", ставь "all" (или ["all"]).
4. Не придумывай значения, которых нет в фразе. Незатронутые поля оставляй null.

Примеры:
Запрос: "Покажи, где выпуск сильно отстаёт от плана и какой там процент брака за последние 5 смен" (контекста нет)
-> {"mode":"new","intent":"plan_fact","period_unit":"shift","period_n":5,"rank_by":"plan_dev","only_lagging":true}

Запрос: "Покажи только ночные смены" (есть контекст)
-> {"mode":"refine","shift_type":"night"}

Запрос: "Выведи топ-3 станка по доле брака" (есть контекст)
-> {"mode":"refine","intent":"defects","rank_by":"defect_rate","top_n":3}

Запрос: "Сравни с прошлой неделей" (есть контекст)
-> {"mode":"refine","intent":"compare","compare_with":"prev_week"}

Запрос: "Покажи простои длиннее 30 минут с причиной" (есть контекст)
-> {"mode":"refine","intent":"downtime_events","min_downtime_min":30,"rank_by":"downtime"}

Запрос: "Какая завтра погода в Москве?"
-> {"mode":"unsupported","unsupported_reason":"Запрос не относится к производственной аналитике цеха."}
"""


@dataclass
class ParseTiming:
    total_ms: float = 0.0
    load_ms: float = 0.0
    prompt_eval_ms: float = 0.0
    eval_ms: float = 0.0
    eval_count: int = 0
    cache_hit: bool = False
    skipped_llm: bool = False


class ShiftCatalog:
    """Лёгкий in-memory справочник смен для детерминированного резолвинга окон."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or get_active_db_path()
        conn = sqlite3.connect(self.db_path)
        self.df = pd.read_sql("SELECT * FROM shifts ORDER BY shift_id", conn)
        conn.close()
        self.df["start_dt"] = pd.to_datetime(self.df["start_ts"])
        self.df["end_dt"] = pd.to_datetime(self.df["end_ts"])
        self.df["work_date_dt"] = pd.to_datetime(self.df["work_date"])
        self._by_id = self.df.set_index("shift_id").to_dict("index")
        self.as_of: datetime = (
            datetime.fromisoformat(str(self.df["end_ts"].max())) if not self.df.empty else AS_OF
        )

    def resolve_new_window(
        self,
        period_unit: str,
        period_n: int,
        shift_type: str,
    ) -> list[int]:
        """Резолвит период для НОВОГО запроса от якоря AS_OF."""
        df = self.df[self.df["end_dt"] <= pd.Timestamp(self.as_of)].copy()

        if period_unit == "last_night":
            nights = df[df["shift_type"] == "night"]
            return nights.tail(1)["shift_id"].astype(int).tolist()

        if period_unit == "yesterday":
            yday = (self.as_of - timedelta(days=1)).strftime("%Y-%m-%d")
            sub = df[df["work_date"] == yday]
            if shift_type != "all":
                sub = sub[sub["shift_type"] == shift_type]
            return sub["shift_id"].astype(int).tolist()

        if period_unit == "shift":
            # Новый запрос «последние 5 ночных смен»: сначала фильтруем, потом tail(N)
            if shift_type != "all":
                df = df[df["shift_type"] == shift_type]
            return df.tail(period_n)["shift_id"].astype(int).tolist()

        days_map = {"day": period_n, "week": period_n * 7, "month": period_n * 30}
        days = days_map.get(period_unit, 5)
        cutoff = pd.Timestamp(self.as_of - timedelta(days=days))
        sub = df[df["start_dt"] >= cutoff]
        if shift_type != "all":
            sub = sub[sub["shift_type"] == shift_type]
        return sub["shift_id"].astype(int).tolist()

    def filter_within_window(self, base_shift_ids: list[int], shift_type: str) -> list[int]:
        """Фильтрация по shift_type строго ВНУТРИ замороженного окна base_shift_ids."""
        if shift_type == "all":
            return list(base_shift_ids)
        return [
            sid
            for sid in base_shift_ids
            if sid in self._by_id and self._by_id[sid]["shift_type"] == shift_type
        ]


def _load_cache() -> dict[str, Any]:
    if not ENABLE_LLM_CACHE or not os.path.exists(CACHE_PATH):
        return {}
    try:
        with open(CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_cache(cache: dict[str, Any]) -> None:
    if not ENABLE_LLM_CACHE:
        return
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    tmp_path = f"{CACHE_PATH}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, CACHE_PATH)


def _prev_spec_brief(prev_spec: QuerySpec | None) -> str:
    if prev_spec is None or prev_spec.mode == "unsupported":
        return "Предыдущего контекста нет."
    summary = {
        "intent": prev_spec.intent,
        "period": f"{prev_spec.period_n} {prev_spec.period_unit} (смен в окне: {len(prev_spec.base_shift_ids)})",
        "shift_type": prev_spec.shift_type,
        "workshops": prev_spec.workshops or "all",
        "lines": prev_spec.lines or "all",
        "machines": prev_spec.machines or "all",
        "order_status": prev_spec.order_status,
        "compare_with": prev_spec.compare_with,
        "rank_by": prev_spec.rank_by,
        "top_n": prev_spec.top_n,
        "focus_shift_no": prev_spec.focus_shift_no,
    }
    return f"Текущий активный контекст: {json.dumps(summary, ensure_ascii=False)}"


def _call_ollama_patch(
    query: str,
    prev_spec: QuerySpec | None,
    model: str = LLM_MODEL,
) -> tuple[SpecPatch, ParseTiming]:
    t0 = time.perf_counter()
    timing = ParseTiming()

    # Проверка дискового кэша (только если ENABLE_LLM_CACHE=1)
    prev_hash = hashlib.md5(
        (prev_spec.model_dump_json() if prev_spec else "none").encode("utf-8")
    ).hexdigest()[:12]
    cache_key = f"patch::{model}::{prev_hash}::{query.strip().lower()}"
    if ENABLE_LLM_CACHE:
        cache = _load_cache()
        if cache_key in cache:
            timing.cache_hit = True
            timing.total_ms = (time.perf_counter() - t0) * 1000
            return SpecPatch.model_validate(cache[cache_key]), timing

    client = ollama.Client(host=OLLAMA_HOST, timeout=30.0)
    user_content = f"{_prev_spec_brief(prev_spec)}\nЗапрос пользователя: {query}"

    chat_kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "format": SpecPatch.model_json_schema(),
        "options": {**OLLAMA_OPTIONS, "num_predict": 320},
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }

    # Отключаем thinking-режим у qwen3 для скорости, если SDK поддерживает параметр think
    if "qwen3" in model.lower():
        sig = inspect.signature(client.chat)
        if "think" in sig.parameters:
            chat_kwargs["think"] = False

    resp = client.chat(**chat_kwargs)

    # Извлекаем телеметрию (работает и для dict, и для ChatResponse в ollama>=0.4)
    def _get(obj: Any, key: str, default: Any = 0) -> Any:
        return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

    timing.load_ms = (_get(resp, "load_duration", 0) or 0) / 1e6
    timing.prompt_eval_ms = (_get(resp, "prompt_eval_duration", 0) or 0) / 1e6
    timing.eval_ms = (_get(resp, "eval_duration", 0) or 0) / 1e6
    timing.eval_count = int(_get(resp, "eval_count", 0) or 0)
    timing.total_ms = (time.perf_counter() - t0) * 1000

    msg = _get(resp, "message")
    raw_content = _get(msg, "content", "{}")
    patch = SpecPatch.model_validate_json(raw_content)

    if ENABLE_LLM_CACHE:
        cache = _load_cache()
        cache[cache_key] = patch.model_dump()
        _save_cache(cache)

    return patch, timing


def warmup_model(model: str = LLM_MODEL) -> float:
    """Прогрев модели в памяти Ollama при старте приложения."""
    t0 = time.perf_counter()
    client = ollama.Client(host=OLLAMA_HOST, timeout=30.0)
    chat_kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": "ok"}],
        "options": {**OLLAMA_OPTIONS, "num_predict": 1},
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }
    if "qwen3" in model.lower() and "think" in inspect.signature(client.chat).parameters:
        chat_kwargs["think"] = False
    client.chat(**chat_kwargs)
    return (time.perf_counter() - t0) * 1000


def _clean_list_filter(val: Sequence[str] | None, all_valid: Sequence[str] | None = None) -> list[str] | None:
    if val is None:
        return None
    if "all" in val:
        return []
    cleaned = list(dict.fromkeys(val))
    return [] if (all_valid and set(cleaned) >= set(all_valid)) else cleaned


def _resolve_presets(spec: QuerySpec, pre: PreParseResult) -> QuerySpec:
    """Детерминированно выставляет metrics, group_by, rank_by и sort_ascending по intent и подсказкам."""
    # 1. Метрики (явно из текста + обязательные по intent)
    intent_default_metrics: dict[IntentEnum, list[MetricEnum]] = {
        "plan_fact": ["output", "plan_dev", "defect_rate", "downtime"],
        "hourly": ["output", "plan_dev", "downtime"],
        "defects": ["defect_rate", "output"],
        "downtime_events": ["downtime"],
        "utilization": ["utilization", "downtime"],
        "compare": ["output", "plan_dev", "defect_rate"],
    }
    merged_metrics: list[MetricEnum] = list(pre.metrics)
    for m in intent_default_metrics[spec.intent]:
        if m not in merged_metrics:
            merged_metrics.append(m)
    spec.metrics = merged_metrics

    # 2. Направление сортировки строго задаёт Python (худшее всегда сверху)
    if spec.intent == "defects" and spec.rank_by == "plan_dev":
        spec.rank_by = "defect_rate"
    elif spec.intent == "downtime_events":
        spec.rank_by = "downtime"
    elif spec.intent == "utilization":
        spec.rank_by = "utilization"

    spec.sort_ascending = spec.rank_by in ("plan_dev", "utilization")

    # 3. Уровень агрегации (group_by)
    hint = pre.group_by_hint
    if spec.intent == "downtime_events":
        spec.group_by = ["machine"]
    elif spec.intent == "compare" and spec.compare_with == "shift_types":
        spec.group_by = ["shift_type"]
    elif hint == "defect_reason":
        spec.group_by = ["defect_reason"]
    elif hint == "day":
        spec.group_by = ["day"]
    elif hint == "shift_type":
        spec.group_by = ["shift_type"]
    elif hint == "machine" or (spec.top_n is not None and spec.intent in ("defects", "utilization")):
        spec.group_by = ["machine"]
    elif hint == "workshop":
        spec.group_by = ["workshop"]
    elif hint == "line":
        spec.group_by = ["line"]
    elif hint == "shift":
        spec.group_by = ["shift"]
    elif spec.intent == "utilization":
        spec.group_by = ["machine"]
    elif spec.intent == "defects":
        spec.group_by = ["machine"] if (spec.top_n or spec.machines) else ["shift", "workshop"]
    elif spec.intent == "hourly":
        spec.group_by = ["shift", "machine"] if spec.machines else ["shift", "workshop"]
    elif spec.intent == "compare":
        spec.group_by = ["workshop"] if not spec.machines else ["machine"]
    else:
        # plan_fact по умолчанию
        if spec.machines:
            spec.group_by = ["shift", "machine"]
        elif spec.lines:
            spec.group_by = ["shift", "line"]
        else:
            spec.group_by = ["shift", "workshop"]

    return spec


def _regex_fallback_patch(query: str, pre: PreParseResult, has_prev: bool) -> SpecPatch:
    tl = query.lower()
    mode: Literal["new", "refine"] = (
        "refine"
        if (has_prev and not pre.has_explicit_entities_or_period and len(query.split()) <= 6)
        else "new"
    )
    intent: IntentEnum | None = None
    if "по часам" in tl or "почасов" in tl:
        intent = "hourly"
    elif pre.min_downtime_min is not None or (
        "downtime" in pre.metrics and re.search("причин|список|журнал", tl)
    ):
        intent = "downtime_events"
    elif pre.compare_with is not None:
        intent = "compare"
    elif "defect_rate" in pre.metrics and "plan_dev" not in pre.metrics:
        intent = "defects"
    elif "utilization" in pre.metrics and "plan_dev" not in pre.metrics:
        intent = "utilization"
    elif mode == "new":
        intent = "plan_fact"
    return SpecPatch(mode=mode, intent=intent)


def parse_query(
    query: str,
    prev_spec: QuerySpec | None = None,
    catalog: ShiftCatalog | None = None,
    model: str = LLM_MODEL,
) -> tuple[QuerySpec, SpecPatch, ParseTiming]:
    t0 = time.perf_counter()
    catalog = catalog or ShiftCatalog(get_active_db_path())
    meta = load_db_catalog_meta(catalog.db_path)
    pre = pre_parse(
        query,
        valid_machines=meta["machine_ids"],
        valid_workshops=meta["workshops"],
        valid_lines=meta["lines"],
    )

    if pre.invalid_machines:
        inv = ", ".join(pre.invalid_machines)
        avail = ", ".join(meta["machine_ids"])
        reason = f"Оборудование {inv} отсутствует в справочнике цеха. Доступные станки: {avail}."
        patch = SpecPatch(mode="unsupported", unsupported_reason=reason)
        spec = QuerySpec(mode="unsupported", raw_query=query, unsupported_reason=reason)
        return spec, patch, ParseTiming(total_ms=(time.perf_counter() - t0) * 1000, skipped_llm=True)

    if pre.blocked_reason:
        patch = SpecPatch(mode="unsupported", unsupported_reason=pre.blocked_reason)
        spec = QuerySpec(mode="unsupported", raw_query=query, unsupported_reason=pre.blocked_reason)
        return spec, patch, ParseTiming(total_ms=(time.perf_counter() - t0) * 1000, skipped_llm=True)

    has_prev = prev_spec is not None and prev_spec.mode != "unsupported"
    if not pre.has_domain_signal and not (has_prev and pre.has_followup_signal):
        reason = "Запрос не относится к производственной аналитике цеха. Спросите про выпуск, план/факт, брак, простои или загрузку оборудования."
        patch = SpecPatch(mode="unsupported", unsupported_reason=reason)
        spec = QuerySpec(mode="unsupported", raw_query=query, unsupported_reason=reason)
        return spec, patch, ParseTiming(total_ms=(time.perf_counter() - t0) * 1000, skipped_llm=True)

    try:
        patch, timing = _call_ollama_patch(query, prev_spec, model=model)
    except Exception as exc:
        log.warning("Ollama fallback to regex parser: %s", exc)
        patch = _regex_fallback_patch(query, pre, has_prev)
        timing = ParseTiming(total_ms=(time.perf_counter() - t0) * 1000, skipped_llm=True)

    for fld in _REGEX_OWNED_FIELDS:
        if getattr(pre, fld) is None:
            setattr(patch, fld, None)

    if not has_prev and patch.mode == "refine":
        patch.mode = "new"
    elif (
        prev_spec is not None
        and has_prev
        and patch.mode == "new"
        and not pre.has_explicit_entities_or_period
        and len(query.split()) <= 6
    ):
        patch.mode = "refine"

    if (
        prev_spec is not None
        and has_prev
        and patch.mode == "refine"
        and pre.period_unit is not None
        and (
            (patch.intent is not None and patch.intent != prev_spec.intent)
            or pre.machines == ["all"]
            or pre.workshops == ["all"]
            or pre.lines == ["all"]
        )
    ):
        patch.mode = "new"

    has_domain_entities = bool(
        pre.metrics
        or pre.machines
        or pre.workshops
        or pre.lines
        or pre.min_downtime_min
        or pre.shift_type
        or pre.order_status
        or pre.focus_shift_no
        or pre.compare_with
        or pre.group_by_hint
    )
    if patch.mode == "unsupported" and not has_domain_entities:
        reason = patch.unsupported_reason or "Запрос не относится к аналитике производственного цеха."
        spec = QuerySpec(mode="unsupported", raw_query=query, unsupported_reason=reason)
        return spec, patch, timing
    if patch.mode == "unsupported":
        patch.mode = "refine" if prev_spec is not None and has_prev else "new"

    if patch.mode == "refine" and prev_spec is not None and has_prev:
        spec = prev_spec.model_copy(deep=True)
        spec.mode = "refine"
        spec.raw_query = query
        spec.unsupported_reason = None
        if patch.intent is not None and patch.intent != prev_spec.intent:
            spec.top_n = None
            spec.only_lagging = False
            spec.min_downtime_min = None
            if patch.intent != "compare":
                spec.compare_with = "none"
    else:
        spec = QuerySpec(mode="new", raw_query=query)

    if patch.intent is not None:
        spec.intent = patch.intent
    if patch.period_unit is not None:
        spec.period_unit = patch.period_unit
    if patch.period_n is not None:
        spec.period_n = patch.period_n
    if patch.shift_type is not None:
        spec.shift_type = patch.shift_type
    if patch.workshops is not None:
        spec.workshops = _clean_list_filter(patch.workshops, meta["workshops"]) or []
    if patch.lines is not None:
        spec.lines = _clean_list_filter(patch.lines, meta["lines"]) or []
    if patch.machines is not None:
        spec.machines = _clean_list_filter(patch.machines, meta["machine_ids"]) or []
    if patch.order_status is not None:
        spec.order_status = patch.order_status
    if patch.min_downtime_min is not None:
        spec.min_downtime_min = patch.min_downtime_min
    if patch.compare_with is not None:
        spec.compare_with = patch.compare_with
    if patch.rank_by is not None:
        spec.rank_by = patch.rank_by
    if patch.top_n is not None:
        spec.top_n = patch.top_n
    if patch.focus_shift_no is not None:
        spec.focus_shift_no = patch.focus_shift_no
    if patch.only_lagging is not None:
        spec.only_lagging = patch.only_lagging

    period_explicitly_changed = False
    if pre.machines is not None:
        spec.machines = _clean_list_filter(pre.machines, meta["machine_ids"]) or []
    if pre.workshops is not None:
        spec.workshops = _clean_list_filter(pre.workshops, meta["workshops"]) or []
    if pre.lines is not None:
        spec.lines = _clean_list_filter(pre.lines, meta["lines"]) or []
    if pre.shift_type is not None:
        spec.shift_type = pre.shift_type
    if pre.order_status is not None:
        spec.order_status = pre.order_status
    if pre.period_unit is not None:
        spec.period_unit = pre.period_unit
        spec.period_n = pre.period_n or 1
        period_explicitly_changed = True
    if pre.min_downtime_min is not None:
        spec.min_downtime_min = pre.min_downtime_min
        if patch.intent is None or spec.intent == "plan_fact":
            spec.intent = "downtime_events"
    if pre.top_n is not None:
        spec.top_n = pre.top_n
    if pre.focus_shift_no is not None:
        spec.focus_shift_no = pre.focus_shift_no
    if pre.compare_with is not None:
        spec.compare_with = pre.compare_with
        if spec.intent != "compare":
            spec.intent = "compare"
    if pre.only_lagging is not None:
        spec.only_lagging = pre.only_lagging

    tl = query.lower()
    if "по часам" in tl or "почасов" in tl:
        spec.intent = "hourly"
    elif pre.min_downtime_min is not None or (
        "downtime" in pre.metrics and re.search("причин|список|журнал", tl)
    ):
        spec.intent = "downtime_events"
    elif pre.group_by_hint == "defect_reason":
        spec.intent = "defects"

    if pre.focus_shift_no is None and (period_explicitly_changed or pre.shift_type is not None):
        spec.focus_shift_no = None

    if spec.mode == "new" or period_explicitly_changed or not spec.base_shift_ids:
        spec.base_shift_ids = catalog.resolve_new_window(spec.period_unit, spec.period_n, spec.shift_type)
        spec.shift_window_map = {idx + 1: sid for idx, sid in enumerate(spec.base_shift_ids)}
        spec.active_shift_ids = list(spec.base_shift_ids)
    else:
        spec.active_shift_ids = catalog.filter_within_window(spec.base_shift_ids, spec.shift_type)

    if spec.focus_shift_no is not None:
        target_sid = spec.shift_window_map.get(spec.focus_shift_no)
        spec.active_shift_ids = (
            [target_sid] if target_sid is not None and target_sid in spec.active_shift_ids else []
        )

    if (
        prev_spec is not None
        and spec.mode == "refine"
        and spec.intent != prev_spec.intent
        and patch.rank_by is None
    ):
        spec.rank_by = "plan_dev"

    spec = _resolve_presets(spec, pre)
    return spec, patch, timing
