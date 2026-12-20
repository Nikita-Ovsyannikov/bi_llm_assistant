import hashlib
import inspect
import json
import os
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import ollama

from config import (
    CACHE_PATH,
    ENABLE_LLM_CACHE,
    LLM_MODEL,
    OLLAMA_HOST,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_OPTIONS,
)
from schemas import AnalyticsResult

REPORTER_SYSTEM_PROMPT = """Ты — главный технолог и BI-аналитик производственного цеха.
Тебе передают уже рассчитанные точные факты в JSON.

Твоя задача — написать краткий деловой вывод и практические рекомендации (строго 2–3 коротких предложения на русском языке).
Жёсткие правила:
1. Используй ТОЛЬКО числа, проценты, минуты и названия станков/участков из переданного JSON. Не выдумывай новых цифр и не округляй проценты с потерей знака.
2. Не пиши вводных фраз вроде «На основании данных...» или «Вот ваш отчёт:». Сразу к делу, не повторяй общие итоги (факт/план), они уже показаны выше.
3. Если у проблемы указано caused_by_downtime = true, явно свяжи падение выпуска с простоем и назови его причину.
4. Заверши конкретной рекомендацией для начальника смены (опираясь на recommended_action и активные заказы, если они есть).
"""


@dataclass
class ReportValidation:
    is_valid: bool = True
    bad_numbers: list[str] = field(default_factory=list)
    used_fallback: bool = False
    fallback_reason: str | None = None
    cache_hit: bool = False
    duration_ms: float = 0.0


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


def build_facts_payload(result: AnalyticsResult) -> dict[str, Any]:
    """Компактный JSON-пакет только с проверенными фактами для Блока 1b."""
    spec = result.query_spec
    payload: dict[str, Any] = {
        "intent": spec.intent,
        "filters": result.filter_chips,
        "kpi": result.kpi_summary,
    }
    if result.baseline_summary.get("available"):
        payload["baseline_prev_7d"] = {
            "period": result.baseline_summary.get("period_desc"),
            "plan_dev_pct": result.baseline_summary.get("plan_dev_pct"),
            "defect_rate_pct": result.baseline_summary.get("defect_rate_pct"),
        }
    if result.top_problems:
        payload["top_problems"] = [p.model_dump(exclude_none=True) for p in result.top_problems[:3]]
    if spec.intent in ("downtime_events", "hourly") and result.downtime_events:
        payload["top_downtime_events"] = [
            {
                "shift": e["shift_label"],
                "machine": e["machine_id"],
                "interval": e["interval"],
                "duration_min": e["duration_min"],
                "reason": e["reason"],
                "recommended_action": e.get("recommended_action"),
            }
            for e in result.downtime_events[:4]
        ]
    elif spec.group_by == ["defect_reason"] and result.table_rows:
        payload["defect_reasons"] = result.table_rows[:4]
    elif spec.compare_with == "prev_week":
        payload["comparison_available"] = result.comparison_available
        if result.comparison_available and result.comparison_rows:
            payload["comparison_rows"] = result.comparison_rows[:4]
    return payload


def build_instant_facts_header(result: AnalyticsResult) -> str:
    """Первая строка с точными расчётными цифрами — выводится мгновенно до стрима LLM."""
    first_para = (result.fallback_report_md or "").split("\n\n")[0].strip()
    return first_para


_MACH_RE_PAT = r"(?<![а-яА-ЯёЁa-zA-Z0-9])(?:[sS][-\s]?|[сС]-)(\d{3})\b(?!\s*(?:мин|смен|дн|час|шт|%))"


def _strip_non_metric_tokens(text: str) -> str:
    """Убирает коды станков, номера заказов, даты, время и маркеры нумерованных списков."""
    s = text
    # Нумерованные списки в начале строк: "1. ", "2) "
    s = re.sub(r"(?m)^\s*\d+[.)]\s+", " ", s)
    # Идентификаторы станков и заказов: S-102, ORD-2026-001
    s = re.sub(_MACH_RE_PAT, " ", s)
    s = re.sub(r"\bORD-\d{4}-\d{3}\b", " ", s, flags=re.IGNORECASE)
    # Даты и время: 06.12.2026, 06.12, 14:00, 14:45
    s = re.sub(r"\b(?:0?[1-9]|[12]\d|3[01])\.(?:0[1-9]|1[0-2])(?:\.\d{2,4})?\b(?!\s*%)", " ", s)
    s = re.sub(r"\b\d{1,2}:\d{2}\b", " ", s)
    # Смены и топ-N внутри текста: "Смена 2", "смене 3", "топ-3"
    s = re.sub(r"\bсмен[аеуы]\s*№?\s*\d{1,2}\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bтоп[-\s]?\d{1,2}\b", " ", s, flags=re.IGNORECASE)
    # Разделители тысяч вроде "32 124" -> "32124"
    s = re.sub(r"(?<=\d)[\s\u00a0](?=\d{3}\b)", "", s)
    return s


_ENT_MACHINE_RE = re.compile(_MACH_RE_PAT)
_ENT_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_ENT_SHIFT_RE = re.compile(r"\bсмен[аеуы]\s*№?\s*(\d{1,2})\b", re.IGNORECASE)


def _extract_entities(text: str) -> set[tuple[str, str]]:
    ents: set[tuple[str, str]] = {("m", x) for x in _ENT_MACHINE_RE.findall(text)}
    ents.update(("t", f"{int(h):02d}:{m}") for h, m in _ENT_TIME_RE.findall(text))
    ents.update(("s", str(int(x))) for x in _ENT_SHIFT_RE.findall(text))
    return ents


def validate_report_numbers(
    text: str, allowed_numbers: list[float], tolerance: float = 0.05, reference_text: str | None = None
) -> ReportValidation:
    """
    Проверяет, что каждое числовое значение в тексте LLM соответствует фактам из Блока 2.
    Дополнительно контролирует знак для явно подписанных чисел (+ / -).
    """
    if not text or len(text.strip()) < 15:
        return ReportValidation(is_valid=False, used_fallback=True, fallback_reason="Пустой ответ LLM")

    if reference_text is not None:
        bad_ents = _extract_entities(text) - _extract_entities(reference_text)
        if bad_ents:
            labels = sorted(f"{k}:{v}" for k, v in bad_ents)
            return ReportValidation(
                is_valid=False,
                used_fallback=True,
                fallback_reason=f"Неподтверждённые сущности: {', '.join(labels)}",
            )

    cleaned = _strip_non_metric_tokens(text)
    allowed = [float(x) for x in allowed_numbers]
    allowed_abs = [abs(x) for x in allowed]

    # Ищем числа с опциональным явным знаком (+, -, −)
    pattern = re.compile(r"(?<![а-яА-ЯёЁa-zA-Z\d])([+\-−]?)(\d+(?:[.,]\d+)?)")
    bad: list[str] = []

    for m in pattern.finditer(cleaned):
        sign = m.group(1)
        num_str = m.group(2).replace(",", ".")
        try:
            mag = float(num_str)
        except ValueError:
            continue

        # Игнорируем мелкие порядковые числительные без знака (например «за 2 смены», «3 часа») только если они в допустимых
        if sign in ("-", "−"):
            target = -mag
            ok = any(abs(target - a) <= tolerance for a in allowed)
        elif sign == "+":
            # Явный плюс допустим, только если положительное значение есть в фактах
            ok = any(a >= 0 and abs(mag - a) <= tolerance for a in allowed)
        else:
            ok = any(abs(mag - a) <= tolerance for a in allowed_abs)

        if not ok:
            bad.append(f"{sign}{num_str}")

    if bad:
        return ReportValidation(
            is_valid=False,
            bad_numbers=bad,
            used_fallback=True,
            fallback_reason=f"Обнаружены неподтверждённые числа: {', '.join(bad)}",
        )
    return ReportValidation(is_valid=True)


def _trim_incomplete_tail(text: str) -> str:
    if not text or text[-1] in ".!?":
        return text
    matches = list(re.finditer(r"(?:\.(?!\d)|[!?])(?=\s|$)", text))
    cut = matches[-1].start() if matches else -1
    return text[: cut + 1].strip() if cut >= 25 else ""


def stream_llm_narrative(
    result: AnalyticsResult,
    model: str = LLM_MODEL,
) -> tuple[Iterator[str], dict[str, Any]]:
    """
    Возвращает (генератор чанков текста для st.write_stream, метаданные стрима).
    После исчерпания генератора meta['full_text'], meta['validation'] и meta['duration_ms'] заполнены.
    """
    payload = build_facts_payload(result)
    payload_json = json.dumps(payload, ensure_ascii=False)
    facts_hash = hashlib.md5(payload_json.encode("utf-8")).hexdigest()[:12]
    cache_key = f"report::{model}::{facts_hash}"

    meta: dict[str, Any] = {
        "full_text": "",
        "validation": ReportValidation(),
        "duration_ms": 0.0,
        "cache_hit": False,
        "error": None,
    }

    def _generator() -> Iterator[str]:
        t0 = time.perf_counter()

        # 1. Проверка дискового кэша (если включён)
        if ENABLE_LLM_CACHE:
            cache = _load_cache()
            if cache_key in cache:
                cached_text = str(cache[cache_key])
                meta["cache_hit"] = True
                meta["full_text"] = cached_text
                meta["duration_ms"] = (time.perf_counter() - t0) * 1000
                val = validate_report_numbers(
                    cached_text, result.allowed_numbers, reference_text=payload_json
                )
                val.cache_hit = True
                val.duration_ms = meta["duration_ms"]
                meta["validation"] = val
                yield cached_text
                return

        # 2. Живой стриминг из Ollama (num_ctx и options совпадают с Parser -> модель не перезагружается)
        chunks: list[str] = []
        try:
            client = ollama.Client(host=OLLAMA_HOST, timeout=60.0)
            chat_kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": REPORTER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Факты:\n{payload_json}"},
                ],
                "stream": True,
                "options": {**OLLAMA_OPTIONS, "num_predict": 140},
                "keep_alive": OLLAMA_KEEP_ALIVE,
            }
            if "qwen3" in model.lower() and "think" in inspect.signature(client.chat).parameters:
                chat_kwargs["think"] = False

            for part in client.chat(**chat_kwargs):
                msg = part.get("message") if isinstance(part, dict) else getattr(part, "message", None)
                token = (
                    msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
                ) or ""
                if token:
                    chunks.append(token)
                    yield token
        except Exception as exc:
            meta["error"] = str(exc)

        full_text = "".join(chunks).strip()
        full_text = _trim_incomplete_tail(full_text)
        duration_ms = (time.perf_counter() - t0) * 1000
        meta["full_text"] = full_text
        meta["duration_ms"] = duration_ms

        if meta["error"]:
            val = ReportValidation(
                is_valid=False,
                used_fallback=True,
                fallback_reason=f"Ошибка Ollama: {meta['error']}",
                duration_ms=duration_ms,
            )
        else:
            val = validate_report_numbers(full_text, result.allowed_numbers, reference_text=payload_json)
            val.duration_ms = duration_ms
            if val.is_valid and ENABLE_LLM_CACHE:
                cache = _load_cache()
                cache[cache_key] = full_text
                _save_cache(cache)

        meta["validation"] = val

    return _generator(), meta


def generate_validated_report(
    result: AnalyticsResult,
    model: str = LLM_MODEL,
) -> tuple[str, ReportValidation]:
    """Синхронная обёртка (удобна для E2E-тестов без Streamlit)."""
    gen, meta = stream_llm_narrative(result, model=model)
    for _ in gen:
        pass
    val: ReportValidation = meta["validation"]
    if val.is_valid:
        header = build_instant_facts_header(result)
        return f"{header}\n\n**Анализ и рекомендации (LLM):** {meta['full_text']}", val
    return result.fallback_report_md, val
