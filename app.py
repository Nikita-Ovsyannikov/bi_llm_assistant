import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config import (
    AS_OF,
    DB_PATH,
    ENABLE_LLM_CACHE,
    HIGH_DEFECT_THRESHOLD_PCT,
    LLM_MODEL,
    OLLAMA_HOST,
    STRONG_LAG_THRESHOLD_PCT,
    get_active_db_path,
    validate_sqlite_db,
)
from core.analytics import AnalyticsEngine, FactoryDataStore
from core.llm_parser import ParseTiming, ShiftCatalog, parse_query, warmup_model
from core.llm_reporter import (
    ReportValidation,
    build_instant_facts_header,
    stream_llm_narrative,
)
from core.visuals import build_charts
from schemas import AnalyticsResult, QuerySpec

st.set_page_config(
    page_title="BI-ассистент цеха | Локальная LLM",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Загрузка локальной витрины данных (60 дней)...")
def load_backend() -> tuple[FactoryDataStore, AnalyticsEngine, ShiftCatalog]:
    store = FactoryDataStore()
    engine = AnalyticsEngine(store=store)
    catalog = ShiftCatalog()
    return store, engine, catalog


@st.cache_resource(show_spinner=f"Прогрев локальной модели {LLM_MODEL} в Ollama...")
def _warm_llm(model: str) -> float:
    return warmup_model(model)


COLUMN_RENAME_MAP = {
    "label": "Смена / Объект",
    "shift_label": "Смена",
    "workshop": "Участок",
    "line": "Линия",
    "machine_id": "Станок",
    "work_date": "Дата",
    "shift_type_label": "Тип смены",
    "defect_reason": "Причина брака",
    "plan_qty": "План, шт.",
    "fact_qty": "Факт, шт.",
    "plan_dev_pct": "Отклонение, %",
    "defect_qty": "Брак, шт.",
    "defect_rate_pct": "Доля брака, %",
    "defect_share_pct": "Доля в браке, %",
    "utilization_pct": "Загрузка, %",
    "downtime_min": "Простои, мин",
    "affected_hours": "Часов с браком",
    "machines_count": "Станков",
}

DISPLAY_ORDER = [
    "Смена",
    "Участок",
    "Смена / Объект",
    "План, шт.",
    "Факт, шт.",
    "Отклонение, %",
    "Брак, шт.",
    "Доля брака, %",
    "Доля в браке, %",
    "Загрузка, %",
    "Простои, мин",
    "Часов с браком",
    "Станков",
]


def format_result_dataframe(result: AnalyticsResult) -> pd.DataFrame:
    if not result.table_rows:
        return pd.DataFrame()
    df = pd.DataFrame(result.table_rows)

    if result.query_spec.intent == "downtime_events":
        return df

    drop_cols = [
        c
        for c in (
            "shift_id",
            "shift_type",
            "shift_label",
            "shift_type_label",
            "workshop",
            "line",
            "machine_id",
            "work_date",
            "run_minutes",
            "hours_count",
            "downtime_loss_qty",
        )
        if c in df.columns and "label" in df.columns
    ]
    if result.query_spec.group_by == ["shift", "workshop"] and {"shift_label", "workshop"}.issubset(
        df.columns
    ):
        drop_cols = [c for c in drop_cols if c not in ("shift_label", "workshop")] + ["label"]
    if result.query_spec.group_by == ["defect_reason"] and "label" in df.columns:
        drop_cols.append("label")

    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    df = df.rename(columns=COLUMN_RENAME_MAP)

    ordered = [c for c in DISPLAY_ORDER if c in df.columns]
    rest = [c for c in df.columns if c not in ordered]
    return df[ordered + rest]


def render_styled_table(df: pd.DataFrame) -> None:
    if df.empty:
        return

    # Подсветка без тёмного цвета шрифта -> отлично читается и в тёмной, и в светлой теме
    def _style_dev(val: Any) -> str:
        if pd.isna(val):
            return ""
        v = float(val)
        if v <= STRONG_LAG_THRESHOLD_PCT:
            return "background-color: rgba(239, 68, 68, 0.28); font-weight: 700;"
        if v < 0:
            return "background-color: rgba(245, 158, 11, 0.20);"
        return "background-color: rgba(34, 197, 94, 0.20);"

    def _style_defect(val: Any) -> str:
        if pd.isna(val):
            return ""
        v = float(val)
        if v >= HIGH_DEFECT_THRESHOLD_PCT:
            return "background-color: rgba(239, 68, 68, 0.28); font-weight: 700;"
        return ""

    try:
        styler = df.style
        fmt: dict[str, str] = {}
        if "Отклонение, %" in df.columns:
            styler = styler.map(_style_dev, subset=["Отклонение, %"])
            fmt["Отклонение, %"] = "{:+.1f}%"
        if "Доля брака, %" in df.columns:
            styler = styler.map(_style_defect, subset=["Доля брака, %"])
            fmt["Доля брака, %"] = "{:.1f}%"
        if "Доля в браке, %" in df.columns:
            fmt["Доля в браке, %"] = "{:.1f}%"
        if "Загрузка, %" in df.columns:
            fmt["Загрузка, %"] = "{:.1f}%"
        if fmt:
            styler = styler.format(fmt, na_rep="н/д")
        st.dataframe(styler, use_container_width=True, hide_index=True)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True)


def render_filter_chips(chips: list[str]) -> None:
    if not chips:
        return
    pills = " ".join(
        f"<span style='display:inline-block;padding:3px 10px;margin:2px 4px 6px 0;"
        f"border-radius:12px;background:#E2E8F0;color:#0F172A;font-size:0.82rem;font-weight:600;'>"
        f"{c}</span>"
        for c in chips
    )
    st.markdown(pills, unsafe_allow_html=True)


def render_kpi_row(result: AnalyticsResult) -> None:
    kpi = result.kpi_summary
    if not kpi:
        return
    c1, c2, c3, c4, c5 = st.columns(5)

    fact = kpi.get("fact_qty", 0)
    plan = kpi.get("plan_qty", 0)
    dev = kpi.get("plan_dev_pct")
    dr = kpi.get("defect_rate_pct")
    util = kpi.get("utilization_pct")
    dt_min = kpi.get("downtime_min", 0)

    delta_fact = kpi.get("delta_fact_pct")
    c1.metric(
        "Факт / План",
        f"{fact:,} / {plan:,}".replace(",", " "),
        delta=f"{delta_fact:+.1f}% к пред." if delta_fact is not None else None,
    )
    c2.metric(
        "Отклонение от плана",
        f"{dev:+.1f}%" if dev is not None else "н/д",
        delta=f"{dev:+.1f}%" if dev is not None else None,
    )
    c3.metric("Доля брака", f"{dr:.1f}%" if dr is not None else "н/д")
    c4.metric("Загрузка станков", f"{util:.1f}%" if util is not None else "н/д")
    c5.metric("Простои всего", f"{dt_min} мин")


def render_csv_download(df: pd.DataFrame, key: str) -> None:
    if not df.empty:
        st.download_button(
            "Скачать таблицу (CSV)",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="bi_report.csv",
            mime="text/csv",
            key=key,
        )


def render_charts_block(result: AnalyticsResult, key_prefix: str) -> None:
    figs = build_charts(result)
    if len(figs) == 1:
        st.plotly_chart(figs[0][1], use_container_width=True, key=f"{key_prefix}_0")
    elif len(figs) == 2:
        if any(k == "hourly_line_downtime" for k, _ in figs):
            for c_idx, (_, fig) in enumerate(figs):
                st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_{c_idx}")
        else:
            col_l, col_r = st.columns(2)
            col_l.plotly_chart(figs[0][1], use_container_width=True, key=f"{key_prefix}_0")
            col_r.plotly_chart(figs[1][1], use_container_width=True, key=f"{key_prefix}_1")


def render_debug_expander(entry: dict[str, Any]) -> None:
    result: AnalyticsResult = entry["result"]
    timing: ParseTiming = entry["timing"]
    patch_dict: dict[str, Any] = entry["patch"]
    rep_val: ReportValidation | None = entry.get("report_validation")

    mode_badge = "regex/gate (без LLM)" if timing.skipped_llm else ("кэш" if timing.cache_hit else LLM_MODEL)
    rep_suffix = ""
    if rep_val is not None:
        rep_mode = (
            "шаблон (валидатор)"
            if rep_val.used_fallback
            else ("LLM-кэш" if rep_val.cache_hit else "LLM-отчёт OK")
        )
        rep_suffix = f" · отчёт: {rep_val.duration_ms:.0f} мс ({rep_mode})"

    with st.expander(
        f"🔍 Детали разбора (JSON + SQL) · парсер: {timing.total_ms:.0f} мс ({mode_badge}){rep_suffix}",
        expanded=False,
    ):
        t1, t2, t3 = st.tabs(["QuerySpec (JSON)", "Эквивалентный SQL", "SpecPatch & Телеметрия"])
        with t1:
            st.json(json.loads(result.query_spec.model_dump_json()))
        with t2:
            if result.equivalent_sql:
                st.code(result.equivalent_sql, language="sql")
            else:
                st.caption("SQL не формировался (запрос отклонён до выборки).")
        with t3:
            st.caption(
                f"Parser: total={timing.total_ms:.0f} мс | load={timing.load_ms:.0f} мс | "
                f"prompt_eval={timing.prompt_eval_ms:.0f} мс | eval={timing.eval_ms:.0f} мс ({timing.eval_count} tok)"
            )
            if rep_val is not None:
                st.caption(
                    f"Reporter: duration={rep_val.duration_ms:.0f} мс | valid={rep_val.is_valid} | "
                    f"fallback={rep_val.used_fallback} | reason={rep_val.fallback_reason or '—'}"
                )
            st.json(patch_dict)


def render_full_turn(entry: dict[str, Any], idx: int) -> None:
    result: AnalyticsResult = entry["result"]
    render_filter_chips(result.filter_chips)

    if not result.has_data:
        if result.query_spec.mode == "unsupported":
            st.warning(result.error_message or "Запрос вне предметной области.")
        else:
            st.info(result.error_message or "По заданным фильтрам данные не найдены.")
        render_debug_expander(entry)
        return

    render_kpi_row(result)
    df_full = format_result_dataframe(result)
    render_styled_table(df_full)
    render_csv_download(df_full, key=f"csv_{idx}")
    render_charts_block(result, key_prefix=f"chart_{idx}")

    st.markdown("### Выводы и рекомендации")
    st.markdown(entry["report_md"])
    rep_val: ReportValidation | None = entry.get("report_validation")
    if rep_val and rep_val.used_fallback:
        st.caption(
            f"ℹ️ Сработала автопроверка чисел ({rep_val.fallback_reason}) — выведен точный расчётный отчёт."
        )
    render_debug_expander(entry)


def render_collapsed_turn(entry: dict[str, Any], idx: int) -> None:
    """Прошлые ответы свёрнуты без тяжёлой перерисовки графиков на каждом rerun."""
    result: AnalyticsResult = entry["result"]
    chips_str = " · ".join(result.filter_chips[:4]) if result.filter_chips else "без фильтров"
    safe_q = re.sub(r"[*_\[\]]", "", str(entry["query"]))
    with st.expander(f"Ответ #{idx + 1}: {safe_q}  ({chips_str})", expanded=False):
        if not result.has_data:
            st.info(result.error_message or "Нет данных")
        else:
            render_kpi_row(result)
            st.markdown(entry["report_md"])
            render_styled_table(format_result_dataframe(result))
        render_debug_expander(entry)


# ==========================================
# Инициализация состояния и бэкенда
# ==========================================
store, engine, catalog = load_backend()
try:
    _w_ms = _warm_llm(LLM_MODEL)
    llm_ok, llm_status_msg = True, f"Модель прогрета за {_w_ms:.0f} мс"
except Exception as exc:
    llm_ok, llm_status_msg = False, str(exc)

if "history" not in st.session_state:
    st.session_state.history = []
if "prev_spec" not in st.session_state:
    st.session_state.prev_spec: QuerySpec | None = None
if "pending_query" not in st.session_state:
    st.session_state.pending_query: str | None = None


# ==========================================
# Боковая панель
# ==========================================
with st.sidebar:
    st.title("🏭 BI-ассистент цеха")
    st.caption("Закрытый контур · 100% Offline · Локальная LLM")

    if llm_ok:
        st.success(f"Ollama активна: `{LLM_MODEL}`")
    else:
        st.error(f"Ollama недоступна ({OLLAMA_HOST}): {llm_status_msg}")

    st.markdown(
        f"**Якорь данных:** `{AS_OF.strftime('%d.%m.%Y %H:%M')}`  \n"
        f"**Витрина:** {store.shifts['work_date'].nunique()} дн. · {len(store.shifts)} смен · {len(store.machines)} станков  \n"
        f"**Кэш LLM:** `{'ON' if ENABLE_LLM_CACHE else 'OFF'}`"
    )

    st.divider()
    with st.expander("База данных (SQLite)", expanded=False):
        _active_db = get_active_db_path()
        _is_custom_db = Path(_active_db).resolve() != Path(DB_PATH).resolve()
        _db_kind = "пользовательская" if _is_custom_db else "эталонная"
        st.caption(f"Файл: `{Path(_active_db).name}` ({_db_kind})")
        _up_db = st.file_uploader(
            "Подставить свою БД (.db / .sqlite)", type=["db", "sqlite", "sqlite3"], key="custom_db_upload"
        )
        if _up_db is not None:
            _raw_db = _up_db.getvalue()
            _sig = f"{_up_db.name}:{len(_raw_db)}:{hashlib.md5(_raw_db).hexdigest()[:8]}"
            if st.session_state.get("custom_db_sig") != _sig:
                _dst_dir = Path(os.environ.get("BI_RUNTIME_DIR", ".")) / "data"
                _dst_dir.mkdir(parents=True, exist_ok=True)
                _dst_db = _dst_dir / "_custom_uploaded.db"
                _dst_db.write_bytes(_raw_db)
                _ok_db, _msg_db = validate_sqlite_db(_dst_db)
                if _ok_db:
                    os.environ["BI_DB_PATH"] = str(_dst_db)
                    st.session_state["custom_db_sig"] = _sig
                    st.session_state.prev_spec = None
                    st.session_state.history = []
                    st.rerun()
                else:
                    _dst_db.unlink(missing_ok=True)
                    st.error(f"БД отклонена: {_msg_db}")
        if _is_custom_db and st.button("Вернуть эталонную БД", use_container_width=True):
            os.environ.pop("BI_DB_PATH", None)
            st.session_state.pop("custom_db_sig", None)
            st.session_state.prev_spec = None
            st.session_state.history = []
            st.rerun()
    st.divider()
    st.subheader("Сценарии из ТЗ")
    demo_queries = [
        "Покажи, где выпуск сильно отстаёт от плана и какой там процент брака за последние 5 смен",
        "Покажи только ночные смены",
        "Выведи топ-3 станка по доле брака",
        "Сравни с прошлой неделей",
        "Покажи простои длиннее 30 минут с причиной",
        "Покажи почасовую динамику выпуска в смене 3 на станке S-102",
        "Разбивка брака по причинам за 2 недели",
        "Какая загрузка оборудования за последнюю неделю?",
    ]
    for q_idx, q_text in enumerate(demo_queries):
        if st.button(q_text, key=f"demo_btn_{q_idx}", use_container_width=True):
            st.session_state.pending_query = q_text

    st.divider()
    col_r1, col_r2 = st.columns(2)
    if col_r1.button("🔄 Сбросить фильтры", use_container_width=True):
        st.session_state.prev_spec = None
        st.toast("Контекст фильтров сброшен — следующий запрос пойдёт с нуля.")
    if col_r2.button("🗑️ Очистить чат", use_container_width=True):
        st.session_state.history = []
        st.session_state.prev_spec = None
        st.rerun()


# ==========================================
# Основная область чата
# ==========================================
st.header("Интеллектуальная BI-аналитика производственного цеха")

if st.session_state.prev_spec is not None:
    active_chips = engine._build_filter_chips(st.session_state.prev_spec)
    st.caption("Текущий активный контекст диалога (уточняющие вопросы применяются поверх него):")
    render_filter_chips(active_chips)

typed_query = st.chat_input("Задайте вопрос по цеху (например: «где выпуск отстаёт от плана за 5 смен?»)")
user_query = st.session_state.pending_query or typed_query
st.session_state.pending_query = None

total_turns = len(st.session_state.history)
for i, entry in enumerate(st.session_state.history):
    if user_query or i < total_turns - 1:
        render_collapsed_turn(entry, i)
    else:
        with st.chat_message("user"):
            st.markdown(entry["query"])
        with st.chat_message("assistant"):
            render_full_turn(entry, i)


if user_query:
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        try:
            # Шаг 1–2: Парсинг и мгновенный расчёт в Python
            with st.status("Обработка запроса...", expanded=True) as status:
                status.write("1/2 Разбор запроса...")
                spec, patch, timing = parse_query(
                    user_query, prev_spec=st.session_state.prev_spec, catalog=catalog, model=LLM_MODEL
                )
                status.write("2/2 Расчёт показателей в Pandas...")
                result = engine.execute(spec)
                if spec.mode != "unsupported" and result.has_data:
                    st.session_state.prev_spec = spec
                status.update(
                    label=f"Расчёт готов ({timing.total_ms:.0f} мс)", state="complete", expanded=False
                )

            # Шаг 3: Если нет данных или unsupported — выводим сразу без Блока 1b
            if not result.has_data:
                entry = {
                    "query": user_query,
                    "result": result,
                    "patch": patch.model_dump(exclude_none=True),
                    "timing": timing,
                    "report_md": result.fallback_report_md,
                    "report_validation": None,
                }
                st.session_state.history.append(entry)
                st.rerun()

            # Шаг 4: Мгновенно показываем чипы, KPI, таблицу и графики (ДО вызова Блока 1b!)
            render_filter_chips(result.filter_chips)
            render_kpi_row(result)
            df_live = format_result_dataframe(result)
            render_styled_table(df_live)
            render_csv_download(df_live, key=f"live_csv_{total_turns}")
            render_charts_block(result, key_prefix=f"live_chart_{total_turns}")

            # Шаг 5: Стриминг гибридного отчёта + валидатор чисел
            st.markdown("### Выводы и рекомендации")
            facts_header = build_instant_facts_header(result)
            st.markdown(facts_header)

            stream_placeholder = st.empty()
            gen, rep_meta = stream_llm_narrative(result, model=LLM_MODEL)
            with stream_placeholder.container():
                st.write_stream(gen)

            rep_val: ReportValidation = rep_meta["validation"]
            if rep_val.is_valid:
                final_report_md = (
                    f"{facts_header}\n\n**Анализ и рекомендации (LLM):** {rep_meta['full_text']}"
                )
            else:
                final_report_md = result.fallback_report_md
                stream_placeholder.markdown(final_report_md)
                st.info(
                    f"Автопроверка отчёта: текст LLM отклонён ({rep_val.fallback_reason}), показан точный расчётный отчёт."
                )

            entry = {
                "query": user_query,
                "result": result,
                "patch": patch.model_dump(exclude_none=True),
                "timing": timing,
                "report_md": final_report_md,
                "report_validation": rep_val,
            }
            st.session_state.history.append(entry)
            st.rerun()

        except Exception as exc:
            st.error(f"Ошибка при обработке запроса: {exc}")
