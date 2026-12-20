import math
import re
import sqlite3
from collections.abc import Sequence
from datetime import timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd

from config import (
    DB_PATH,
    DOWNTIME_CAUSE_SHARE,
    HIGH_DEFECT_THRESHOLD_PCT,
    STRONG_LAG_THRESHOLD_PCT,
    get_active_db_path,
)
from schemas import AnalyticsResult, ProblemFact, QuerySpec

SHIFT_TYPE_RU = {"day": "день", "night": "ночь"}
SHIFT_TYPE_LABEL_RU = {"day": "Дневные смены", "night": "Ночные смены"}
ORDER_STATUS_RU = {"active": "Активные заказы", "completed": "Завершённые заказы"}
PERIOD_UNIT_RU = {
    "shift": "смен",
    "day": "дн.",
    "week": "нед.",
    "month": "мес.",
    "yesterday": "Вчера",
    "last_night": "Прошлая ночь",
}


def safe_div_pct(num: float, den: float, decimals: int = 1) -> float | None:
    """Безопасное деление в проценты: при нулевом знаменателе строго None, а не 0."""
    if den is None or num is None or den == 0 or math.isnan(den) or math.isnan(num):
        return None
    return round(float(num) / float(den) * 100.0, decimals)


def _to_native(val: Any) -> Any:
    """Рекурсивно конвертирует numpy/pandas скаляры и NaN в нативные Python-типы."""
    if val is None:
        return None
    if isinstance(val, (np.floating, float)):
        return None if math.isnan(float(val)) else float(val)
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, pd.Timestamp):
        return val.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(val, dict):
        return {str(k): _to_native(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_to_native(v) for v in val]
    return val


class FactoryDataStore:
    """In-memory хранилище всех 6 таблиц цеха (загружается один раз при старте)."""

    def __init__(self, db_path: str | None = None):
        db_path = db_path or get_active_db_path()
        self.db_path = db_path
        conn = sqlite3.connect(db_path)
        try:
            self.machines = pd.read_sql("SELECT * FROM machines", conn)
            self.shifts = pd.read_sql("SELECT * FROM shifts ORDER BY shift_id", conn)
            self.orders = pd.read_sql("SELECT * FROM orders", conn)
            self.production = pd.read_sql("SELECT * FROM production_hourly", conn)
            self.downtimes = pd.read_sql("SELECT * FROM downtimes", conn)
            self.incidents = pd.read_sql("SELECT * FROM incidents", conn)
        finally:
            conn.close()

        # Предвычисляем datetime-колонки и сквозные джойны для быстрого фильтрования
        self.shifts["start_dt"] = pd.to_datetime(self.shifts["start_ts"])
        self.shifts["end_dt"] = pd.to_datetime(self.shifts["end_ts"])
        self._shift_by_id = self.shifts.set_index("shift_id").to_dict("index")
        self._shift_by_start = dict(zip(self.shifts["start_dt"], self.shifts["shift_id"]))

        self.prod_full = (
            self.production.merge(self.machines, on="machine_id", how="left")
            .merge(
                self.shifts[["shift_id", "work_date", "shift_no_in_day", "shift_type", "start_ts", "end_ts"]],
                on="shift_id",
                how="left",
            )
            .merge(
                self.orders[["order_id", "product_name", "status"]].rename(
                    columns={"status": "order_status"}
                ),
                on="order_id",
                how="left",
            )
        )
        self.prod_full["ts_dt"] = pd.to_datetime(self.prod_full["timestamp"])

        self.dt_full = self.downtimes.merge(self.machines, on="machine_id", how="left").merge(
            self.shifts[["shift_id", "work_date", "shift_type"]],
            on="shift_id",
            how="left",
        )
        self.dt_full["loss_qty"] = self.dt_full["duration_min"] * self.dt_full["rate_per_hour"] / 60.0


class AnalyticsEngine:
    """Блок 2: детерминированный расчётный движок, атрибуция причин и рендер SQL."""

    def __init__(self, store: FactoryDataStore | None = None, db_path: str = DB_PATH):
        self.store = store or FactoryDataStore(db_path)

    # ------------------------------------------------------------------
    # Вспомогательные методы: подписи смен, чипы, метрики, фильтрация
    # ------------------------------------------------------------------
    def _build_shift_labels(self, spec: QuerySpec) -> dict[int, str]:
        """Строит человекочитаемые подписи смен в окне без утечки сквозного shift_id."""
        inv_map = {sid: win_no for win_no, sid in spec.shift_window_map.items()}
        if not inv_map:
            inv_map = {sid: idx + 1 for idx, sid in enumerate(sorted(spec.active_shift_ids))}

        labels: dict[int, str] = {}
        for sid, win_no in inv_map.items():
            info = self.store._shift_by_id.get(sid)
            if info:
                d_str = pd.Timestamp(info["work_date"]).strftime("%d.%m")
                st_ru = SHIFT_TYPE_RU.get(info["shift_type"], info["shift_type"])
                labels[sid] = f"Смена {win_no} ({d_str}, {st_ru})"
            else:
                labels[sid] = f"Смена {win_no}"
        return labels

    def _build_filter_chips(self, spec: QuerySpec) -> list[str]:
        chips: list[str] = []
        if spec.period_unit in ("yesterday", "last_night"):
            chips.append(PERIOD_UNIT_RU[spec.period_unit])
        else:
            chips.append(
                f"Последние {spec.period_n} {PERIOD_UNIT_RU.get(spec.period_unit, spec.period_unit)}"
            )

        if spec.focus_shift_no is not None:
            chips.append(f"Смена {spec.focus_shift_no} в окне")
        if spec.shift_type != "all":
            chips.append(SHIFT_TYPE_LABEL_RU[spec.shift_type])
        if spec.workshops:
            chips.append(", ".join(spec.workshops))
        if spec.lines:
            chips.append(", ".join(spec.lines))
        if spec.machines:
            chips.append(", ".join(spec.machines))
        if spec.order_status != "all":
            chips.append(ORDER_STATUS_RU[spec.order_status])
        if spec.min_downtime_min is not None:
            chips.append(f"Простои ≥ {spec.min_downtime_min} мин")
        if spec.only_lagging:
            chips.append(f"Акцент: отставание ≤ {STRONG_LAG_THRESHOLD_PCT:.0f}%")
        if spec.compare_with == "prev_week":
            chips.append("Сравнение с прошлым периодом")
        elif spec.compare_with == "shift_types":
            chips.append("День vs Ночь")
        if spec.top_n is not None:
            chips.append(f"Топ-{spec.top_n}")
        return chips

    def _filter_frames(
        self,
        spec: QuerySpec,
        shift_ids: list[int],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if not shift_ids:
            return self.store.prod_full.iloc[0:0].copy(), self.store.dt_full.iloc[0:0].copy()

        p = self.store.prod_full[self.store.prod_full["shift_id"].isin(shift_ids)].copy()
        d = self.store.dt_full[self.store.dt_full["shift_id"].isin(shift_ids)].copy()

        if spec.workshops:
            p = p[p["workshop"].isin(spec.workshops)]
            d = d[d["workshop"].isin(spec.workshops)]
        if spec.lines:
            p = p[p["line"].isin(spec.lines)]
            d = d[d["line"].isin(spec.lines)]
        if spec.machines:
            p = p[p["machine_id"].isin(spec.machines)]
            d = d[d["machine_id"].isin(spec.machines)]
        if spec.order_status != "all":
            p = p[p["order_status"] == spec.order_status]
            # Синхронизируем простои с отфильтрованными парами (shift_id, machine_id)
            valid_pairs = p[["shift_id", "machine_id"]].drop_duplicates()
            d = d.merge(valid_pairs, on=["shift_id", "machine_id"], how="inner")

        return p, d

    def _compute_kpi(self, prod: pd.DataFrame, dt: pd.DataFrame) -> dict[str, Any]:
        if prod.empty:
            return {}
        plan = int(prod["plan_qty"].sum())
        fact = int(prod["fact_qty"].sum())
        defect = int(prod["defect_qty"].sum())
        run_min = int(prod["run_minutes"].sum())
        total_hours = len(prod)
        downtime_min = int(dt["duration_min"].sum()) if not dt.empty else 0
        unplanned_dt_min = int(dt[dt["is_planned"] == 0]["duration_min"].sum()) if not dt.empty else 0

        return _to_native(
            {
                "plan_qty": plan,
                "fact_qty": fact,
                "defect_qty": defect,
                "plan_dev_pct": safe_div_pct(fact - plan, plan),
                "defect_rate_pct": safe_div_pct(defect, fact + defect),
                "utilization_pct": safe_div_pct(run_min, total_hours * 60),
                "downtime_min": downtime_min,
                "unplanned_downtime_min": unplanned_dt_min,
                "shifts_count": int(prod["shift_id"].nunique()),
                "machines_count": int(prod["machine_id"].nunique()),
            }
        )

    def _aggregate_downtime_events(
        self,
        dt: pd.DataFrame,
        shift_labels: dict[int, str],
        min_downtime_min: int | None = None,
    ) -> list[dict[str, Any]]:
        """Склеивает порезанные по часам фрагменты простоя обратно в физические события по event_group_id."""
        if dt.empty:
            return []

        inc_by_group = (
            self.store.incidents.groupby("event_group_id", as_index=False)
            .first()
            .set_index("event_group_id")
            .to_dict("index")
        )

        grouped = (
            dt.sort_values("start_ts")
            .groupby("event_group_id", as_index=False)
            .agg(
                shift_id=("shift_id", "first"),
                machine_id=("machine_id", "first"),
                workshop=("workshop", "first"),
                line=("line", "first"),
                start_ts=("start_ts", "min"),
                end_ts=("end_ts", "max"),
                duration_min=("duration_min", "sum"),
                reason=("reason", "first"),
                is_planned=("is_planned", "first"),
                loss_qty=("loss_qty", "sum"),
            )
        )

        if min_downtime_min is not None:
            grouped = grouped[grouped["duration_min"] >= min_downtime_min]

        grouped = grouped.sort_values(["duration_min", "start_ts"], ascending=[False, False])

        events: list[dict[str, Any]] = []
        for _, r in grouped.iterrows():
            egid = int(r["event_group_id"])
            inc = inc_by_group.get(egid)
            st_dt = pd.Timestamp(r["start_ts"])
            en_dt = pd.Timestamp(r["end_ts"])
            events.append(
                _to_native(
                    {
                        "event_group_id": egid,
                        "shift_id": int(r["shift_id"]),
                        "shift_label": shift_labels.get(int(r["shift_id"]), f"Смена #{int(r['shift_id'])}"),
                        "machine_id": str(r["machine_id"]),
                        "workshop": str(r["workshop"]),
                        "line": str(r["line"]),
                        "start_ts": str(r["start_ts"]),
                        "end_ts": str(r["end_ts"]),
                        "interval": f"{st_dt.strftime('%d.%m %H:%M')}–{en_dt.strftime('%H:%M')}",
                        "duration_min": int(r["duration_min"]),
                        "reason": str(r["reason"]),
                        "type": "Плановый" if int(r["is_planned"]) == 1 else "Внеплановый",
                        "is_planned": int(r["is_planned"]),
                        "loss_qty": round(float(r["loss_qty"]), 1),
                        "incident": inc["description"] if inc else "—",
                        "recommended_action": inc["recommended_action"] if inc else None,
                    }
                )
            )
        return events

    def _compute_hourly_series(
        self,
        prod: pd.DataFrame,
        dt: pd.DataFrame,
        shift_labels: dict[int, str],
    ) -> list[dict[str, Any]]:
        """
        Почасовая динамика с оконными функциями cumsum (внутри смены) и rolling(3).
        Группировка строго по (shift_id, timestamp) ДО применения оконных функций.
        """
        if prod.empty:
            return []

        hourly = (
            prod.groupby(["shift_id", "timestamp", "shift_type"], as_index=False)
            .agg(
                plan_qty=("plan_qty", "sum"),
                fact_qty=("fact_qty", "sum"),
                defect_qty=("defect_qty", "sum"),
                run_minutes=("run_minutes", "sum"),
                machine_hours=("machine_id", "count"),
            )
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        if not dt.empty:
            dt_h = (
                dt.groupby(["shift_id", "hour_ts"], as_index=False)
                .agg(
                    downtime_min=("duration_min", "sum"),
                    downtime_reasons=("reason", lambda s: ", ".join(dict.fromkeys(s))),
                )
                .rename(columns={"hour_ts": "timestamp"})
            )
            hourly = hourly.merge(dt_h, on=["shift_id", "timestamp"], how="left")
            hourly["downtime_min"] = hourly["downtime_min"].fillna(0).astype(int)
            hourly["downtime_reasons"] = hourly["downtime_reasons"].fillna("")
        else:
            hourly["downtime_min"] = 0
            hourly["downtime_reasons"] = ""

        # Оконные функции: cumsum внутри каждой смены, rolling(3) по хронологии внутри смены
        hourly["cum_plan_qty"] = hourly.groupby("shift_id")["plan_qty"].cumsum()
        hourly["cum_fact_qty"] = hourly.groupby("shift_id")["fact_qty"].cumsum()
        hourly["rolling_3h_fact"] = (
            hourly.groupby("shift_id")["fact_qty"]
            .transform(lambda s: s.rolling(3, min_periods=1).mean())
            .round(1)
        )

        rows: list[dict[str, Any]] = []
        for _, r in hourly.iterrows():
            sid = int(r["shift_id"])
            fact = int(r["fact_qty"])
            plan = int(r["plan_qty"])
            defect = int(r["defect_qty"])
            rows.append(
                _to_native(
                    {
                        "shift_id": sid,
                        "shift_label": shift_labels.get(sid, f"Смена #{sid}"),
                        "shift_type": str(r["shift_type"]),
                        "timestamp": str(r["timestamp"]),
                        "plan_qty": plan,
                        "fact_qty": fact,
                        "defect_qty": defect,
                        "plan_dev_pct": safe_div_pct(fact - plan, plan),
                        "defect_rate_pct": safe_div_pct(defect, fact + defect),
                        "utilization_pct": safe_div_pct(int(r["run_minutes"]), int(r["machine_hours"]) * 60),
                        "cum_plan_qty": int(r["cum_plan_qty"]),
                        "cum_fact_qty": int(r["cum_fact_qty"]),
                        "rolling_3h_fact": float(r["rolling_3h_fact"]),
                        "downtime_min": int(r["downtime_min"]),
                        "downtime_reasons": str(r["downtime_reasons"]),
                    }
                )
            )
        return rows

    def _group_metrics(
        self,
        prod: pd.DataFrame,
        dt: pd.DataFrame,
        group_by: Sequence[str],
        shift_labels: dict[int, str],
    ) -> pd.DataFrame:
        """Агрегирует производственные показатели строго через взвешенные суммы."""
        if prod.empty:
            return pd.DataFrame()

        # Особый случай: структура брака по причинам (% от общего объёма брака)
        if group_by == ["defect_reason"]:
            def_df = prod[(prod["defect_qty"] > 0) & (prod["defect_reason"] != "none")]
            if def_df.empty:
                return pd.DataFrame()
            agg = def_df.groupby("defect_reason", as_index=False).agg(
                defect_qty=("defect_qty", "sum"),
                affected_hours=("id", "count"),
                machines_count=("machine_id", "nunique"),
            )
            total_def = int(agg["defect_qty"].sum())
            agg["defect_share_pct"] = agg["defect_qty"].apply(lambda x: safe_div_pct(x, total_def))
            agg["label"] = agg["defect_reason"]
            return agg

        col_map = {
            "shift": "shift_id",
            "shift_type": "shift_type",
            "day": "work_date",
            "workshop": "workshop",
            "line": "line",
            "machine": "machine_id",
        }
        group_cols = [col_map[g] for g in group_by if g in col_map]
        if not group_cols:
            group_cols = ["shift_id", "workshop"]

        agg = prod.groupby(group_cols, as_index=False).agg(
            plan_qty=("plan_qty", "sum"),
            fact_qty=("fact_qty", "sum"),
            defect_qty=("defect_qty", "sum"),
            run_minutes=("run_minutes", "sum"),
            hours_count=("id", "count"),
        )

        # Джойн простоев по тем же ключам группировки
        if not dt.empty:
            dt_agg = dt.groupby(group_cols, as_index=False).agg(
                downtime_min=("duration_min", "sum"),
                downtime_loss_qty=("loss_qty", "sum"),
            )
            agg = agg.merge(dt_agg, on=group_cols, how="left")
            agg["downtime_min"] = agg["downtime_min"].fillna(0).astype(int)
            agg["downtime_loss_qty"] = agg["downtime_loss_qty"].fillna(0.0).round(1)
        else:
            agg["downtime_min"] = 0
            agg["downtime_loss_qty"] = 0.0

        agg["plan_dev_pct"] = [safe_div_pct(f - p, p) for f, p in zip(agg["fact_qty"], agg["plan_qty"])]
        agg["defect_rate_pct"] = [safe_div_pct(d, f + d) for f, d in zip(agg["fact_qty"], agg["defect_qty"])]
        agg["utilization_pct"] = [
            safe_div_pct(rm, hc * 60) for rm, hc in zip(agg["run_minutes"], agg["hours_count"])
        ]

        # Человекочитаемая метка строки (без сырых shift_id)
        def _make_label(row: pd.Series) -> str:
            parts: list[str] = []
            for g in group_by:
                if g == "shift":
                    parts.append(shift_labels.get(int(row["shift_id"]), f"Смена #{int(row['shift_id'])}"))
                elif g == "shift_type":
                    parts.append(SHIFT_TYPE_LABEL_RU.get(str(row["shift_type"]), str(row["shift_type"])))
                elif g == "day":
                    parts.append(pd.Timestamp(row["work_date"]).strftime("%d.%m.%Y"))
                elif g == "workshop":
                    parts.append(str(row["workshop"]))
                elif g == "line":
                    parts.append(str(row["line"]))
                elif g == "machine":
                    parts.append(str(row["machine_id"]))
            return ", ".join(parts)

        agg["label"] = agg.apply(_make_label, axis=1)
        if "shift_id" in agg.columns:
            agg["shift_label"] = agg["shift_id"].map(
                lambda sid: shift_labels.get(int(sid), f"Смена #{int(sid)}")
            )
        if "shift_type" in agg.columns:
            agg["shift_type_label"] = agg["shift_type"].map(
                lambda st: SHIFT_TYPE_LABEL_RU.get(str(st), str(st))
            )
        return agg

    # ------------------------------------------------------------------
    # Baseline (предыдущие 7 дней того же shift_type) и prev_week сравнение
    # ------------------------------------------------------------------
    def _compute_baseline(self, spec: QuerySpec) -> dict[str, Any]:
        if not spec.active_shift_ids:
            return {}
        active_shifts = self.store.shifts[self.store.shifts["shift_id"].isin(spec.active_shift_ids)]
        if active_shifts.empty:
            return {}

        min_start = active_shifts["start_dt"].min()
        base_start = min_start - timedelta(days=7)
        base_shifts = self.store.shifts[
            (self.store.shifts["start_dt"] >= base_start) & (self.store.shifts["start_dt"] < min_start)
        ]
        if spec.shift_type != "all":
            base_shifts = base_shifts[base_shifts["shift_type"] == spec.shift_type]

        base_ids = base_shifts["shift_id"].astype(int).tolist()
        if not base_ids:
            return {"available": False}

        p_base, d_base = self._filter_frames(spec, base_ids)
        kpi = self._compute_kpi(p_base, d_base)
        kpi["available"] = bool(kpi)
        kpi["period_desc"] = (
            f"пред. 7 дн. ({base_start.strftime('%d.%m')}–{(min_start - timedelta(hours=1)).strftime('%d.%m')})"
        )
        return _to_native(kpi)

    def _resolve_comparison_shifts(self, spec: QuerySpec) -> tuple[list[int], int]:
        """
        Резолвит предыдущий период для compare_with='prev_week':
        - окно <= 7 дней -> сдвиг ровно на -7 дней (сохраняет shift_type и день недели);
        - окно > 7 дней -> сдвиг на длину окна (исключает самопересечение).
        """
        active_df = self.store.shifts[self.store.shifts["shift_id"].isin(spec.active_shift_ids)]
        if active_df.empty:
            return [], 7

        span_hours = (active_df["end_dt"].max() - active_df["start_dt"].min()).total_seconds() / 3600.0
        span_days = max(1, math.ceil(span_hours / 24.0))
        offset_days = 7 if span_days <= 7 else span_days
        offset = timedelta(days=offset_days)

        prev_ids: list[int] = []
        for dt_start in active_df["start_dt"]:
            target = dt_start - offset
            if target in self.store._shift_by_start:
                prev_ids.append(int(self.store._shift_by_start[target]))

        return sorted(set(prev_ids)), offset_days

    # ------------------------------------------------------------------
    # Детерминированная атрибуция причин (top_problems)
    # ------------------------------------------------------------------
    def _extract_top_problems(
        self,
        spec: QuerySpec,
        agg_df: pd.DataFrame,
        dt: pd.DataFrame,
        shift_labels: dict[int, str],
    ) -> list[ProblemFact]:
        if agg_df.empty or spec.group_by == ["defect_reason"]:
            return []

        # Берём до 3 самых проблемных строк сверху уже отсортированной таблицы
        if spec.intent == "plan_fact" and {"plan_dev_pct", "defect_rate_pct"}.issubset(agg_df.columns):
            prob_mask = (
                agg_df["plan_dev_pct"].notna() & (agg_df["plan_dev_pct"] <= STRONG_LAG_THRESHOLD_PCT)
            ) | (agg_df["defect_rate_pct"].notna() & (agg_df["defect_rate_pct"] >= HIGH_DEFECT_THRESHOLD_PCT))
            candidates = agg_df[prob_mask].head(3)
        else:
            candidates = agg_df.head(3)
        col_map = {
            "shift": "shift_id",
            "shift_type": "shift_type",
            "day": "work_date",
            "workshop": "workshop",
            "line": "line",
            "machine": "machine_id",
        }
        group_cols = [col_map[g] for g in spec.group_by if g in col_map]

        inc_df = self.store.incidents
        problems: list[ProblemFact] = []

        for _, row in candidates.iterrows():
            plan = int(row.get("plan_qty", 0))
            fact = int(row.get("fact_qty", 0))
            plan_dev = _to_native(row.get("plan_dev_pct"))
            defect_rate = _to_native(row.get("defect_rate_pct"))
            dt_min = int(row.get("downtime_min", 0))
            dt_loss = float(row.get("downtime_loss_qty", 0.0))

            # Фильтруем простои, относящиеся именно к этой группе
            sub_dt = dt
            for col in group_cols:
                if col in sub_dt.columns:
                    sub_dt = sub_dt[sub_dt[col] == row[col]]

            plan_gap = max(0, plan - fact)
            caused_by_dt = bool(plan_gap > 0 and (dt_loss / plan_gap) >= DOWNTIME_CAUSE_SHARE)

            primary_cause: str | None = None
            incident_note: str | None = None
            rec_action: str | None = None
            top_machine: str | None = None
            top_interval: str | None = None

            if not sub_dt.empty:
                # Доминирующая причина простоя по суммарной длительности
                unplanned = sub_dt[sub_dt["is_planned"] == 0]
                src_dt = unplanned if not unplanned.empty else sub_dt
                top_reason = (
                    src_dt.groupby("reason")["duration_min"].sum().sort_values(ascending=False).index[0]
                )
                primary_cause = str(top_reason)
                ev_grp = (
                    src_dt.sort_values("start_ts")
                    .groupby("event_group_id", as_index=False)
                    .agg(
                        machine_id=("machine_id", "first"),
                        start_ts=("start_ts", "min"),
                        end_ts=("end_ts", "max"),
                        duration_min=("duration_min", "sum"),
                    )
                    .sort_values("duration_min", ascending=False)
                )
                if not ev_grp.empty:
                    best_ev = ev_grp.iloc[0]
                    top_machine = str(best_ev["machine_id"])
                    top_interval = f"{pd.Timestamp(best_ev['start_ts']).strftime('%H:%M')}–{pd.Timestamp(best_ev['end_ts']).strftime('%H:%M')}"

                # Подтягиваем самый тяжёлый инцидент СТРОГО по downtime_id из этой группы
                dt_ids = src_dt["downtime_id"].unique().tolist()
                rel_inc = inc_df[inc_df["downtime_id"].isin(dt_ids)].copy()
                if not rel_inc.empty:
                    sev_rank = {"high": 0, "medium": 1, "low": 2}
                    rel_inc["_sev"] = rel_inc["severity"].map(sev_rank).fillna(3)
                    top_inc = rel_inc.sort_values(["_sev", "timestamp"]).iloc[0]
                    incident_note = str(top_inc["description"])
                    rec_action = str(top_inc["recommended_action"])

            problems.append(
                ProblemFact(
                    entity_label=str(row["label"]),
                    plan_dev_pct=plan_dev,
                    defect_rate_pct=defect_rate,
                    downtime_min=dt_min,
                    downtime_loss_qty=round(dt_loss, 1),
                    primary_cause=primary_cause,
                    caused_by_downtime=caused_by_dt,
                    incident_note=incident_note,
                    recommended_action=rec_action,
                    top_machine=top_machine,
                    top_interval=top_interval,
                )
            )
        return problems

    # ------------------------------------------------------------------
    # Рендер эквивалентного SQL (для спойлера в UI)
    # ------------------------------------------------------------------
    def _render_equivalent_sql(self, spec: QuerySpec) -> str:
        where_parts: list[str] = []
        if spec.active_shift_ids:
            ids_str = ", ".join(str(x) for x in spec.active_shift_ids)
            where_parts.append(f"p.shift_id IN ({ids_str})")
        if spec.shift_type != "all":
            where_parts.append(f"s.shift_type = '{spec.shift_type}'")
        if spec.workshops:
            vals = ", ".join(f"'{w}'" for w in spec.workshops)
            where_parts.append(f"m.workshop IN ({vals})")
        if spec.lines:
            vals = ", ".join(f"'{ln}'" for ln in spec.lines)
            where_parts.append(f"m.line IN ({vals})")
        if spec.machines:
            vals = ", ".join(f"'{m}'" for m in spec.machines)
            where_parts.append(f"p.machine_id IN ({vals})")
        if spec.order_status != "all":
            where_parts.append(f"o.status = '{spec.order_status}'")

        where_sql = "\n  AND ".join(where_parts) if where_parts else "1 = 1"

        if spec.intent == "downtime_events":
            having = (
                f"\nHAVING SUM(d.duration_min) >= {spec.min_downtime_min}" if spec.min_downtime_min else ""
            )
            dt_parts = [p for p in where_parts if not p.startswith("o.status")]
            dt_where = (
                "\n  AND ".join(dt_parts)
                .replace("p.shift_id", "d.shift_id")
                .replace("p.machine_id", "d.machine_id")
                or "1 = 1"
            )
            if spec.order_status != "all":
                dt_where += f"\n  AND EXISTS (SELECT 1 FROM production_hourly p JOIN orders o ON p.order_id = o.order_id WHERE p.shift_id = d.shift_id AND p.machine_id = d.machine_id AND o.status = '{spec.order_status}')"
            return (
                "SELECT d.event_group_id, d.machine_id, m.workshop, MIN(d.start_ts) AS start_ts,\n"
                "       MAX(d.end_ts) AS end_ts, SUM(d.duration_min) AS duration_min, d.reason\n"
                "FROM downtimes d\n"
                "JOIN machines m ON d.machine_id = m.machine_id\n"
                "JOIN shifts s ON d.shift_id = s.shift_id\n"
                f"WHERE {dt_where}\n"
                f"GROUP BY d.event_group_id, d.machine_id, m.workshop, d.reason{having}\n"
                "ORDER BY duration_min DESC;"
            )

        if spec.intent == "hourly":
            return (
                "SELECT p.shift_id, p.timestamp,\n"
                "       SUM(p.plan_qty) AS plan_qty, SUM(p.fact_qty) AS fact_qty,\n"
                "       SUM(SUM(p.plan_qty)) OVER (PARTITION BY p.shift_id ORDER BY p.timestamp) AS cum_plan_qty,\n"
                "       SUM(SUM(p.fact_qty)) OVER (PARTITION BY p.shift_id ORDER BY p.timestamp) AS cum_fact_qty,\n"
                "       ROUND(AVG(SUM(p.fact_qty)) OVER (PARTITION BY p.shift_id ORDER BY p.timestamp ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 1) AS rolling_3h_fact,\n"
                "       SUM(60 - p.run_minutes) AS downtime_min\n"
                "FROM production_hourly p\nJOIN machines m ON p.machine_id = m.machine_id\nJOIN shifts s ON p.shift_id = s.shift_id\nJOIN orders o ON p.order_id = o.order_id\n"
                f"WHERE {where_sql}\nGROUP BY p.shift_id, p.timestamp\nORDER BY p.timestamp ASC;"
            )

        if spec.group_by == ["defect_reason"]:
            return (
                "SELECT p.defect_reason, SUM(p.defect_qty) AS defect_qty,\n"
                "       ROUND(100.0 * SUM(p.defect_qty) / NULLIF(SUM(SUM(p.defect_qty)) OVER (), 0), 1) AS defect_share_pct\n"
                "FROM production_hourly p\n"
                "JOIN machines m ON p.machine_id = m.machine_id\n"
                "JOIN shifts s ON p.shift_id = s.shift_id\n"
                "JOIN orders o ON p.order_id = o.order_id\n"
                f"WHERE {where_sql}\n"
                "  AND p.defect_qty > 0 AND p.defect_reason != 'none'\n"
                "GROUP BY p.defect_reason\n"
                "ORDER BY defect_qty DESC;"
            )

        col_map = {
            "shift": "p.shift_id",
            "shift_type": "s.shift_type",
            "day": "s.work_date",
            "workshop": "m.workshop",
            "line": "m.line",
            "machine": "p.machine_id",
        }
        grp_cols = [col_map[g] for g in spec.group_by if g in col_map] or ["p.shift_id", "m.workshop"]
        grp_sql = ", ".join(grp_cols)

        sort_map = {
            "plan_dev": "plan_dev_pct",
            "defect_rate": "defect_rate_pct",
            "downtime": "downtime_min",
            "utilization": "utilization_pct",
        }
        order_col = sort_map.get(spec.rank_by, "plan_dev_pct")
        order_dir = "ASC" if spec.sort_ascending else "DESC"
        limit_sql = f"\nLIMIT {spec.top_n}" if spec.top_n else ""

        return (
            f"SELECT {grp_sql},\n"
            "       SUM(p.plan_qty) AS plan_qty,\n"
            "       SUM(p.fact_qty) AS fact_qty,\n"
            "       ROUND(100.0 * (SUM(p.fact_qty) - SUM(p.plan_qty)) / NULLIF(SUM(p.plan_qty), 0), 1) AS plan_dev_pct,\n"
            "       ROUND(100.0 * SUM(p.defect_qty) / NULLIF(SUM(p.fact_qty + p.defect_qty), 0), 1) AS defect_rate_pct,\n"
            "       ROUND(100.0 * SUM(p.run_minutes) / NULLIF(COUNT(*) * 60.0, 0), 1) AS utilization_pct,\n"
            "       SUM(60 - p.run_minutes) AS downtime_min\n"
            "FROM production_hourly p\n"
            "JOIN machines m ON p.machine_id = m.machine_id\n"
            "JOIN shifts s ON p.shift_id = s.shift_id\n"
            "JOIN orders o ON p.order_id = o.order_id\n"
            f"WHERE {where_sql}\n"
            f"GROUP BY {grp_sql}\n"
            f"ORDER BY {order_col} {order_dir}{limit_sql};"
        )

    # ------------------------------------------------------------------
    # Сбор разрешённых чисел для валидатора Блока 1b + fallback-отчёт
    # ------------------------------------------------------------------
    def _collect_allowed_numbers(self, payload: Any) -> list[float]:
        nums: set[float] = set()
        skip_str_keys = {
            "label",
            "shift_label",
            "start_ts",
            "end_ts",
            "timestamp",
            "hour_ts",
            "interval",
            "work_date",
            "period_desc",
            "entity_label",
            "top_interval",
            "top_machine",
            "machine_id",
            "order_id",
            "raw_query",
            "shift_type_label",
        }

        def _walk(obj: Any) -> None:
            if isinstance(obj, bool) or obj is None:
                return
            if isinstance(obj, (int, float)):
                if not math.isnan(float(obj)):
                    v = float(obj)
                    nums.add(round(v, 1))
                    nums.add(abs(round(v, 1)))
                    nums.add(float(round(v)))
                    nums.add(float(abs(round(v))))
            elif isinstance(obj, str):
                for m in re.findall(r"-?\d+(?:[.,]\d+)?", obj):
                    try:
                        v = float(m.replace(",", "."))
                        nums.add(round(v, 1))
                        nums.add(abs(round(v, 1)))
                    except ValueError:
                        pass
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, str) and k in skip_str_keys:
                        continue
                    _walk(v)
            elif isinstance(obj, list):
                for item in obj:
                    _walk(item)

        _walk(payload)
        # Добавляем константы порогов и справочника (1..10 для списков/топ-N)
        for c in (
            STRONG_LAG_THRESHOLD_PCT,
            abs(STRONG_LAG_THRESHOLD_PCT),
            HIGH_DEFECT_THRESHOLD_PCT,
            50.0,
            100.0,
        ):
            nums.add(round(float(c), 1))
        return sorted(nums)

    def _build_fallback_report(
        self,
        spec: QuerySpec,
        kpi: dict[str, Any],
        top_problems: list[ProblemFact],
        downtime_events: list[dict[str, Any]],
        comparison_available: bool,
        baseline: dict[str, Any],
        table_rows: list[dict[str, Any]],
    ) -> str:
        lines: list[str] = []

        if spec.intent == "downtime_events":
            total_ev = len(downtime_events)
            total_min = sum(e["duration_min"] for e in downtime_events)
            lines.append(
                f"**Сводка по простоям:** зафиксировано **{total_ev}** событий общей длительностью **{total_min} мин**."
            )
            if downtime_events:
                top_e = downtime_events[0]
                lines.append(
                    f"**Ключевой простой:** {top_e['shift_label']}, станок **{top_e['machine_id']}** "
                    f"({top_e['interval']}, **{top_e['duration_min']} мин**), причина — *{top_e['reason']}*."
                )
                if top_e.get("recommended_action"):
                    lines.append(f"**Рекомендация:** {top_e['recommended_action']}.")
            return "\n\n".join(lines)

        if spec.group_by == ["defect_reason"] and table_rows:
            top_r = table_rows[0]
            lines.append(
                f"**Структура брака:** всего зафиксировано **{kpi.get('defect_qty', 0)} шт.** "
                f"(доля брака **{kpi.get('defect_rate_pct')}%**)."
            )
            lines.append(
                f"**Главная причина:** *{top_r['defect_reason']}* — **{top_r['defect_qty']} шт.** "
                f"(**{top_r['defect_share_pct']}%** от всего брака)."
            )
            lines.append(
                "**Рекомендация:** провести целевую проверку узлов, связанных с доминирующей причиной, "
                "и сверить журнал инцидентов по затронутым станкам."
            )
            return "\n\n".join(lines)

        # Общая шапка с точными цифрами
        dev = kpi.get("plan_dev_pct")
        dr = kpi.get("defect_rate_pct")
        util = kpi.get("utilization_pct")
        dt_m = kpi.get("downtime_min", 0)
        dev_str = f"{dev:+.1f}%" if dev is not None else "н/д"
        dr_str = f"{dr:.1f}%" if dr is not None else "н/д"
        util_str = f"{util:.1f}%" if util is not None else "н/д"

        header = (
            f"**Итоги по выборке:** факт **{kpi.get('fact_qty', 0)} шт.** при плане **{kpi.get('plan_qty', 0)} шт.** "
            f"(отклонение **{dev_str}**), доля брака — **{dr_str}**, загрузка — **{util_str}**, простои — **{dt_m} мин**."
        )
        if spec.compare_with == "prev_week":
            if comparison_available and kpi.get("prev_plan_dev_pct") is not None:
                prev_dev = kpi["prev_plan_dev_pct"]
                delta_fact = kpi.get("delta_fact_pct")
                delta_str = f"{delta_fact:+.1f}%" if delta_fact is not None else "н/д"
                header += (
                    f" В сравнении с прошлым периодом выпуск изменился на **{delta_str}** "
                    f"(ранее отклонение от плана составляло **{prev_dev:+.1f}%**)."
                )
            else:
                header += " Данные за сопоставимый предыдущий период отсутствуют в базе."
        elif baseline.get("available") and baseline.get("defect_rate_pct") is not None:
            header += (
                f" Базовый уровень ({baseline['period_desc']}): отклонение **{baseline['plan_dev_pct']:+.1f}%**, "
                f"брак **{baseline['defect_rate_pct']:.1f}%**."
            )
        lines.append(header)

        # Блок проблем и атрибуции причин
        if top_problems:
            prob_parts: list[str] = []
            recs: list[str] = []
            for p in top_problems[:2]:
                p_dev = f"{p.plan_dev_pct:+.1f}%" if p.plan_dev_pct is not None else "н/д"
                p_dr = f"{p.defect_rate_pct:.1f}%" if p.defect_rate_pct is not None else "н/д"
                cause_txt = ""
                ev_tag = (
                    f", станок {p.top_machine} ({p.top_interval})"
                    if (p.top_machine and p.top_interval)
                    else (f", станок {p.top_machine}" if p.top_machine else "")
                )
                if p.caused_by_downtime and p.primary_cause:
                    cause_txt = (
                        f" — отставание преимущественно из-за простоя (**{p.downtime_min} мин**, "
                        f"потери ~**{p.downtime_loss_qty:.0f} шт.**, причина: *{p.primary_cause}*{ev_tag})"
                    )
                elif p.primary_cause and p.downtime_min > 0:
                    cause_txt = f" (зафиксированы простои **{p.downtime_min} мин**: *{p.primary_cause}*)"
                prob_parts.append(
                    f"**{p.entity_label}**: отклонение **{p_dev}**, доля брака **{p_dr}**{cause_txt}"
                )
                if p.recommended_action and p.recommended_action not in recs:
                    recs.append(p.recommended_action)

            if spec.intent == "plan_fact" and kpi.get("lagging_groups_count") is not None:
                lines.append(
                    f"Отстают сильнее {STRONG_LAG_THRESHOLD_PCT:.0f}%: **{kpi['lagging_groups_count']} из {kpi.get('total_groups_count', len(table_rows))}** групп."
                )
            lines.append("**Ключевые отклонения:** " + "; ".join(prob_parts) + ".")
            if recs:
                lines.append("**Рекомендации:** " + "; ".join(recs) + ".")
            else:
                lines.append(
                    "**Рекомендации:** проверить загрузку персонала и состояние станков на отстающих участках, "
                    "сопоставить с журналом простоев и рассмотреть перераспределение активных заказов."
                )

        elif spec.intent == "plan_fact":
            lines.append(
                f"**Статус:** Сильных отставаний (≤ {STRONG_LAG_THRESHOLD_PCT:.0f}%) и критического брака (≥ {HIGH_DEFECT_THRESHOLD_PCT:.0f}%) не зафиксировано."
            )

        return "\n\n".join(lines)

    def _choose_charts(
        self, spec: QuerySpec
    ) -> list[Literal["plan_fact_bar", "hourly_line_downtime", "defect_rate_bar", "utilization_bar"]]:
        if spec.intent == "hourly":
            return ["hourly_line_downtime"]
        if spec.intent == "downtime_events":
            return ["hourly_line_downtime", "utilization_bar"]
        if spec.intent == "utilization":
            return ["utilization_bar"]
        if spec.intent == "defects":
            return ["defect_rate_bar", "plan_fact_bar"] if "plan_dev" in spec.metrics else ["defect_rate_bar"]
        if spec.intent == "compare":
            return ["plan_fact_bar", "defect_rate_bar"]
        # plan_fact по умолчанию
        if "defect_rate" in spec.metrics:
            return ["plan_fact_bar", "defect_rate_bar"]
        return ["plan_fact_bar", "hourly_line_downtime"]

    # ------------------------------------------------------------------
    # Главная точка входа Блока 2
    # ------------------------------------------------------------------
    def execute(self, spec: QuerySpec) -> AnalyticsResult:
        chips = self._build_filter_chips(spec)

        if spec.mode == "unsupported":
            msg = spec.unsupported_reason or "Запрос выходит за рамки производственной аналитики цеха."
            return AnalyticsResult(
                query_spec=spec,
                has_data=False,
                error_message=msg,
                filter_chips=chips,
                fallback_report_md=msg,
            )

        shift_labels = self._build_shift_labels(spec)
        prod, dt = self._filter_frames(spec, spec.active_shift_ids)
        sql_str = self._render_equivalent_sql(spec)

        if prod.empty:
            msg = (
                "По заданным фильтрам данные не найдены. "
                "Попробуйте расширить период или сбросить часть фильтров."
            )
            return AnalyticsResult(
                query_spec=spec,
                has_data=False,
                error_message=msg,
                filter_chips=chips,
                equivalent_sql=sql_str,
                fallback_report_md=msg,
            )

        kpi = self._compute_kpi(prod, dt)
        baseline = self._compute_baseline(spec)
        hourly_rows = self._compute_hourly_series(prod, dt, shift_labels)
        downtime_events = self._aggregate_downtime_events(
            dt, shift_labels, min_downtime_min=spec.min_downtime_min
        )

        # Особый сценарий: журнал простоев (список событий, а не агрегат)
        if spec.intent == "downtime_events":
            if not downtime_events:
                min_txt = f" длиннее {spec.min_downtime_min} мин" if spec.min_downtime_min else ""
                msg = f"За выбранный период простоев{min_txt} не зафиксировано."
                return AnalyticsResult(
                    query_spec=spec,
                    has_data=False,
                    error_message=msg,
                    filter_chips=chips,
                    equivalent_sql=sql_str,
                    kpi_summary=kpi,
                    hourly_rows=hourly_rows,
                    fallback_report_md=msg,
                    recommended_charts=["hourly_line_downtime"],
                )

            display_events = downtime_events[: spec.top_n] if spec.top_n else downtime_events
            table_rows = [
                {
                    "Смена": e["shift_label"],
                    "Интервал": e["interval"],
                    "Станок": e["machine_id"],
                    "Участок": e["workshop"],
                    "Длительность, мин": e["duration_min"],
                    "Причина": e["reason"],
                    "Тип": e["type"],
                    "Инцидент": e["incident"],
                }
                for e in display_events
            ]
            fallback_md = self._build_fallback_report(
                spec, kpi, [], display_events, False, baseline, table_rows
            )
            allowed = self._collect_allowed_numbers(
                [
                    kpi,
                    display_events,
                    baseline,
                    [spec.period_n, spec.min_downtime_min, spec.top_n, spec.focus_shift_no, len(table_rows)],
                ]
            )
            return AnalyticsResult(
                query_spec=spec,
                has_data=True,
                filter_chips=chips,
                equivalent_sql=sql_str,
                table_rows=_to_native(table_rows),
                kpi_summary=kpi,
                hourly_rows=hourly_rows,
                downtime_events=display_events,
                baseline_summary=baseline,
                allowed_numbers=allowed,
                fallback_report_md=fallback_md,
                recommended_charts=self._choose_charts(spec),
            )

        # Обычные агрегированные сценарии
        agg_df = self._group_metrics(prod, dt, spec.group_by, shift_labels)
        if agg_df.empty:
            msg = "Нет данных для выбранной группировки (например, брак равен 0)."
            return AnalyticsResult(
                query_spec=spec,
                has_data=False,
                error_message=msg,
                filter_chips=chips,
                equivalent_sql=sql_str,
                kpi_summary=kpi,
                fallback_report_md=msg,
            )

        # Сортировка (NaN / None строго в конец)
        if spec.group_by == ["defect_reason"]:
            agg_df = agg_df.sort_values("defect_qty", ascending=False, na_position="last")
        else:
            sort_col_map = {
                "plan_dev": "plan_dev_pct",
                "defect_rate": "defect_rate_pct",
                "downtime": "downtime_min",
                "utilization": "utilization_pct",
            }
            sort_col = sort_col_map.get(spec.rank_by, "plan_dev_pct")
            agg_df = agg_df.sort_values(sort_col, ascending=spec.sort_ascending, na_position="last")

            # Счётчик сильно отстающих групп (по порогу из config)
            lag_mask = agg_df["plan_dev_pct"].notna() & (agg_df["plan_dev_pct"] <= STRONG_LAG_THRESHOLD_PCT)
            kpi["lagging_groups_count"] = int(lag_mask.sum())
            kpi["total_groups_count"] = len(agg_df)

        if spec.top_n is not None:
            agg_df = agg_df.head(spec.top_n)

        # Сравнение с предыдущим периодом (prev_week / равный период при окне > 7 дней)
        comparison_rows: list[dict[str, Any]] = []
        comparison_available = False
        if spec.compare_with == "prev_week":
            prev_shift_ids, offset_days = self._resolve_comparison_shifts(spec)
            kpi["comparison_offset_days"] = offset_days
            if prev_shift_ids:
                p_prev, d_prev = self._filter_frames(spec, prev_shift_ids)
                if not p_prev.empty:
                    comparison_available = True
                    prev_kpi = self._compute_kpi(p_prev, d_prev)
                    kpi["prev_fact_qty"] = prev_kpi.get("fact_qty")
                    kpi["prev_plan_dev_pct"] = prev_kpi.get("plan_dev_pct")
                    kpi["prev_defect_rate_pct"] = prev_kpi.get("defect_rate_pct")
                    kpi["delta_fact_pct"] = safe_div_pct(
                        (kpi.get("fact_qty", 0) or 0) - (prev_kpi.get("fact_qty", 0) or 0),
                        prev_kpi.get("fact_qty", 0) or 0,
                    )

                    # Для группировки без shift_id (workshop/machine/line) сравниваем по тем же ключам;
                    # если был shift — агрегируем для сравнения по workshop
                    comp_group = [g for g in spec.group_by if g not in ("shift", "day", "defect_reason")] or [
                        "workshop"
                    ]
                    prev_labels = {sid: f"Пред. {idx + 1}" for idx, sid in enumerate(prev_shift_ids)}
                    prev_agg = self._group_metrics(p_prev, d_prev, comp_group, prev_labels)
                    cur_agg_for_comp = self._group_metrics(prod, dt, comp_group, shift_labels)
                    merged_comp = cur_agg_for_comp[
                        ["label", "plan_qty", "fact_qty", "plan_dev_pct", "defect_rate_pct"]
                    ].merge(
                        prev_agg[["label", "fact_qty", "plan_dev_pct", "defect_rate_pct"]],
                        on="label",
                        how="outer",
                        suffixes=("", "_prev"),
                    )
                    comparison_rows = _to_native(merged_comp.to_dict("records"))

        top_problems = self._extract_top_problems(spec, agg_df, dt, shift_labels)
        table_rows = _to_native(agg_df.to_dict("records"))

        fallback_md = self._build_fallback_report(
            spec, kpi, top_problems, downtime_events, comparison_available, baseline, table_rows
        )
        allowed = self._collect_allowed_numbers(
            [
                kpi,
                table_rows,
                [p.model_dump() for p in top_problems],
                downtime_events[:5],
                comparison_rows,
                baseline,
                [spec.period_n, spec.min_downtime_min, spec.top_n, spec.focus_shift_no, len(table_rows)],
            ]
        )

        return AnalyticsResult(
            query_spec=spec,
            has_data=True,
            filter_chips=chips,
            equivalent_sql=sql_str,
            table_rows=table_rows,
            kpi_summary=_to_native(kpi),
            hourly_rows=hourly_rows,
            downtime_events=downtime_events,
            comparison_rows=comparison_rows,
            comparison_available=comparison_available,
            top_problems=top_problems,
            baseline_summary=baseline,
            allowed_numbers=allowed,
            fallback_report_md=fallback_md,
            recommended_charts=self._choose_charts(spec),
        )
