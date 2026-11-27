"""
Absence Capacity & Revenue Loss Analyzer (Perspective 2: Net Billable Hours).

Evaluates scheduled agent absence capacity losses across contact center operations,
applying the Perspective 2 Net Billable rule:
- Standard 8.50-hour scheduled shifts include 30 minutes (0.50 hrs) of non-billable unpaid lunch.
- When an agent is absent for a full 8.50-hour shift, 30 minutes is deducted from gross scheduled time,
  yielding exactly 8.00 hours of net billable working capacity lost (e.g. Absent-Consecutive 17h -> 16h net).
- Evaluates individual absences (Sick Leave, PTO, LOA, NCNS, Absent, Manager Excusal, Left Early)
  as well as Facility Holiday Closures.
- Computes financial capacity valuations in both USD ($) and South African Rand (ZAR / R).
"""

from __future__ import annotations
import io
import re
from typing import Optional, List, Dict, Any, Tuple
import pandas as pd


ABSENCE_KEYWORDS = [
    "absent", "sick", "pto", "paid time off", "vto", "loa", "leave of absence",
    "no call no show", "ncns", "holiday", "office closed", "ops manager approved",
    "leaving work early", "left work early", "bereavement", "fmla", "jury duty",
    "unplanned absence"
]


def categorize_absence_activity(activity_str: str) -> str:
    """Categorizes an absence activity string into an executive business group."""
    s = str(activity_str).strip().lower()
    if "holiday" in s or "office closed" in s:
        return "Holiday / Facility Closure"
    elif "leaving work early" in s or "left work early" in s or "early departure" in s:
        return "Partial Shift / Left Early"
    elif "sick" in s:
        return "Sick Leave / Medical"
    elif "pto" in s or "paid time off" in s or "vto" in s:
        return "Paid Time Off (PTO / VTO)"
    elif "loa" in s or "leave of absence" in s or "fmla" in s:
        return "Leave of Absence (LOA)"
    elif "ops manager" in s or "manager approved" in s or "excused" in s:
        return "Approved Manager Excusal"
    elif "absent" in s or "no call no show" in s or "ncns" in s:
        return "Unplanned Absence / NCNS"
    return "Other Absence"


def compute_absence_lunch_deduction(gross_hours: float) -> float:
    """
    Computes the unpaid meal break deduction (in hours) for a scheduled absence block
    under Perspective 2 (Net Billable Hours) based on the scheduled shift duration:
    - Full-shift gross blocks that include a 30-minute unpaid lunch (e.g., 5.5h -> 5.0h net
      short shift, 6.5h -> 6.0h net shift, 7.5h -> 7.0h net shift, 8.5h -> 8.0h net shift,
      12.5h -> 12.0h net shift): deduct 0.50h.
    - Extended / double-shift gross blocks (>= 9.0h gross, e.g., 9.0h -> 8.0h net,
      12.0h -> 11.0h net, 13.0h -> 12.0h net, 14.0h -> 13.0h net): deduct 1.00h.
    - Blocks already recorded net of lunch (e.g., 4.0h, 5.0h, 6.0h, 7.0h, 8.0h PTO)
      or partial-shift absences (< 5.25h): deduct 0.00h.
    """
    h = float(gross_hours or 0.0)
    if h < 5.25:
        return 0.0
    if h >= 8.95:
        if abs((h % 1.0) - 0.5) < 0.15:
            return 0.50
        return 1.00
    if abs((h % 1.0) - 0.5) < 0.15:
        return 0.50
    return 0.0


def extract_absence_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies, normalizes, and extracts absence records from any Master Floor or CXone DataFrame.
    Calculates duration and applies the Perspective 2 net billable lunch deduction per shift duration.
    """
    if df_raw is None or df_raw.empty:
        return pd.DataFrame()

    cols_lower = {str(c).strip().lower(): c for c in df_raw.columns}

    # Match agent column
    agent_col = None
    for k in ["agent", "agent name", "employee", "user", "name"]:
        if k in cols_lower:
            agent_col = cols_lower[k]
            break

    # Match department / scheduling unit column
    dept_col = None
    for k in ["scheduling unit", "schedulingunit", "department", "dept", "unit", "business unit"]:
        if k in cols_lower:
            dept_col = cols_lower[k]
            break

    # Match activity column: prefer Scheduled Activity, fallback to Actual Activity / STATE
    sched_act_col = None
    for k in ["scheduled activity", "scheduledactivity", "scheduled state"]:
        if k in cols_lower:
            sched_act_col = cols_lower[k]
            break

    actual_act_col = cols_lower.get("actual activity") or cols_lower.get("actualactivity") or cols_lower.get("actual state") or cols_lower.get("state")
    act_col = sched_act_col or actual_act_col or cols_lower.get("activity")

    if not agent_col or not act_col:
        return pd.DataFrame()

    # Match time/date columns
    from_d = cols_lower.get("from (date)") or cols_lower.get("date") or cols_lower.get("start date")
    from_t = cols_lower.get("from (time)") or cols_lower.get("start time") or cols_lower.get("time")
    to_d = cols_lower.get("to (date)") or cols_lower.get("end date") or from_d
    to_t = cols_lower.get("to (time)") or cols_lower.get("end time")
    dur_col = cols_lower.get("duration") or cols_lower.get("length")

    # Filter rows matching absence keywords
    act_series = df_raw[act_col].fillna("").astype(str).str.strip()
    is_abs_mask = act_series.str.lower().apply(lambda a: any(kw in a for kw in ABSENCE_KEYWORDS))
    
    # Exclude open/productive states on act_col
    is_open = act_series.str.lower().isin(["open", "available", "inboundcontact", "inbound contact", "outboundcontact", "after call work"])
    is_abs_mask = is_abs_mask & (~is_open)

    abs_sub = df_raw[is_abs_mask].copy()
    if abs_sub.empty:
        return pd.DataFrame()

    # Calculate duration in hours (fast vectorized date map + time math)
    durations = []
    if from_d and from_t and to_t:
        to_d_col = to_d if to_d else from_d
        f_raw = abs_sub[from_d].fillna("").astype(str).str.strip()
        t_raw = abs_sub[to_d_col].fillna("").astype(str).str.strip()
        uniq_d = set(f_raw.unique()) | set(t_raw.unique())
        d_dt_map = {}
        d_str_map = {}
        for u in uniq_d:
            if not u or u.lower() in ("nan", "none", "null"):
                d_dt_map[u] = pd.NaT
                d_str_map[u] = ""
                continue
            ts = pd.to_datetime(re.sub(r",\s*", ", ", u), format="mixed", errors="coerce")
            d_dt_map[u] = ts.normalize() if pd.notna(ts) else pd.NaT
            d_str_map[u] = ts.strftime("%Y-%m-%d") if pd.notna(ts) else u

        def _t_to_sec(s_col: pd.Series) -> pd.Series:
            parts = s_col.fillna("00:00:00").astype(str).str.strip().str.split(":", expand=True)
            if parts.shape[1] >= 3:
                return (
                    pd.to_numeric(parts[0], errors="coerce").fillna(0) * 3600.0
                    + pd.to_numeric(parts[1], errors="coerce").fillna(0) * 60.0
                    + pd.to_numeric(parts[2], errors="coerce").fillna(0)
                )
            return pd.Series([0.0] * len(s_col), index=s_col.index)

        s_date_dt = f_raw.map(d_dt_map)
        e_date_dt = t_raw.map(d_dt_map)
        day_diff_sec = (e_date_dt - s_date_dt).dt.total_seconds().fillna(0.0)
        sec_diff = day_diff_sec + (_t_to_sec(abs_sub[to_t]) - _t_to_sec(abs_sub[from_t]))
        sec_diff = sec_diff.where(sec_diff >= 0, sec_diff + 86400.0)
        durations = sec_diff / 3600.0
        parsed_date_strs = f_raw.map(d_str_map)
    elif dur_col and dur_col in abs_sub.columns:
        def parse_dur_h(v):
            if pd.isna(v):
                return 0.0
            if isinstance(v, (int, float)):
                return float(v)
            parts = str(v).strip().split(":")
            if len(parts) == 3:
                try:
                    return int(parts[0]) + int(parts[1])/60.0 + float(parts[2])/3600.0
                except ValueError:
                    return 0.0
            return 0.0
        durations = abs_sub[dur_col].apply(parse_dur_h)
        parsed_date_strs = None
    else:
        durations = pd.Series([0.0] * len(abs_sub), index=abs_sub.index)
        parsed_date_strs = None

    abs_sub["_duration_hrs"] = durations
    abs_sub = abs_sub[abs_sub["_duration_hrs"] > 0].copy()
    if abs_sub.empty:
        return pd.DataFrame()

    # Normalize fields
    abs_clean = pd.DataFrame(index=abs_sub.index)
    abs_clean["Agent"] = abs_sub[agent_col].astype(str).str.strip()
    abs_clean["Department"] = abs_sub[dept_col].astype(str).str.strip() if dept_col else "General"
    abs_clean["Scheduled Activity"] = abs_sub[act_col].astype(str).str.strip()
    if parsed_date_strs is not None:
        abs_clean["Date"] = parsed_date_strs.loc[abs_sub.index]
    elif from_d:
        raw_d_vals = abs_sub[from_d].astype(str).str.strip()
        parsed_d_vals = pd.to_datetime(raw_d_vals.str.replace(r",\s*", ", ", regex=True), format="mixed", errors="coerce")
        abs_clean["Date"] = parsed_d_vals.dt.strftime("%Y-%m-%d").fillna(raw_d_vals)
    else:
        abs_clean["Date"] = ""
    abs_clean["Gross Hours"] = abs_sub["_duration_hrs"]
    abs_clean["Absence Category"] = abs_clean["Scheduled Activity"].apply(categorize_absence_activity)

    # Exclude slices where the agent actually logged in and worked (>= 15 mins / 0.25h on that shift)
    if actual_act_col and actual_act_col in abs_sub.columns and actual_act_col != act_col:
        act_state_low = abs_sub[actual_act_col].fillna("").astype(str).str.strip().str.lower()
        is_unworked_actual = (
            act_state_low.isin(["unknown", "unavailable", "logged out", "off", "unscheduled", "nan", "none", ""])
            | act_state_low.apply(lambda a: any(kw in a for kw in ABSENCE_KEYWORDS))
        )
        abs_clean["_worked_hrs"] = abs_clean["Gross Hours"].where(~is_unworked_actual, 0.0)
        abs_clean["_orig_sched_hrs"] = abs_clean["Gross Hours"]
        shift_worked_tot = abs_clean.groupby(["Agent", "Department", "Scheduled Activity", "Date"])["_worked_hrs"].transform("sum")
        # Subtract worked hours only when the agent worked a genuine portion (>= 0.25h / 15m) of the scheduled absence
        abs_clean["Gross Hours"] = abs_clean["Gross Hours"].where(
            (shift_worked_tot < 0.25) | is_unworked_actual,
            0.0,
        )
        abs_clean = (
            abs_clean.groupby(["Agent", "Department", "Scheduled Activity", "Date", "Absence Category"], as_index=False)
            .agg({"Gross Hours": "sum", "_orig_sched_hrs": "sum"})
        )
        abs_clean = abs_clean[abs_clean["Gross Hours"] > 0].copy()
        if abs_clean.empty:
            return pd.DataFrame()
        # Evaluate shift lunch deduction from the full scheduled shift duration before worked-time subtraction
        abs_clean["Lunch Deducted (Hours)"] = abs_clean["_orig_sched_hrs"].apply(compute_absence_lunch_deduction)
        abs_clean.drop(columns=["_orig_sched_hrs"], errors="ignore", inplace=True)
    else:
        abs_clean = (
            abs_clean.groupby(["Agent", "Department", "Scheduled Activity", "Date", "Absence Category"], as_index=False)["Gross Hours"]
            .sum()
        )
        abs_clean["Lunch Deducted (Hours)"] = abs_clean["Gross Hours"].apply(compute_absence_lunch_deduction)

    abs_clean["Is 8.5h Shift"] = abs_clean["Lunch Deducted (Hours)"] > 0
    abs_clean["Net Billable Lost Hours"] = (abs_clean["Gross Hours"] - abs_clean["Lunch Deducted (Hours)"]).clip(lower=0.0)

    return abs_clean


def compute_absence_metrics(
    abs_df: pd.DataFrame,
    rate_usd: float = 10.50,
    forex_zar: float = 17.00,
    selected_depts: Optional[List[str]] = None,
    date_filter: Optional[Tuple[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Computes comprehensive absence capacity loss and financial valuation
    under Perspective 2 (Net Billable Hours).
    """
    if abs_df is None or abs_df.empty:
        return {
            "has_data": False,
            "kpis": {},
            "summary_by_reason": pd.DataFrame(),
            "summary_by_category": pd.DataFrame(),
            "summary_by_dept": pd.DataFrame(),
            "top_agents": pd.DataFrame(),
            "all_agents": pd.DataFrame(),
            "all_agents_pers": pd.DataFrame(),
            "raw_absence_df": pd.DataFrame(),
            "active_date_filter": date_filter,
        }

    df_filtered = abs_df.copy()

    # Normalize Date strings so formats like 'Sep 07,2026' parse as 2026-09-07 (never Year 0001)
    if "Date" in df_filtered.columns:
        clean_d_series = df_filtered["Date"].astype(str).str.strip().str.replace(r",\s*", ", ", regex=True)
        dt_col_all = pd.to_datetime(clean_d_series, format="mixed", errors="coerce")
        df_filtered["Date"] = dt_col_all.dt.strftime("%Y-%m-%d").fillna(df_filtered["Date"].astype(str))
    else:
        dt_col_all = pd.Series(dtype="datetime64[ns]")

    # Department filter
    if selected_depts and "Department" in df_filtered.columns:
        df_filtered = df_filtered[df_filtered["Department"].isin(selected_depts)]
        if not dt_col_all.empty:
            dt_col_all = dt_col_all.loc[df_filtered.index]

    # Date filter (Day, Week, Month, Custom Range)
    if date_filter is not None and "Date" in df_filtered.columns and not df_filtered.empty:
        mode_f, val_f = date_filter
        dt_col = pd.to_datetime(
            df_filtered["Date"].astype(str).str.replace(r",\s*", ", ", regex=True),
            format="mixed",
            errors="coerce"
        )
        if mode_f == "day":
            df_filtered = df_filtered[dt_col.dt.date == val_f]
        elif mode_f == "week":
            yr, wk = val_f
            df_filtered = df_filtered[(dt_col.dt.isocalendar().year == yr) & (dt_col.dt.isocalendar().week == wk)]
        elif mode_f == "month":
            yr, mo = val_f
            df_filtered = df_filtered[(dt_col.dt.year == yr) & (dt_col.dt.month == mo)]
        elif mode_f == "range":
            d_start, d_end = val_f
            df_filtered = df_filtered[(dt_col.dt.date >= d_start) & (dt_col.dt.date <= d_end)]

    if df_filtered.empty:
        return {
            "has_data": False,
            "kpis": {},
            "summary_by_reason": pd.DataFrame(),
            "summary_by_category": pd.DataFrame(),
            "summary_by_dept": pd.DataFrame(),
            "top_agents": pd.DataFrame(),
            "all_agents": pd.DataFrame(),
            "all_agents_pers": pd.DataFrame(),
            "raw_absence_df": pd.DataFrame(),
            "active_date_filter": date_filter,
        }

    # Ensure same-day slices of (Agent, Department, Scheduled Activity, Date) are consolidated
    # and per-shift lunch deductions are up to date (including for archived SQLite runs)
    if all(c in df_filtered.columns for c in ["Agent", "Department", "Scheduled Activity", "Date", "Gross Hours"]):
        if "Absence Category" not in df_filtered.columns:
            df_filtered["Absence Category"] = df_filtered["Scheduled Activity"].apply(categorize_absence_activity)
        df_filtered = (
            df_filtered.groupby(["Agent", "Department", "Scheduled Activity", "Date", "Absence Category"], as_index=False)["Gross Hours"]
            .sum()
        )
        df_filtered["Lunch Deducted (Hours)"] = df_filtered["Gross Hours"].apply(compute_absence_lunch_deduction)
        df_filtered["Is 8.5h Shift"] = df_filtered["Lunch Deducted (Hours)"] > 0
        df_filtered["Net Billable Lost Hours"] = (df_filtered["Gross Hours"] - df_filtered["Lunch Deducted (Hours)"]).clip(lower=0.0)

    rate_zar = rate_usd * forex_zar

    # Separate personal/individual absences from facility holiday closures
    is_holiday = df_filtered["Scheduled Activity"].str.lower().str.contains("holiday|office closed")
    if not df_filtered.empty and "Date" in df_filtered.columns:
        _date_stats = df_filtered.assign(_is_hol=is_holiday).groupby("Date")["_is_hol"].agg(["sum", "count"])
        _closed_dates = _date_stats[(_date_stats["sum"] > 0) & ((_date_stats["sum"] / _date_stats["count"]) >= 0.5)].index
        if len(_closed_dates) > 0:
            is_holiday = is_holiday | df_filtered["Date"].isin(_closed_dates)
    if is_holiday.any() and "Absence Category" in df_filtered.columns:
        df_filtered.loc[is_holiday, "Absence Category"] = "Holiday / Facility Closure"
    df_pers = df_filtered[~is_holiday]

    # Individual KPI metrics
    pers_gross_h = df_pers["Gross Hours"].sum()
    pers_lunch_h = df_pers["Lunch Deducted (Hours)"].sum()
    pers_net_h = df_pers["Net Billable Lost Hours"].sum()
    pers_shifts_8_5 = df_pers["Is 8.5h Shift"].sum()
    pers_agents = df_pers["Agent"].nunique()
    pers_rows = len(df_pers)

    pers_usd = pers_net_h * rate_usd
    pers_zar = pers_net_h * rate_zar

    # All absences KPI metrics (incl. Holiday)
    all_gross_h = df_filtered["Gross Hours"].sum()
    all_lunch_h = df_filtered["Lunch Deducted (Hours)"].sum()
    all_net_h = df_filtered["Net Billable Lost Hours"].sum()
    all_shifts_8_5 = df_filtered["Is 8.5h Shift"].sum()
    all_agents = df_filtered["Agent"].nunique()
    all_rows = len(df_filtered)

    all_usd = all_net_h * rate_usd
    all_zar = all_net_h * rate_zar

    # Facility Holiday metrics
    df_hol = df_filtered[is_holiday]
    hol_net_h = df_hol["Net Billable Lost Hours"].sum() if not df_hol.empty else 0.0
    hol_usd = hol_net_h * rate_usd
    hol_zar = hol_net_h * rate_zar

    # 1. Summary by Scheduled Absence Reason
    by_reason = df_filtered.groupby("Scheduled Activity").agg(
        gross_hours=("Gross Hours", "sum"),
        shifts_8_5=("Is 8.5h Shift", "sum"),
        lunch_deducted=("Lunch Deducted (Hours)", "sum"),
        net_hours=("Net Billable Lost Hours", "sum"),
        events=("Gross Hours", "count"),
        agents=("Agent", "nunique")
    ).reset_index().sort_values(by="net_hours", ascending=False)

    by_reason["cost_usd"] = by_reason["net_hours"] * rate_usd
    by_reason["cost_zar"] = by_reason["net_hours"] * rate_zar

    # 2. Summary by Business Category
    by_category = df_filtered.groupby("Absence Category").agg(
        gross_hours=("Gross Hours", "sum"),
        shifts_8_5=("Is 8.5h Shift", "sum"),
        lunch_deducted=("Lunch Deducted (Hours)", "sum"),
        net_hours=("Net Billable Lost Hours", "sum"),
        events=("Gross Hours", "count"),
        agents=("Agent", "nunique")
    ).reset_index().sort_values(by="net_hours", ascending=False)

    by_category["cost_usd"] = by_category["net_hours"] * rate_usd
    by_category["cost_zar"] = by_category["net_hours"] * rate_zar

    # 3. Summary by Department
    by_dept = df_filtered.groupby("Department").agg(
        gross_hours=("Gross Hours", "sum"),
        lunch_deducted=("Lunch Deducted (Hours)", "sum"),
        net_hours=("Net Billable Lost Hours", "sum"),
        events=("Gross Hours", "count"),
        agents=("Agent", "nunique")
    ).reset_index().sort_values(by="net_hours", ascending=False)

    by_dept["cost_usd"] = by_dept["net_hours"] * rate_usd
    by_dept["cost_zar"] = by_dept["net_hours"] * rate_zar

    # Department without holiday
    if not df_pers.empty:
        by_dept_pers = df_pers.groupby("Department").agg(
            gross_hours=("Gross Hours", "sum"),
            lunch_deducted=("Lunch Deducted (Hours)", "sum"),
            net_hours=("Net Billable Lost Hours", "sum"),
            events=("Gross Hours", "count"),
            agents=("Agent", "nunique")
        ).reset_index().sort_values(by="net_hours", ascending=False)
        by_dept_pers["cost_usd"] = by_dept_pers["net_hours"] * rate_usd
        by_dept_pers["cost_zar"] = by_dept_pers["net_hours"] * rate_zar
    else:
        by_dept_pers = pd.DataFrame()

    # 4. Complete All Absent Agents Summary & Top 15 Agents
    if not df_pers.empty:
        all_agents_pers = df_pers.groupby(["Agent", "Department"]).agg(
            gross_hours=("Gross Hours", "sum"),
            shifts_8_5=("Is 8.5h Shift", "sum"),
            lunch_deducted=("Lunch Deducted (Hours)", "sum"),
            net_hours=("Net Billable Lost Hours", "sum"),
            reasons=("Scheduled Activity", lambda x: ", ".join(sorted(x.unique()))),
            categories=("Absence Category", lambda x: ", ".join(sorted(x.unique()))),
            dates=("Date", lambda x: ", ".join(sorted(set(str(v) for v in x if str(v).strip())))),
            events=("Gross Hours", "count")
        ).reset_index().sort_values(by=["net_hours", "Agent"], ascending=[False, True])
        all_agents_pers["cost_usd"] = all_agents_pers["net_hours"] * rate_usd
        all_agents_pers["cost_zar"] = all_agents_pers["net_hours"] * rate_zar
        top_agents = all_agents_pers.head(15).copy()
    else:
        all_agents_pers = pd.DataFrame()
        top_agents = pd.DataFrame()

    all_agents_df = df_filtered.groupby(["Agent", "Department"]).agg(
        gross_hours=("Gross Hours", "sum"),
        shifts_8_5=("Is 8.5h Shift", "sum"),
        lunch_deducted=("Lunch Deducted (Hours)", "sum"),
        net_hours=("Net Billable Lost Hours", "sum"),
        reasons=("Scheduled Activity", lambda x: ", ".join(sorted(x.unique()))),
        categories=("Absence Category", lambda x: ", ".join(sorted(x.unique()))),
        dates=("Date", lambda x: ", ".join(sorted(set(str(v) for v in x if str(v).strip())))),
        events=("Gross Hours", "count")
    ).reset_index().sort_values(by=["net_hours", "Agent"], ascending=[False, True])
    all_agents_df["cost_usd"] = all_agents_df["net_hours"] * rate_usd
    all_agents_df["cost_zar"] = all_agents_df["net_hours"] * rate_zar

    # Category breakdown metrics dict for quick lookup
    cat_metrics = {}
    for _, r in by_category.iterrows():
        cat_metrics[r["Absence Category"]] = {
            "net_hours": r["net_hours"],
            "gross_hours": r["gross_hours"],
            "cost_usd": r["cost_usd"],
            "cost_zar": r["cost_zar"],
            "agents": r["agents"],
            "events": r["events"],
        }

    kpis = {
        # Personal Absences
        "personal_gross_hours": round(pers_gross_h, 2),
        "personal_lunch_deducted_hours": round(pers_lunch_h, 2),
        "personal_net_billable_hours": round(pers_net_h, 2),
        "personal_shifts_8_5": int(pers_shifts_8_5),
        "personal_agents": int(pers_agents),
        "personal_events": int(pers_rows),
        "personal_cost_usd": round(pers_usd, 2),
        "personal_cost_zar": round(pers_zar, 2),
        # All Absences (incl. Holiday)
        "all_gross_hours": round(all_gross_h, 2),
        "all_lunch_deducted_hours": round(all_lunch_h, 2),
        "all_net_billable_hours": round(all_net_h, 2),
        "all_shifts_8_5": int(all_shifts_8_5),
        "all_agents": int(all_agents),
        "all_events": int(all_rows),
        "all_cost_usd": round(all_usd, 2),
        "all_cost_zar": round(all_zar, 2),
        # Holiday Closure
        "holiday_net_hours": round(hol_net_h, 2),
        "holiday_cost_usd": round(hol_usd, 2),
        "holiday_cost_zar": round(hol_zar, 2),
        # Rates
        "rate_usd": rate_usd,
        "forex_zar": forex_zar,
        "rate_zar": rate_zar,
        "categories": cat_metrics,
    }

    return {
        "has_data": True,
        "kpis": kpis,
        "summary_by_reason": by_reason,
        "summary_by_category": by_category,
        "summary_by_dept": by_dept,
        "summary_by_dept_pers": by_dept_pers,
        "top_agents": top_agents,
        "all_agents": all_agents_df,
        "all_agents_pers": all_agents_pers,
        "raw_absence_df": df_filtered.sort_values(by=["Date", "Net Billable Lost Hours", "Agent"], ascending=[False, False, True]).reset_index(drop=True),
        "active_date_filter": date_filter,
    }


def render_billable_mode_absence_section(absence_res: Dict[str, Any]):
    """
    Renders the Executive Agent Absence & Lost Capacity Audit in Department Billable Hours mode
    under Perspective 2 (Net Billable Hours).
    """
    import streamlit as st
    import plotly.express as px

    st.markdown('<div class="section-title">Agent Absence & Lost Capacity Audit (Perspective 2: Net Billable Hours)</div>', unsafe_allow_html=True)
    st.caption("Quantifies lost floor capacity across all scheduled absence reasons (Sick, PTO, LOA, NCNS, Excused, Early Departures, Facility Closure) based on each shift's scheduled duration, deducting unpaid lunch from full shifts (e.g. 5.5h → 5.0h, 6.5h → 6.0h, 8.5h → 8.0h).")

    if not absence_res or not absence_res.get("has_data"):
        st.info("No scheduled absence events found in the current filtered period / department selection.")
        return

    k = absence_res["kpis"]
    p_net = k["personal_net_billable_hours"]
    p_gross = k["personal_gross_hours"]
    p_lunch = k["personal_lunch_deducted_hours"]
    p_agents = k["personal_agents"]
    p_shifts = k["personal_shifts_8_5"]

    cats = k.get("categories", {})
    unp_h = cats.get("Unplanned Absence / NCNS", {}).get("net_hours", 0.0)
    unp_ag = cats.get("Unplanned Absence / NCNS", {}).get("agents", 0)
    sick_h = cats.get("Sick Leave / Medical", {}).get("net_hours", 0.0)
    sick_ag = cats.get("Sick Leave / Medical", {}).get("agents", 0)
    pto_h = cats.get("Paid Time Off (PTO / VTO)", {}).get("net_hours", 0.0)
    pto_ag = cats.get("Paid Time Off (PTO / VTO)", {}).get("agents", 0)
    loa_h = cats.get("Leave of Absence (LOA)", {}).get("net_hours", 0.0)
    loa_ag = cats.get("Leave of Absence (LOA)", {}).get("agents", 0)
    app_h = cats.get("Approved Manager Excusal", {}).get("net_hours", 0.0)
    app_ag = cats.get("Approved Manager Excusal", {}).get("agents", 0)
    part_h = cats.get("Partial Shift / Left Early", {}).get("net_hours", 0.0)
    part_ag = cats.get("Partial Shift / Left Early", {}).get("agents", 0)
    hol_h = k["holiday_net_hours"]

    # Top KPI Grid
    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card kpi-accent-rose">
            <div class="kpi-label">Net Individual Absence</div>
            <div class="kpi-value">{p_net:,.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">{p_agents} agents | Gross: {p_gross:,.2f}h (-{p_lunch:.1f}h lunch)</div>
        </div>
        <div class="kpi-card kpi-accent-rose">
            <div class="kpi-label">Unplanned Absence & NCNS</div>
            <div class="kpi-value">{unp_h:,.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">{unp_ag} agents (Absent, Consecutive, NCNS)</div>
        </div>
        <div class="kpi-card kpi-accent-amber">
            <div class="kpi-label">Sick Leave & Medical</div>
            <div class="kpi-value">{sick_h:,.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">{sick_ag} agents (Absent Sick, Partial Sick)</div>
        </div>
        <div class="kpi-card kpi-accent-blue">
            <div class="kpi-label">Paid Time Off (PTO / VTO)</div>
            <div class="kpi-value">{pto_h:,.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">{pto_ag} agents (PTO, VTO Paid)</div>
        </div>
        <div class="kpi-card kpi-accent-indigo">
            <div class="kpi-label">Leave of Absence (LOA)</div>
            <div class="kpi-value">{loa_h:,.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">{loa_ag} agents (Extended Approved LOA)</div>
        </div>
        <div class="kpi-card kpi-accent-emerald">
            <div class="kpi-label">Manager Approved Excusal</div>
            <div class="kpi-value">{app_h:,.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">{app_ag} agents (Ops Manager Approved)</div>
        </div>
        <div class="kpi-card kpi-accent-amber">
            <div class="kpi-label">Partial Shift / Left Early</div>
            <div class="kpi-value">{part_h:,.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">{part_ag} agents (Leaving Work Early)</div>
        </div>
        <div class="kpi-card kpi-accent-blue">
            <div class="kpi-label">Facility Holiday Closure</div>
            <div class="kpi-value">{hol_h:,.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">Office Closed (e.g. US Labor Day)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Perspective 2 Formula Callout Banner
    st.markdown(f"""
    <div style="background-color: var(--secondary-background-color); border: 1px solid rgba(239, 68, 68, 0.35); border-radius: 8px; padding: 12px 18px; margin-top: 14px; margin-bottom: 18px;">
        <div style="font-weight: 700; color: #ef4444; font-size: 0.95rem; margin-bottom: 4px;">
            Perspective 2: Billing & Revenue Audit Formula (Net Billable Capacity)
        </div>
        <div style="font-size: 0.90rem; font-family: monospace; font-weight: 600;">
            • Net Billable Lost Hours = (Gross Scheduled Absence Duration) − (Unpaid Lunch per Scheduled Shift Duration)
        </div>
        <div style="font-size: 0.84rem; opacity: 0.90; margin-top: 6px;">
            • <em>Why this deduction applies:</em> Under client contract rules, scheduled shifts include unpaid meal breaks (e.g., 5.5h short shift = <strong>5.00h billable</strong> + 0.5h lunch; 6.5h shift = <strong>6.00h billable</strong> + 0.5h lunch; 8.5h shift = <strong>8.00h billable</strong> + 0.5h lunch). Because lunch is non-billable, each absent shift is penalized strictly at its net billable shift duration.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Interactive Tabs for Absence Data Drilldown
    all_abs_agents_count = int(k.get("all_agents", 0))
    tab_r1, tab_r2, tab_r3, tab_r4, tab_r5, tab_r6 = st.tabs([
        "Detailed Reasons Summary",
        "Business Categories Summary",
        "Department Breakdown",
        "Top 15 Absent Agents Drilldown",
        f"All Absent Agents ({all_abs_agents_count})",
        "Perspective 2 Audit Methodology"
    ])

    with tab_r1:
        st.markdown("**Itemized Scheduled Absence Activities & Net Billable Deductions**")
        df_rs = absence_res["summary_by_reason"].copy()
        show_rs_cols = ["Scheduled Activity", "gross_hours", "shifts_8_5", "lunch_deducted", "net_hours", "events", "agents"]
        st.dataframe(
            df_rs[show_rs_cols].rename(columns={
                "Scheduled Activity": "Absence Reason",
                "gross_hours": "Gross Scheduled (h)",
                "shifts_8_5": "Full Shifts (Lunch Ded.)",
                "lunch_deducted": "Unpaid Lunch Deducted (h)",
                "net_hours": "Net Billable Lost (h)",
                "events": "Shift Events",
                "agents": "Agents Affected"
            }).style.format({
                "Gross Scheduled (h)": "{:,.2f}",
                "Full Shifts (Lunch Ded.)": "{:d}",
                "Unpaid Lunch Deducted (h)": "-{:,.2f}",
                "Net Billable Lost (h)": "{:,.2f}",
                "Shift Events": "{:d}",
                "Agents Affected": "{:d}"
            }),
            use_container_width=True,
            hide_index=True
        )

    with tab_r2:
        c_cat1, c_cat2 = st.columns([3, 2])
        with c_cat1:
            st.markdown("**Absence Hours by Executive Category**")
            df_cat = absence_res["summary_by_category"].copy()
            st.dataframe(
                df_cat[["Absence Category", "gross_hours", "lunch_deducted", "net_hours", "events", "agents"]].rename(columns={
                    "gross_hours": "Gross (h)",
                    "lunch_deducted": "Lunch Ded (h)",
                    "net_hours": "Net Billable Lost (h)",
                    "events": "Events",
                    "agents": "Agents"
                }).style.format({
                    "Gross (h)": "{:,.2f}",
                    "Lunch Ded (h)": "-{:,.2f}",
                    "Net Billable Lost (h)": "{:,.2f}",
                    "Events": "{:d}",
                    "Agents": "{:d}"
                }),
                use_container_width=True,
                hide_index=True
            )
        with c_cat2:
            fig_cat = px.bar(
                df_cat,
                x="net_hours",
                y="Absence Category",
                orientation="h",
                color="Absence Category",
                color_discrete_sequence=["#ef4444", "#3b82f6", "#f59e0b", "#6366f1", "#10b981", "#ec4899", "#8b5cf6"],
                text=df_cat["net_hours"].apply(lambda v: f"{v:,.1f}h"),
                title="Net Billable Lost Hours by Category"
            )
            fig_cat.update_layout(showlegend=False, height=270, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_cat, use_container_width=True)

    with tab_r3:
        st.markdown("**Department / Scheduling Unit Distribution**")
        c_dp1, c_dp2 = st.columns(2)
        with c_dp1:
            st.markdown("*Individual Absences (Excl. Facility Holiday Closure)*")
            df_dp_p = absence_res.get("summary_by_dept_pers", pd.DataFrame())
            if not df_dp_p.empty:
                st.dataframe(
                    df_dp_p[["Department", "gross_hours", "lunch_deducted", "net_hours", "events", "agents"]].rename(columns={
                        "gross_hours": "Gross (h)",
                        "lunch_deducted": "Lunch Ded (h)",
                        "net_hours": "Net Billable Lost (h)",
                        "events": "Events",
                        "agents": "Agents"
                    }).style.format({
                        "Gross (h)": "{:,.2f}",
                        "Lunch Ded (h)": "-{:,.2f}",
                        "Net Billable Lost (h)": "{:,.2f}",
                        "Events": "{:d}",
                        "Agents": "{:d}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )
        with c_dp2:
            st.markdown("*All Absences (Including Facility Holiday Closure)*")
            df_dp = absence_res["summary_by_dept"].copy()
            st.dataframe(
                df_dp[["Department", "gross_hours", "lunch_deducted", "net_hours", "events", "agents"]].rename(columns={
                    "gross_hours": "Gross (h)",
                    "lunch_deducted": "Lunch Ded (h)",
                    "net_hours": "Net Billable Lost (h)",
                    "events": "Events",
                    "agents": "Agents"
                }).style.format({
                    "Gross (h)": "{:,.2f}",
                    "Lunch Ded (h)": "-{:,.2f}",
                    "Net Billable Lost (h)": "{:,.2f}",
                    "Events": "{:d}",
                    "Agents": "{:d}"
                }),
                use_container_width=True,
                hide_index=True
            )

    with tab_r4:
        st.markdown("**Top 15 Agents by Net Billable Hours Lost (Individual Absences)**")
        df_top = absence_res["top_agents"].copy()
        if not df_top.empty:
            st.dataframe(
                df_top[["Agent", "Department", "net_hours", "gross_hours", "lunch_deducted", "events", "reasons"]].rename(columns={
                    "net_hours": "Net Billable Lost (h)",
                    "gross_hours": "Gross (h)",
                    "lunch_deducted": "Lunch Ded (h)",
                    "events": "Shifts",
                    "reasons": "Primary Reasons Cited"
                }).style.format({
                    "Net Billable Lost (h)": "{:,.2f}",
                    "Gross (h)": "{:,.2f}",
                    "Lunch Ded (h)": "-{:,.2f}",
                    "Shifts": "{:d}"
                }),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No individual agent absences recorded in this period (only facility holiday closures).")

    with tab_r5:
        st.markdown("**Complete Directory of All Absent Agents (All Reasons — Synced with Day/Week/Period Filter)**")
        raw_abs_filtered = absence_res.get("raw_absence_df", pd.DataFrame()).copy()
        if not raw_abs_filtered.empty:
            c_af1, c_af2, c_af3 = st.columns([2, 2, 2])
            with c_af1:
                reason_opts = [
                    "All Absence Reasons (Whatever Reason)",
                    "All Individual Absences (Excl. Holiday Closure)",
                ] + sorted(raw_abs_filtered["Scheduled Activity"].dropna().unique().tolist())
                sel_abs_reason = st.selectbox(
                    "Filter by Absence Reason",
                    options=reason_opts,
                    index=0,
                    key="bill_abs_all_agents_reason_filter",
                )
            with c_af2:
                cat_opts = ["All Categories"] + sorted(raw_abs_filtered["Absence Category"].dropna().unique().tolist())
                sel_abs_cat = st.selectbox(
                    "Filter by Business Category",
                    options=cat_opts,
                    index=0,
                    key="bill_abs_all_agents_cat_filter",
                )
            with c_af3:
                search_abs_agent = st.text_input(
                    "Search Absent Agent Name",
                    placeholder="Type agent name...",
                    key="bill_abs_all_agents_search",
                )

            df_sub_abs = raw_abs_filtered.copy()
            if sel_abs_reason == "All Individual Absences (Excl. Holiday Closure)":
                is_hol_mask = df_sub_abs["Scheduled Activity"].str.lower().str.contains("holiday|office closed")
                if "Absence Category" in df_sub_abs.columns:
                    is_hol_mask = is_hol_mask | (df_sub_abs["Absence Category"] == "Holiday / Facility Closure")
                df_sub_abs = df_sub_abs[~is_hol_mask]
            elif sel_abs_reason != "All Absence Reasons (Whatever Reason)":
                df_sub_abs = df_sub_abs[df_sub_abs["Scheduled Activity"] == sel_abs_reason]

            if sel_abs_cat != "All Categories":
                df_sub_abs = df_sub_abs[df_sub_abs["Absence Category"] == sel_abs_cat]

            if search_abs_agent.strip():
                df_sub_abs = df_sub_abs[df_sub_abs["Agent"].str.contains(search_abs_agent.strip(), case=False, na=False)]

            if not df_sub_abs.empty:
                tot_sub_agents = df_sub_abs["Agent"].nunique()
                tot_sub_events = len(df_sub_abs)
                tot_sub_gross = df_sub_abs["Gross Hours"].sum()
                tot_sub_lunch = df_sub_abs["Lunch Deducted (Hours)"].sum()
                tot_sub_net = df_sub_abs["Net Billable Lost Hours"].sum()

                st.markdown(f"""
                <div style="background-color: var(--secondary-background-color); border-left: 4px solid #ef4444; border-radius: 6px; padding: 10px 14px; margin-bottom: 12px; font-size: 0.88rem;">
                    <strong>Filtered Absence Summary:</strong> {tot_sub_agents} Unique Absent Agents &nbsp;|&nbsp;
                    {tot_sub_events} Absence Shifts/Events &nbsp;|&nbsp;
                    <strong>Gross Scheduled:</strong> {tot_sub_gross:,.2f} hrs &nbsp;|&nbsp;
                    <strong>Lunch Deducted:</strong> -{tot_sub_lunch:,.2f} hrs &nbsp;|&nbsp;
                    <strong style="color: #ef4444;">Net Billable Lost: {tot_sub_net:,.2f} hrs</strong>
                </div>
                """, unsafe_allow_html=True)

                # Build aggregated All Absent Agents table from the filtered subset
                df_all_ag_agg = df_sub_abs.groupby(["Agent", "Department"]).agg(
                    net_hours=("Net Billable Lost Hours", "sum"),
                    gross_hours=("Gross Hours", "sum"),
                    lunch_deducted=("Lunch Deducted (Hours)", "sum"),
                    events=("Gross Hours", "count"),
                    reasons=("Scheduled Activity", lambda x: ", ".join(sorted(x.unique()))),
                    categories=("Absence Category", lambda x: ", ".join(sorted(x.unique()))),
                    dates=("Date", lambda x: ", ".join(sorted(set(str(v) for v in x if str(v).strip())))),
                ).reset_index().sort_values(by=["net_hours", "Agent"], ascending=[False, True])

                st.markdown("**1. All Absent Agents Summary (Aggregated per Agent for Selected Period)**")
                st.dataframe(
                    df_all_ag_agg[["Agent", "Department", "reasons", "categories", "dates", "events", "gross_hours", "lunch_deducted", "net_hours"]].rename(columns={
                        "reasons": "Absence Reason(s)",
                        "categories": "Business Category",
                        "dates": "Absence Date(s)",
                        "events": "Shifts Missed",
                        "gross_hours": "Gross Scheduled (h)",
                        "lunch_deducted": "Lunch Deducted (h)",
                        "net_hours": "Net Billable Lost (h)",
                    }).style.format({
                        "Shifts Missed": "{:d}",
                        "Gross Scheduled (h)": "{:,.2f}",
                        "Lunch Deducted (h)": "-{:,.2f}",
                        "Net Billable Lost (h)": "{:,.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

                st.markdown("**2. Day-by-Day Individual Absence Event Log**")
                df_event_log = df_sub_abs[["Date", "Agent", "Department", "Scheduled Activity", "Absence Category", "Gross Hours", "Lunch Deducted (Hours)", "Net Billable Lost Hours"]].sort_values(
                    by=["Date", "Net Billable Lost Hours", "Agent"], ascending=[False, False, True]
                )
                st.dataframe(
                    df_event_log.rename(columns={
                        "Scheduled Activity": "Absence Reason",
                        "Gross Hours": "Gross Scheduled (h)",
                        "Lunch Deducted (Hours)": "Lunch Deducted (h)",
                        "Net Billable Lost Hours": "Net Billable Lost (h)",
                    }).style.format({
                        "Gross Scheduled (h)": "{:,.2f}",
                        "Lunch Deducted (h)": "-{:,.2f}",
                        "Net Billable Lost (h)": "{:,.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No absent agents matched the selected reason or search filter.")
        else:
            st.info("No absent agents found in the selected time period.")

    with tab_r6:
        st.markdown("""
        ### Perspective 2: Workforce Audit & Realized Revenue Standard
        
        In commercial contact center agreements, billing reconciliation distinguishes between **Scheduled Attendance Roster Blocks** and **Realized Invoiced Work Capacity**:
        
        1. **The 30-Minute Lunch Rule:**
           * A standard full shift schedule covers **8.50 hours** from start to end (e.g. 09:00 to 17:30 or 13:30 to 22:00).
           * This shift contains **8.00 billable work hours** and **30 minutes (0.50 hours) of unpaid lunch**.
           * Under client contract terms, lunch is **never billed** to the client.
           
        2. **Realized Capacity Impact:**
           * If an agent is absent for that shift, the business loses the **8.00 hours of productive capacity** that could have been invoiced, not 8.50 hours.
           * Subtracting 30 minutes from each full 8.5-hour scheduled absence aligns capacity planning with real accounting.
           
        3. **Demonstrated Case Study (`Absent-Consecutive`):**
           * **Jay Sono** (Sep 30, 09:00–17:30): 8.50h Gross − 0.50h Lunch = **8.00h Net Billable**
           * **Jenniffer Maja** (Sep 18, 13:30–22:00): 8.50h Gross − 0.50h Lunch = **8.00h Net Billable**
           * **Total `Absent-Consecutive`:** 17.00h Gross − 1.00h Lunch = **16.00h Net Billable Capacity Lost**.
        """)


def render_financial_mode_absence_section(absence_res: Dict[str, Any]):
    """
    Renders the Monetized Agent Absence & Revenue Loss Audit in Financial Revenue & Billing Audit mode
    under Perspective 2 (Net Billable Hours).
    """
    import streamlit as st
    import plotly.express as px

    if not absence_res or not absence_res.get("has_data"):
        st.info("No scheduled absence events found in the current filtered dataset.")
        return

    k = absence_res["kpis"]
    p_net = k["personal_net_billable_hours"]
    p_usd = k["personal_cost_usd"]
    p_zar = k["personal_cost_zar"]
    p_agents = k["personal_agents"]
    hol_usd = k["holiday_cost_usd"]
    hol_zar = k["holiday_cost_zar"]
    hol_net = k["holiday_net_hours"]
    all_usd = k["all_cost_usd"]
    all_zar = k["all_cost_zar"]
    all_net = k["all_net_billable_hours"]

    cats = k.get("categories", {})
    unp = cats.get("Unplanned Absence / NCNS", {})
    sick = cats.get("Sick Leave / Medical", {})
    pto = cats.get("Paid Time Off (PTO / VTO)", {})
    loa = cats.get("Leave of Absence (LOA)", {})
    app = cats.get("Approved Manager Excusal", {})
    part = cats.get("Partial Shift / Left Early", {})

    st.markdown('<div class="section-title">Agent Absence Financial Loss & Capacity Audit (Perspective 2)</div>', unsafe_allow_html=True)
    st.caption("Quantifies the financial revenue loss and capacity drain from agent absenteeism in both USD ($) and South African Rand (ZAR / R), computed directly from Perspective 2 Net Billable Hours.")

    # Top Financial KPI Cards
    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card kpi-accent-rose">
            <div class="kpi-label">Personal Absences Revenue Loss</div>
            <div style="font-size: 0.95rem; font-weight: 600; color: #dc2626; margin-bottom: 2px;">-${p_usd:,.2f}</div>
            <div class="kpi-value" style="color: #b91c1c; font-size: 1.55rem; font-weight: 800;">-R {p_zar:,.2f}</div>
            <div class="kpi-subtext">{p_net:,.2f} net billable hours lost across {p_agents} agents</div>
        </div>
        <div class="kpi-card kpi-accent-rose">
            <div class="kpi-label">Unplanned / NCNS Cost</div>
            <div style="font-size: 0.95rem; font-weight: 600; color: #dc2626; margin-bottom: 2px;">-${unp.get('cost_usd', 0.0):,.2f}</div>
            <div class="kpi-value" style="color: #b91c1c; font-size: 1.55rem; font-weight: 800;">-R {unp.get('cost_zar', 0.0):,.2f}</div>
            <div class="kpi-subtext">{unp.get('net_hours', 0.0):,.2f} net hrs ({unp.get('agents', 0)} agents)</div>
        </div>
        <div class="kpi-card kpi-accent-amber">
            <div class="kpi-label">Sick Leave & Medical Cost</div>
            <div style="font-size: 0.95rem; font-weight: 600; color: #d97706; margin-bottom: 2px;">-${sick.get('cost_usd', 0.0):,.2f}</div>
            <div class="kpi-value" style="color: #b45309; font-size: 1.55rem; font-weight: 800;">-R {sick.get('cost_zar', 0.0):,.2f}</div>
            <div class="kpi-subtext">{sick.get('net_hours', 0.0):,.2f} net hrs ({sick.get('agents', 0)} agents)</div>
        </div>
        <div class="kpi-card kpi-accent-blue">
            <div class="kpi-label">Paid Time Off (PTO / VTO) Spend</div>
            <div style="font-size: 0.95rem; font-weight: 600; color: #2563eb; margin-bottom: 2px;">-${pto.get('cost_usd', 0.0):,.2f}</div>
            <div class="kpi-value" style="color: #1e3a8a; font-size: 1.55rem; font-weight: 800;">-R {pto.get('cost_zar', 0.0):,.2f}</div>
            <div class="kpi-subtext">{pto.get('net_hours', 0.0):,.2f} net hrs ({pto.get('agents', 0)} agents)</div>
        </div>
        <div class="kpi-card kpi-accent-indigo">
            <div class="kpi-label">Leave of Absence (LOA) Loss</div>
            <div style="font-size: 0.95rem; font-weight: 600; color: #4f46e5; margin-bottom: 2px;">-${loa.get('cost_usd', 0.0):,.2f}</div>
            <div class="kpi-value" style="color: #4338ca; font-size: 1.55rem; font-weight: 800;">-R {loa.get('cost_zar', 0.0):,.2f}</div>
            <div class="kpi-subtext">{loa.get('net_hours', 0.0):,.2f} net hrs ({loa.get('agents', 0)} agents)</div>
        </div>
        <div class="kpi-card kpi-accent-emerald">
            <div class="kpi-label">Manager Approved Excusal Cost</div>
            <div style="font-size: 0.95rem; font-weight: 600; color: #16a34a; margin-bottom: 2px;">-${app.get('cost_usd', 0.0):,.2f}</div>
            <div class="kpi-value" style="color: #15803d; font-size: 1.55rem; font-weight: 800;">-R {app.get('cost_zar', 0.0):,.2f}</div>
            <div class="kpi-subtext">{app.get('net_hours', 0.0):,.2f} net hrs ({app.get('agents', 0)} agents)</div>
        </div>
        <div class="kpi-card kpi-accent-amber">
            <div class="kpi-label">Partial Shift / Left Early Cost</div>
            <div style="font-size: 0.95rem; font-weight: 600; color: #d97706; margin-bottom: 2px;">-${part.get('cost_usd', 0.0):,.2f}</div>
            <div class="kpi-value" style="color: #b45309; font-size: 1.55rem; font-weight: 800;">-R {part.get('cost_zar', 0.0):,.2f}</div>
            <div class="kpi-subtext">{part.get('net_hours', 0.0):,.2f} net hrs ({part.get('agents', 0)} agents)</div>
        </div>
        <div class="kpi-card kpi-accent-blue">
            <div class="kpi-label">Facility Holiday Closure Impact</div>
            <div style="font-size: 0.95rem; font-weight: 600; color: #2563eb; margin-bottom: 2px;">-${hol_usd:,.2f}</div>
            <div class="kpi-value" style="color: #1e3a8a; font-size: 1.55rem; font-weight: 800;">-R {hol_zar:,.2f}</div>
            <div class="kpi-subtext">{hol_net:,.2f} net hrs (Office Closed)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Interactive Financial Drilldown Tabs
    f_tab1, f_tab2, f_tab3, f_tab4 = st.tabs([
        "Financial Impact by Reason",
        "Category Financial Allocation",
        "Department Financial Loss",
        "Top Absent Agents Financial Loss"
    ])

    with f_tab1:
        st.markdown("**Realized Revenue Loss by Scheduled Absence Activity**")
        df_fr = absence_res["summary_by_reason"].copy()
        st.dataframe(
            df_fr[["Scheduled Activity", "net_hours", "cost_usd", "cost_zar", "events", "agents"]].rename(columns={
                "Scheduled Activity": "Absence Reason",
                "net_hours": "Net Billable Lost (h)",
                "cost_usd": "Loss ($ USD)",
                "cost_zar": "Loss (R ZAR)",
                "events": "Events",
                "agents": "Agents"
            }).style.format({
                "Net Billable Lost (h)": "{:,.2f}",
                "Loss ($ USD)": "${:,.2f}",
                "Loss (R ZAR)": "R {:,.2f}",
                "Events": "{:d}",
                "Agents": "{:d}"
            }),
            use_container_width=True,
            hide_index=True
        )

    with f_tab2:
        c_fc1, c_fc2 = st.columns([3, 2])
        with c_fc1:
            st.markdown("**Financial Loss Allocation by Business Category**")
            df_fc = absence_res["summary_by_category"].copy()
            st.dataframe(
                df_fc[["Absence Category", "net_hours", "cost_usd", "cost_zar", "agents"]].rename(columns={
                    "net_hours": "Net Billable (h)",
                    "cost_usd": "Loss ($ USD)",
                    "cost_zar": "Loss (R ZAR)",
                    "agents": "Agents"
                }).style.format({
                    "Net Billable (h)": "{:,.2f}",
                    "Loss ($ USD)": "${:,.2f}",
                    "Loss (R ZAR)": "R {:,.2f}",
                    "Agents": "{:d}"
                }),
                use_container_width=True,
                hide_index=True
            )
        with c_fc2:
            fig_pie_abs = px.pie(
                df_fc,
                names="Absence Category",
                values="cost_usd",
                title="Absence Financial Allocation ($ USD)",
                hole=0.4,
                color_discrete_sequence=["#ef4444", "#3b82f6", "#f59e0b", "#6366f1", "#10b981", "#ec4899", "#8b5cf6"]
            )
            fig_pie_abs.update_layout(height=270, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_pie_abs, use_container_width=True)

    with f_tab3:
        st.markdown("**Department Financial Capacity Loss Breakdown**")
        df_fd = absence_res["summary_by_dept"].copy()
        st.dataframe(
            df_fd[["Department", "net_hours", "cost_usd", "cost_zar", "agents", "events"]].rename(columns={
                "net_hours": "Net Billable Lost (h)",
                "cost_usd": "Financial Impact ($ USD)",
                "cost_zar": "Financial Impact (R ZAR)",
                "agents": "Agents",
                "events": "Events"
            }).style.format({
                "Net Billable Lost (h)": "{:,.2f}",
                "Financial Impact ($ USD)": "${:,.2f}",
                "Financial Impact (R ZAR)": "R {:,.2f}",
                "Agents": "{:d}",
                "Events": "{:d}"
            }),
            use_container_width=True,
            hide_index=True
        )

    with f_tab4:
        st.markdown("**Top 15 Agents by Financial Revenue Loss (Individual Absences)**")
        df_fa = absence_res["top_agents"].copy()
        if not df_fa.empty:
            st.dataframe(
                df_fa[["Agent", "Department", "net_hours", "cost_usd", "cost_zar", "events", "reasons"]].rename(columns={
                    "net_hours": "Net Billable Lost (h)",
                    "cost_usd": "Capacity Loss ($ USD)",
                    "cost_zar": "Capacity Loss (R ZAR)",
                    "events": "Shifts Missed",
                    "reasons": "Primary Reasons Cited"
                }).style.format({
                    "Net Billable Lost (h)": "{:,.2f}",
                    "Capacity Loss ($ USD)": "${:,.2f}",
                    "Capacity Loss (R ZAR)": "R {:,.2f}",
                    "Shifts Missed": "{:d}"
                }),
                use_container_width=True,
                hide_index=True
            )

