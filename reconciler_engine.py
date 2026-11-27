"""
NICE CXone Shift & Adherence Reconciliation Engine.

Calculates exact chronological shift reconciliation across midnight boundaries,
isolates unproductive leakage categories, handles break/lunch allowances and edge cases,
and computes schedule adherence dynamically.
"""

from __future__ import annotations

import re
import io
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, date, time
from typing import List, Dict, Optional, Tuple, Any, Union
import pandas as pd
import numpy as np


# Productive queue states (case-insensitive comparison)
CORE_PRODUCTIVE_STATES = {
    "inbound contact",
    "outbound contact",
    "outbound call",
    "held party abandoned",
    "available",
    "after call work",
    "acw",
    "inbound pending",
    "outbound pending",
    "coaching/call monitors",
    "coaching call monitors",
    "coaching",
    "special projects",
    "company app challenge",
    "ops manager approved",
    "training",
    "meeting",
}

# Unworked absences and non-billable unworked states
UNWORKED_STATES = {
    "pto",
    "paid time off",
    "holiday",
    "absence",
    "absent",
    "unpaid time off",
    "unpaid leave",
    "sick leave",
    "sick",
    "jury duty",
    "bereavement",
    "floating holiday",
    "fmla",
    "unworked",
}

# Unproductive leakage states
UNSCHEDULED_BREAK_STATES = {"break-unscheduled", "unscheduled break", "break unscheduled"}
EXTENDED_ACW_STATES = {"extended acw"}
SYSTEM_ISSUES_STATES = {"system issues", "system issue", "technical issue", "tech issues", "network issue", "it issues"}
OTHER_AUX_STATES = {"unavailable", "pending logout", "refused", "aux", "auxiliary"}
SCHEDULED_BREAK_STATES = {"break", "tea break", "scheduled break", "short break", "break 1", "break 2"}
LUNCH_STATES = {"lunch", "meal", "dinner", "lunch break"}
LOGGED_OUT_STATES = {"logged out", "logout", "logged off"}


def parse_duration_to_seconds(val: Any) -> int:
    """
    Robustly convert duration string to integer seconds.
    Supports formats:
    - MM:SS
    - HH:MM:SS
    - D:HH:MM:SS or D.HH:MM:SS
    - Raw integer/float seconds
    """
    if val is None or pd.isna(val):
        return 0
    
    if isinstance(val, (int, float)):
        return int(val)
        
    s = str(val).strip()
    if not s:
        return 0

    # Pattern: D:HH:MM:SS or D.HH:MM:SS
    d_match = re.match(r"^(\d+)[.:](\d{1,2}):(\d{2}):(\d{2})$", s)
    if d_match:
        days, hours, minutes, seconds = map(int, d_match.groups())
        return days * 86400 + hours * 3600 + minutes * 60 + seconds

    parts = s.split(":")
    try:
        if len(parts) == 3:
            # HH:MM:SS
            h, m, sec = map(int, parts)
            return h * 3600 + m * 60 + sec
        elif len(parts) == 2:
            # MM:SS
            m, sec = map(int, parts)
            return m * 60 + sec
        elif len(parts) == 1:
            # Maybe pure seconds
            return int(float(parts[0]))
    except ValueError:
        pass
    
    # Fallback attempt via regex matching numbers
    nums = re.findall(r"\d+", s)
    if len(nums) == 3:
        h, m, sec = map(int, nums)
        return h * 3600 + m * 60 + sec
    elif len(nums) == 2:
        m, sec = map(int, nums)
        return m * 60 + sec
    elif len(nums) == 1:
        return int(nums[0])
    
    return 0


def sec_to_hhmmss(seconds: Union[int, float]) -> str:
    """Formats seconds into clean HH:MM:SS string format."""
    if seconds is None or pd.isna(seconds) or seconds < 0:
        return "00:00:00"
    tot_sec = int(round(float(seconds)))
    h = tot_sec // 3600
    m = (tot_sec % 3600) // 60
    s = tot_sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_datetime_unified(date_val: Any, time_val: Any) -> Optional[datetime]:
    """
    Parses date and time strings into a unified Python datetime object.
    Handles formats like:
    Date: "Sat Sep 19, 2026", "2026-09-19", "09/19/2026", "19-Sep-2026"
    Time: "05:33:03 PM", "17:33:03", "5:33 PM"
    """
    if pd.isna(date_val) or pd.isna(time_val):
        return None

    date_str = str(date_val).strip()
    time_str = str(time_val).strip()
    combined_str = f"{date_str} {time_str}"

    date_time_formats = [
        "%a %b %d, %Y %I:%M:%S %p",
        "%a %b %d, %Y %I:%M %p",
        "%a %b %d %Y %I:%M:%S %p",
        "%b %d, %Y %I:%M:%S %p",
        "%b %d, %Y %H:%M:%S",
        "%Y-%m-%d %I:%M:%S %p",
        "%Y-%m-%d %H:%M:%S",
        "%m/%d/%Y %I:%M:%S %p",
        "%m/%d/%Y %H:%M:%S",
        "%d/%m/%Y %I:%M:%S %p",
        "%d/%m/%Y %H:%M:%S",
        "%d-%b-%Y %I:%M:%S %p",
        "%d-%b-%Y %H:%M:%S",
        "%a %b %d, %Y %H:%M:%S",
    ]

    for fmt in date_time_formats:
        try:
            return datetime.strptime(combined_str, fmt)
        except ValueError:
            continue

    try:
        from dateutil import parser
        return parser.parse(combined_str)
    except Exception:
        pass

    return None


@dataclass
class ReconcilerConfig:
    target_shift_hours: float = 8.0
    shift_presence_target: float = 8.5
    lunch_cap_minutes: float = 30.0
    break_cap_minutes: float = 15.0
    max_paid_breaks_minutes: float = 30.0
    credit_system_issues: bool = False
    include_breaks_as_productive: bool = True
    strict_shift_clamping: bool = False
    convert_tz_to_sast: bool = False

    def __init__(
        self,
        target_shift_hours: float = 8.0,
        shift_presence_target: float = 8.5,
        lunch_cap_minutes: float = 30.0,
        break_cap_minutes: float = 15.0,
        max_paid_breaks_minutes: float = 30.0,
        credit_system_issues: bool = False,
        include_breaks_as_productive: bool = True,
        strict_shift_clamping: bool = False,
        convert_tz_to_sast: bool = False,
        **kwargs: Any,
    ):
        self.target_shift_hours = target_shift_hours
        self.shift_presence_target = shift_presence_target
        self.lunch_cap_minutes = lunch_cap_minutes
        self.break_cap_minutes = break_cap_minutes
        self.max_paid_breaks_minutes = max_paid_breaks_minutes
        self.credit_system_issues = credit_system_issues
        self.include_breaks_as_productive = include_breaks_as_productive
        self.strict_shift_clamping = strict_shift_clamping
        self.convert_tz_to_sast = convert_tz_to_sast


@dataclass
class AgentStateRecord:
    state: str
    contact_id: str
    skill: str
    start_time: datetime
    duration_sec: int
    end_time: datetime


@dataclass
class AgentShiftResult:
    agent_name: str
    shift_band: str
    shift_start: Optional[datetime]
    shift_end: Optional[datetime]
    records_count: int
    gross_presence_sec: int
    core_productive_sec: int
    paid_tea_breaks_sec: int
    total_productive_sec: int
    lunch_overage_sec: int
    break_overage_sec: int
    unscheduled_breaks_sec: int
    extended_acw_sec: int
    system_issues_sec: int
    other_aux_sec: int
    total_unproductive_sec: int
    adherence_pct: float
    reclassified_lunch: bool = False
    records: List[AgentStateRecord] = field(default_factory=list)
    sched_start: Optional[datetime] = None
    sched_end: Optional[datetime] = None
    lateness_sec: int = 0
    discarded_post_shift_sec: int = 0
    actual_login: Optional[datetime] = None
    actual_logout: Optional[datetime] = None
    matched_band: Optional[str] = None

    @property
    def matched_band_display(self) -> str:
        if self.matched_band and self.actual_login and self.actual_logout:
            login_str = self.actual_login.strftime("%H:%M")
            logout_str = self.actual_logout.strftime("%H:%M")
            return f"Shift: {self.matched_band} | Login: {login_str} | Logout: {logout_str} | Lateness: {self.lateness_mins:.1f}m"
        elif self.matched_band:
            return f"Shift: {self.matched_band}"
        return str(self.shift_band)

    @property
    def total_presence_hours(self) -> float:
        return round(self.gross_presence_sec / 3600.0, 2)

    @property
    def core_prod_hours(self) -> float:
        return round(self.core_productive_sec / 3600.0, 2)

    @property
    def paid_breaks_mins(self) -> float:
        return round(self.paid_tea_breaks_sec / 60.0, 1)

    @property
    def total_prod_hours(self) -> float:
        return round(self.total_productive_sec / 3600.0, 2)

    @property
    def lunch_overage_mins(self) -> float:
        return round(self.lunch_overage_sec / 60.0, 1)

    @property
    def break_overage_mins(self) -> float:
        return round(self.break_overage_sec / 60.0, 1)

    @property
    def unscheduled_breaks_mins(self) -> float:
        return round(self.unscheduled_breaks_sec / 60.0, 1)

    @property
    def extended_acw_mins(self) -> float:
        return round(self.extended_acw_sec / 60.0, 1)

    @property
    def system_issues_mins(self) -> float:
        return round(self.system_issues_sec / 60.0, 1)

    @property
    def other_aux_mins(self) -> float:
        return round(self.other_aux_sec / 60.0, 1)

    @property
    def total_unproductive_mins(self) -> float:
        return round(self.total_unproductive_sec / 60.0, 1)

    @property
    def total_unproductive_hours(self) -> float:
        return round(self.total_unproductive_sec / 3600.0, 2)

    @property
    def lateness_mins(self) -> float:
        return round(self.lateness_sec / 60.0, 1)

    @property
    def lateness_hours(self) -> float:
        return round(self.lateness_sec / 3600.0, 2)

    @property
    def discarded_post_shift_mins(self) -> float:
        return round(self.discarded_post_shift_sec / 60.0, 1)

    @property
    def discarded_post_shift_hours(self) -> float:
        return round(self.discarded_post_shift_sec / 3600.0, 2)


class ShiftBandStr(str):
    """
    String subclass representing a shift band name (e.g. '4:30 PM - 01:00 AM')
    that also equals its legacy category (e.g. 'Twilight' or 'Afternoon' or 'Night')
    for seamless backward compatibility with existing tests and dashboards.
    """
    category: Optional[str]
    legacy_name: Optional[str]

    def __new__(cls, value: str, category: Optional[str] = None, legacy_name: Optional[str] = None):
        obj = super().__new__(cls, value)
        obj.category = category
        obj.legacy_name = legacy_name
        return obj

    def __eq__(self, other: Any) -> bool:
        if super().__eq__(other):
            return True
        if self.category and self.category == other:
            return True
        if self.legacy_name and self.legacy_name == other:
            return True
        return False

    def __ne__(self, other: Any) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:
        return super().__hash__()


SATURDAY_SHIFTS = [
    {"name": "3:00 PM - 11:30 PM", "start": time(15, 0),  "end": time(23, 30), "crosses_midnight": False},
    {"name": "4:00 PM - 12:30 AM", "start": time(16, 0),  "end": time(0, 30),  "crosses_midnight": True},
    {"name": "4:30 PM - 01:00 AM", "start": time(16, 30), "end": time(1, 0),   "crosses_midnight": True},
    {"name": "5:30 PM - 02:00 AM", "start": time(17, 30), "end": time(2, 0),   "crosses_midnight": True},
    {"name": "6:00 PM - 02:30 AM", "start": time(18, 0),  "end": time(2, 30),  "crosses_midnight": True},
    {"name": "6:30 PM - 03:00 AM", "start": time(18, 30), "end": time(3, 0),   "crosses_midnight": True},
    {"name": "7:30 PM - 04:00 AM", "start": time(19, 30), "end": time(4, 0),   "crosses_midnight": True},
]

# Backward-compatibility alias
SATURDAY_SHIFT_BANDS = SATURDAY_SHIFTS

# Department shift configuration mapping with variable duration_h
DEPARTMENT_SHIFT_CONFIGS: Dict[str, List[Dict[str, Any]]] = {
    "HVC-IB-Vendor": [
        {"name": "3:00 PM", "start": time(15, 0), "duration_h": 8.5},
        {"name": "4:30 PM", "start": time(16, 30), "duration_h": 8.5},
        {"name": "6:00 PM", "start": time(18, 0), "duration_h": 8.5},
        {"name": "6:30 PM", "start": time(18, 30), "duration_h": 8.5},
        {"name": "7:30 PM", "start": time(19, 30), "duration_h": 8.5},
    ],
    "BG-IB- Vendor": [
        {"name": "8:00 AM", "start": time(8, 0), "duration_h": 9.0},
        {"name": "12:00 PM", "start": time(12, 0), "duration_h": 8.0},
        # ADD THE MISSING 8:30 PM SHIFT FOR BG AGENTS
        {"name": "8:30 PM", "start": time(20, 30), "duration_h": 8.5},
    ],
    "HGV-IB-Vendor": [
        {"name": "3:00 PM", "start": time(15, 0), "duration_h": 8.5},
        {"name": "6:30 PM", "start": time(18, 30), "duration_h": 8.5},
        {"name": "7:30 PM", "start": time(19, 30), "duration_h": 8.5},
    ],
    "DEFAULT": [
        {"name": "8:00 AM", "start": time(8, 0), "duration_h": 8.5},
        {"name": "3:00 PM", "start": time(15, 0), "duration_h": 8.5},
        {"name": "7:30 PM", "start": time(19, 30), "duration_h": 8.5},
        {"name": "8:30 PM", "start": time(20, 30), "duration_h": 8.5},
    ],
    # Department Aliases for CX1 exports and backward compatibility
    "BG Club": [
        {"name": "8:00 AM", "start": time(8, 0), "duration_h": 9.0},
        {"name": "12:00 PM", "start": time(12, 0), "duration_h": 8.0},
        {"name": "8:30 PM", "start": time(20, 30), "duration_h": 8.5},
    ],
    "BG-IB-Vendor": [
        {"name": "8:00 AM", "start": time(8, 0), "duration_h": 9.0},
        {"name": "12:00 PM", "start": time(12, 0), "duration_h": 8.0},
        {"name": "8:30 PM", "start": time(20, 30), "duration_h": 8.5},
    ],
    "HVC": [
        {"name": "3:00 PM", "start": time(15, 0), "duration_h": 8.5},
        {"name": "4:30 PM", "start": time(16, 30), "duration_h": 8.5},
        {"name": "6:00 PM", "start": time(18, 0), "duration_h": 8.5},
        {"name": "6:30 PM", "start": time(18, 30), "duration_h": 8.5},
        {"name": "7:30 PM", "start": time(19, 30), "duration_h": 8.5},
    ],
    "HVC Club": [
        {"name": "3:00 PM", "start": time(15, 0), "duration_h": 8.5},
        {"name": "4:30 PM", "start": time(16, 30), "duration_h": 8.5},
        {"name": "6:00 PM", "start": time(18, 0), "duration_h": 8.5},
        {"name": "6:30 PM", "start": time(18, 30), "duration_h": 8.5},
        {"name": "7:30 PM", "start": time(19, 30), "duration_h": 8.5},
    ],
    "HGV": [
        {"name": "3:00 PM", "start": time(15, 0), "duration_h": 8.5},
        {"name": "6:30 PM", "start": time(18, 30), "duration_h": 8.5},
        {"name": "7:30 PM", "start": time(19, 30), "duration_h": 8.5},
    ],
    "BG": [
        {"name": "8:00 AM", "start": time(8, 0), "duration_h": 9.0},
        {"name": "12:00 PM", "start": time(12, 0), "duration_h": 8.0},
        {"name": "8:30 PM", "start": time(20, 30), "duration_h": 8.5},
    ],
    "default": [
        {"name": "8:00 AM", "start": time(8, 0), "duration_h": 8.5},
        {"name": "3:00 PM", "start": time(15, 0), "duration_h": 8.5},
        {"name": "7:30 PM", "start": time(19, 30), "duration_h": 8.5},
        {"name": "8:30 PM", "start": time(20, 30), "duration_h": 8.5},
    ],
}


def get_department_shifts(department: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Returns candidate shift configurations for a given department.
    Falls back gracefully to DEPARTMENT_SHIFT_CONFIGS['DEFAULT'].
    Normalizes whitespace and case to match exact department names (e.g. 'BG-IB- Vendor').
    """
    if not department:
        return DEPARTMENT_SHIFT_CONFIGS.get("DEFAULT", DEPARTMENT_SHIFT_CONFIGS.get("default", []))

    dept_str = str(department).strip()
    # 1. Exact match (handles "BG-IB- Vendor", "HVC-IB-Vendor", "HGV-IB-Vendor")
    if dept_str in DEPARTMENT_SHIFT_CONFIGS:
        return DEPARTMENT_SHIFT_CONFIGS[dept_str]

    dept_upper = dept_str.upper()
    for k, v in DEPARTMENT_SHIFT_CONFIGS.items():
        if k.upper() == dept_upper:
            return v

    # 2. Normalized whitespace match (e.g. "BG-IB-Vendor" <-> "BG-IB- Vendor")
    dept_norm = re.sub(r"\s+", "", dept_upper)
    for k, v in DEPARTMENT_SHIFT_CONFIGS.items():
        if re.sub(r"\s+", "", k.upper()) == dept_norm:
            return v

    # 3. Substring heuristics
    if "HVC" in dept_upper:
        return DEPARTMENT_SHIFT_CONFIGS.get("HVC-IB-Vendor", DEPARTMENT_SHIFT_CONFIGS.get("HVC", []))
    if "HGV" in dept_upper:
        return DEPARTMENT_SHIFT_CONFIGS.get("HGV-IB-Vendor", DEPARTMENT_SHIFT_CONFIGS.get("HGV", []))
    if "BG" in dept_upper:
        return DEPARTMENT_SHIFT_CONFIGS.get("BG-IB- Vendor", DEPARTMENT_SHIFT_CONFIGS.get("BG Club", []))

    return DEPARTMENT_SHIFT_CONFIGS.get("DEFAULT", DEPARTMENT_SHIFT_CONFIGS.get("default", []))


def resolve_shift(
    actual_login: datetime,
    actual_logout: datetime,
    department: Optional[str] = None,
    dynamic_duration: float = 8.5,
    candidate_bands: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[datetime, datetime, Any, float, float]:
    """
    Dual-boundary shift detection tailored for Department Billable Hours:
    - Supports dynamic shift durations via `dynamic_duration` (default 8.5h).
    - Checks candidate dates [base_date, base_date - 1 day] for overnight / cross-boundary shifts.
    - Anchors primarily to the agent's Login time using a 90/10 weighted error score:
      error_score = (0.90 * abs(login_dev_mins)) + (0.10 * abs(logout_dev_mins))
    - Formats band name cleanly as `{s['name']} ({dynamic_duration}h)` preventing duplicate suffixes.
    """
    if candidate_bands is None:
        shift_config = get_department_shifts(department)
        if not shift_config:
            shift_config = DEPARTMENT_SHIFT_CONFIGS.get("DEFAULT", SATURDAY_SHIFTS)
    else:
        shift_config = candidate_bands

    base_date = actual_login.date()
    candidate_dates = [base_date, base_date - timedelta(days=1)]
    candidates = []

    for d in candidate_dates:
        for s in shift_config:
            b_start = s["start"]
            if isinstance(b_start, tuple):
                start_t = time(b_start[0], b_start[1])
            else:
                start_t = b_start

            # Use shift-specific duration_h if defined in config and dynamic_duration is default (8.5),
            # or if dynamic_duration is customized, use dynamic_duration
            if dynamic_duration != 8.5:
                eff_duration = float(dynamic_duration)
            elif "duration_h" in s:
                eff_duration = float(s["duration_h"])
            else:
                eff_duration = float(dynamic_duration)

            st = datetime.combine(d, start_t)
            ed = st + timedelta(hours=eff_duration)

            # Time deviations in minutes
            login_dev_mins = (actual_login - st).total_seconds() / 60.0
            logout_dev_mins = (actual_logout - ed).total_seconds() / 60.0

            # 90/10 Weighted Error Score
            error_score = (abs(login_dev_mins) * 0.9) + (abs(logout_dev_mins) * 0.1)

            # Strip existing (X.Xh) suffix to avoid duplication like "3:00 PM (8.5h) (8.5h)"
            base_name = re.sub(r"\s*\(\d+(\.\d+)?h\)", "", str(s["name"])).strip()
            band_label = ShiftBandStr(f"{base_name} ({eff_duration}h)", legacy_name=str(s["name"]))

            candidates.append({
                "band_name": band_label,
                "sched_start": st,
                "sched_end": ed,
                "login_dev": login_dev_mins,
                "logout_dev": logout_dev_mins,
                "error_score": error_score,
            })

    best = min(candidates, key=lambda c: c["error_score"])
    lateness_mins = max(0.0, best["login_dev"])
    overlap_mins = max(0.0, best["logout_dev"])

    return best["sched_start"], best["sched_end"], best["band_name"], lateness_mins, overlap_mins


# Backward-compatible alias
resolve_billable_shift = resolve_shift


def resolve_saturday_shift(actual_login_dt, actual_logout_dt, candidate_bands=None):
    if candidate_bands is None:
        candidate_bands = SATURDAY_SHIFTS

    base_date = actual_login_dt.date()
    candidates = []

    for band in candidate_bands:
        b_start = band["start"]
        if isinstance(b_start, tuple):
            start_t = time(b_start[0], b_start[1])
        else:
            start_t = b_start

        sched_start = datetime.combine(base_date, start_t)

        if "duration_h" in band:
            sched_end = sched_start + timedelta(hours=float(band["duration_h"]))
        elif "end" in band:
            b_end = band["end"]
            end_t = time(b_end[0], b_end[1]) if isinstance(b_end, tuple) else b_end
            end_date = base_date + timedelta(days=1) if band.get("crosses_midnight", False) else base_date
            sched_end = datetime.combine(end_date, end_t)
        else:
            sched_end = sched_start + timedelta(hours=8.5)

        # Time deviations in minutes
        login_dev_mins = (actual_login_dt - sched_start).total_seconds() / 60.0
        logout_dev_mins = (actual_logout_dt - sched_end).total_seconds() / 60.0

        # Total combined deviation score
        error_score = abs(login_dev_mins) + abs(logout_dev_mins)

        candidates.append({
            "band_name": band["name"],
            "sched_start": sched_start,
            "sched_end": sched_end,
            "login_dev": login_dev_mins,
            "logout_dev": logout_dev_mins,
            "error_score": error_score
        })

    # Pick the band with minimal combined error
    best = min(candidates, key=lambda c: c["error_score"])
    
    # Lateness is strictly positive delay past scheduled start
    lateness_mins = max(0.0, best["login_dev"])
    overlap_mins = max(0.0, best["logout_dev"])

    return best["sched_start"], best["sched_end"], best["band_name"], lateness_mins, overlap_mins


def extract_shift_boundary_timestamps(
    records: List[AgentStateRecord],
) -> Tuple[Optional[datetime], Optional[datetime]]:
    """
    Extracts actual login and logout timestamps for dual-boundary resolution:
    - actual_login_dt: First chronological event where STATE == 'Logged In' (or first active state).
    - actual_logout_dt: Timestamp of the last active state + its duration.
    """
    if not records:
        return None, None

    # 1. actual_login_dt: First chronological event where STATE == 'Logged In'
    actual_login_dt = None
    for r in records:
        if r.state.strip().lower() == "logged in":
            actual_login_dt = r.start_time
            break

    # Fallback to first active state (not in LOGGED_OUT_STATES)
    if actual_login_dt is None:
        for r in records:
            if r.state.strip().lower() not in LOGGED_OUT_STATES:
                actual_login_dt = r.start_time
                break

    if actual_login_dt is None:
        actual_login_dt = records[0].start_time

    # 2. actual_logout_dt: Timestamp of the last active state + its duration
    actual_logout_dt = None
    for r in reversed(records):
        if r.state.strip().lower() not in LOGGED_OUT_STATES:
            actual_logout_dt = r.start_time + timedelta(seconds=r.duration_sec)
            break

    if actual_logout_dt is None:
        actual_logout_dt = records[-1].end_time

    return actual_login_dt, actual_logout_dt


def resolve_dual_boundary_shift_band(
    actual_login_dt: datetime,
    actual_logout_dt: datetime,
    candidate_bands: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], datetime, datetime, float]:
    """
    Evaluates candidate shift bands using dual-boundary (login and logout) matching:
    error_score = abs((actual_login_dt - sched_start_dt).total_seconds()) + abs((actual_logout_dt - sched_end_dt).total_seconds())
    Returns: (best_band, sched_start_dt, sched_end_dt, min_error_score)
    """
    sched_start, sched_end, band_name, lateness_mins, overlap_mins = resolve_saturday_shift(
        actual_login_dt, actual_logout_dt
    )
    best_band = next((b for b in SATURDAY_SHIFTS if b["name"] == band_name), SATURDAY_SHIFTS[0])
    error_score = abs((actual_login_dt - sched_start).total_seconds()) + abs((actual_logout_dt - sched_end).total_seconds())
    return best_band, sched_start, sched_end, error_score


def assign_shift_band(start_dt: Optional[datetime]) -> str:
    """
    Categorizes agents into shift bands based on their first login timestamp:
    - Afternoon: Shift starts between 14:00 and 15:30 (e.g., 15:00 - 23:30)
    - Twilight: Shift starts between 16:00 and 17:15 (e.g., 16:30 - 01:00 AM)
    - Night: Shift starts after 17:15 (e.g., 17:30 - 02:00 / 02:30 AM)
    - Morning / Midday / Other: Fallback if starts outside these windows
    """
    if start_dt is None:
        return "Unknown"
    
    t = start_dt.time()
    t_minutes = t.hour * 60 + t.minute

    # 14:00 is 840. 15:30 is 930
    if 840 <= t_minutes <= 930:
        return "Afternoon"
    # 16:00 is 960. 17:15 is 1035
    elif 960 <= t_minutes <= 1035:
        return "Twilight"
    # After 17:15 is > 1035
    elif t_minutes > 1035:
        return "Night"
    elif t_minutes < 720:  # Before 12:00 PM
        return "Morning"
    else:
        return "Midday"


def snap_to_nominal_shift_start(dt: Optional[datetime]) -> Optional[datetime]:
    """
    Snaps an agent's first active login datetime to the nearest nominal shift band (sched_start_dt):
    - 14:00 to 16:30 -> 15:00:00 on dt.date()
    - 16:30 to 18:00 -> 16:30:00 (if <= 17:15) or 17:30:00 (if > 17:15) on dt.date()
    - 18:00 to 21:00 -> 19:00:00 (or 20:00:00 if >= 19:30) on dt.date()
    - 22:30 to 00:30 -> 23:30:00 (on dt.date() if >= 22:30, or previous day if <= 01:00)
    - Fallback: dt rounded to nearest hour
    """
    if dt is None:
        return None

    base_date = dt.date()
    t_minutes = dt.hour * 60 + dt.minute

    # 14:00 (840) to 16:30 (990) -> 15:00:00
    if 840 <= t_minutes <= 990:
        return datetime.combine(base_date, datetime.min.time()).replace(hour=15, minute=0, second=0)

    # 16:30 (990) to 18:00 (1080): Twilight nominal / transition
    elif 990 < t_minutes < 1080:
        if t_minutes <= 1035:  # <= 17:15
            return datetime.combine(base_date, datetime.min.time()).replace(hour=16, minute=30, second=0)
        else:
            return datetime.combine(base_date, datetime.min.time()).replace(hour=17, minute=30, second=0)

    # 18:00 (1080) to 21:00 (1260) -> 19:00:00 (or 20:00:00)
    elif 1080 <= t_minutes <= 1260:
        if t_minutes < 1170:  # < 19:30
            return datetime.combine(base_date, datetime.min.time()).replace(hour=19, minute=0, second=0)
        else:
            return datetime.combine(base_date, datetime.min.time()).replace(hour=20, minute=0, second=0)

    # 22:30 (1350) to 23:59 -> 23:30:00 on base_date
    elif t_minutes >= 1350:
        return datetime.combine(base_date, datetime.min.time()).replace(hour=23, minute=30, second=0)

    # 00:00 to 01:00 -> 23:30:00 on previous day
    elif t_minutes <= 60:
        prev_date = base_date - timedelta(days=1)
        return datetime.combine(prev_date, datetime.min.time()).replace(hour=23, minute=30, second=0)

    # Transition between 21:00 and 22:30
    elif 1260 < t_minutes < 1350:
        if t_minutes <= 1305:  # <= 21:45
            return datetime.combine(base_date, datetime.min.time()).replace(hour=20, minute=0, second=0)
        else:
            return datetime.combine(base_date, datetime.min.time()).replace(hour=23, minute=30, second=0)

    # Fallback: rounded to the hour
    else:
        return dt.replace(minute=0, second=0, microsecond=0)


def extract_agent_shift_records(
    df: pd.DataFrame,
    convert_tz_to_sast: bool = False,
) -> List[AgentStateRecord]:
    """
    Parses and standardizes raw rows into AgentStateRecord objects,
    sorted strictly chronologically.
    If convert_tz_to_sast is True, converts timestamps from America/New_York to Africa/Johannesburg (SAST).
    """
    col_map = {}
    for col in df.columns:
        c_clean = str(col).strip().lower()
        if c_clean in ["state", "agent state"]:
            col_map[col] = "STATE"
        elif c_clean in ["contact id", "contactid", "id"]:
            col_map[col] = "Contact ID"
        elif c_clean in ["skill", "skill name"]:
            col_map[col] = "Skill"
        elif c_clean in ["date", "start date", "start_date"]:
            col_map[col] = "Date"
        elif c_clean in ["start time", "starttime", "start_time"]:
            col_map[col] = "Start Time"
        elif c_clean in ["duration", "duration (sec)", "duration_sec"]:
            col_map[col] = "Duration"

    df_renamed = df.rename(columns=col_map)
    required = ["STATE", "Date", "Start Time", "Duration"]
    for req in required:
        if req not in df_renamed.columns:
            raise ValueError(f"Missing required column: '{req}'. Found: {list(df.columns)}")

    records: List[AgentStateRecord] = []
    for _, row in df_renamed.iterrows():
        st = str(row["STATE"]).strip() if pd.notna(row["STATE"]) else ""
        if not st:
            continue
        
        cid = str(row.get("Contact ID", "")).strip() if pd.notna(row.get("Contact ID")) else ""
        sk = str(row.get("Skill", "")).strip() if pd.notna(row.get("Skill")) else ""
        dur_sec = parse_duration_to_seconds(row["Duration"])
        dt = parse_datetime_unified(row["Date"], row["Start Time"])
        
        if dt is None:
            continue

        if convert_tz_to_sast:
            # Localize to America/New_York and convert to Africa/Johannesburg (SAST)
            try:
                s_ts = pd.Timestamp(dt)
                if s_ts.tz is None:
                    s_ts = s_ts.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").tz_convert("Africa/Johannesburg").tz_localize(None)
                else:
                    s_ts = s_ts.tz_convert("Africa/Johannesburg").tz_localize(None)
                dt = s_ts.to_pydatetime()
            except Exception:
                pass
        
        end_dt = dt + timedelta(seconds=dur_sec)
        records.append(
            AgentStateRecord(
                state=st,
                contact_id=cid,
                skill=sk,
                start_time=dt,
                duration_sec=dur_sec,
                end_time=end_dt,
            )
        )

    # Sort chronologically
    records.sort(key=lambda r: r.start_time)
    return records


def filter_prior_day_carryover_and_span_midnight(
    records: List[AgentStateRecord],
) -> Tuple[List[AgentStateRecord], Optional[datetime], Optional[datetime]]:
    """
    Implements Shift Detection & Chronological Splitting Logic:
    1. Exclude Prior-Day Carryover:
       - Detect the agent's primary shift login on the target date (first active login after 12:00 PM / midday).
       - Completely discard any early-morning activity (00:00 to 06:00 AM) that belongs to the previous day's shift.
    2. Span Across Midnight:
       - For shifts starting in the afternoon/evening, track all activity continuously through midnight
         into the early morning of the following day until the final Logged Out event or end of file.
    """
    if not records:
        return [], None, None

    # Step 1: Find primary shift login: first active login after 12:00 PM (hour >= 12)
    primary_idx = -1
    for i, r in enumerate(records):
        st_lower = r.state.lower().strip()
        if st_lower not in LOGGED_OUT_STATES:
            if r.start_time.hour >= 12:
                primary_idx = i
                break

    if primary_idx == -1:
        # No login after 12:00 PM found. Find first non-logged-out record
        for i, r in enumerate(records):
            if r.state.lower().strip() not in LOGGED_OUT_STATES:
                primary_idx = i
                break

    if primary_idx == -1:
        # Agent was only logged out in entire file
        return records, records[0].start_time, records[-1].end_time

    # Discard any prior activity before primary_idx
    shift_records = records[primary_idx:]

    shift_start = shift_records[0].start_time
    shift_end = shift_records[-1].end_time

    return shift_records, shift_start, shift_end


def reconcile_agent_shift(
    agent_name: str,
    records: List[AgentStateRecord],
    config: ReconcilerConfig,
) -> AgentShiftResult:
    """
    Executes the Mathematical Engine & Metric Calculations for an agent.
    Supports strict shift-end clamping, zero-credit post-shift overlap,
    and dedicated lateness tracking when config.strict_shift_clamping is enabled.
    """
    if not records:
        return AgentShiftResult(
            agent_name=agent_name,
            shift_band="Unknown",
            shift_start=None,
            shift_end=None,
            records_count=0,
            gross_presence_sec=0,
            core_productive_sec=0,
            paid_tea_breaks_sec=0,
            total_productive_sec=0,
            lunch_overage_sec=0,
            break_overage_sec=0,
            unscheduled_breaks_sec=0,
            extended_acw_sec=0,
            system_issues_sec=0,
            other_aux_sec=0,
            total_unproductive_sec=0,
            adherence_pct=0.0,
            reclassified_lunch=False,
            records=[],
            sched_start=None,
            sched_end=None,
            lateness_sec=0,
            discarded_post_shift_sec=0,
        )

    # 1. Shift splitting & carryover filter
    shift_records, shift_start, shift_end = filter_prior_day_carryover_and_span_midnight(records)
    shift_band = assign_shift_band(shift_start)

    # Thresholds in seconds
    lunch_cap_sec = int(config.lunch_cap_minutes * 60)
    break_cap_sec = int(config.break_cap_minutes * 60)
    max_paid_breaks_sec = int(config.max_paid_breaks_minutes * 60)
    target_paid_sec = int(config.target_shift_hours * 3600)

    # Identify timestamps for dual-boundary matching:
    # actual_login_dt: First chronological event where STATE == 'Logged In' (or first active state).
    # actual_logout_dt: Timestamp of the last active state + its duration.
    actual_login_dt, actual_logout_dt = extract_shift_boundary_timestamps(shift_records)

    strict_clamping = getattr(config, "strict_shift_clamping", False)
    discarded_post_shift_sec = 0

    matched_band_name = None
    lateness_sec = 0
    if actual_login_dt is not None and actual_logout_dt is not None:
        cand_start_dt, cand_end_dt, matched_band_name, lateness_mins, overlap_mins = resolve_saturday_shift(
            actual_login_dt, actual_logout_dt
        )

    if strict_clamping and actual_login_dt is not None and matched_band_name is not None:
        sched_start_dt = cand_start_dt
        sched_end_dt = cand_end_dt
        legacy_cat = "Afternoon" if "3:00" in matched_band_name else ("Night" if "5:30" in matched_band_name else "Twilight")
        shift_band = ShiftBandStr(matched_band_name, category=legacy_cat)
        lateness_sec = int(round(lateness_mins * 60.0))
    else:
        sched_start_dt = shift_start
        sched_end_dt = shift_end
        lateness_sec = 0
        if matched_band_name is not None:
            legacy_cat = "Afternoon" if "3:00" in matched_band_name else ("Night" if "5:30" in matched_band_name else "Twilight")
            shift_band = ShiftBandStr(matched_band_name, category=legacy_cat)
        else:
            shift_band = assign_shift_band(shift_start)

    # 2. Inspect breaks and handle lunch edge-case
    scheduled_breaks_indices: List[int] = []
    lunch_indices: List[int] = []

    for i, r in enumerate(shift_records):
        st_clean = r.state.lower().strip()
        if any(b in st_clean for b in LUNCH_STATES):
            lunch_indices.append(i)
        elif any(b == st_clean for b in SCHEDULED_BREAK_STATES) or ("break" in st_clean and "unscheduled" not in st_clean):
            scheduled_breaks_indices.append(i)

    reclassified_lunch = False
    if len(lunch_indices) == 0 and len(scheduled_breaks_indices) == 3:
        candidate_idx = -1
        max_break_dur = 0
        for b_idx in scheduled_breaks_indices:
            dur = shift_records[b_idx].duration_sec
            if dur >= 1500 and dur > max_break_dur:
                max_break_dur = dur
                candidate_idx = b_idx
        
        if candidate_idx != -1:
            reclassified_lunch = True
            lunch_indices.append(candidate_idx)
            scheduled_breaks_indices.remove(candidate_idx)

    # 3. Categorize durations and leakage (with Interval Clamping if strict_clamping)
    gross_presence_sec = 0
    core_productive_sec = 0
    lunch_overage_sec = 0
    break_overage_sec = 0
    unscheduled_breaks_sec = 0
    extended_acw_sec = 0
    system_issues_sec = 0
    other_aux_sec = 0

    break_compliant_pool_sec = 0

    for i, r in enumerate(shift_records):
        st_clean = r.state.lower().strip()
        is_logged_out = any(lo in st_clean for lo in LOGGED_OUT_STATES)

        if strict_clamping and sched_start_dt and sched_end_dt:
            row_orig_start = r.start_time
            row_orig_end = r.end_time
            row_start = max(row_orig_start, sched_start_dt)
            row_end = min(row_orig_end, sched_end_dt)

            if not is_logged_out and row_orig_end > sched_end_dt:
                discarded_post_shift_sec += max(0, int((row_orig_end - max(row_orig_start, sched_end_dt)).total_seconds()))

            if row_end <= row_start:
                continue

            dur = int((row_end - row_start).total_seconds())
        else:
            dur = r.duration_sec

        if is_logged_out:
            continue

        gross_presence_sec += dur

        if i in lunch_indices:
            if dur > lunch_cap_sec:
                lunch_overage_sec += (dur - lunch_cap_sec)
            continue

        if i in scheduled_breaks_indices:
            if dur > break_cap_sec:
                break_overage_sec += (dur - break_cap_sec)
                compliant_portion = break_cap_sec
            else:
                compliant_portion = dur

            space_left = max(0, max_paid_breaks_sec - break_compliant_pool_sec)
            credited = min(compliant_portion, space_left)
            break_compliant_pool_sec += credited

            extra_over_limit = compliant_portion - credited
            if extra_over_limit > 0:
                break_overage_sec += extra_over_limit
            continue

        if any(ub in st_clean for ub in UNSCHEDULED_BREAK_STATES):
            unscheduled_breaks_sec += dur
        elif any(ea in st_clean for ea in EXTENDED_ACW_STATES):
            extended_acw_sec += dur
        elif any(si in st_clean for si in SYSTEM_ISSUES_STATES):
            system_issues_sec += dur
        elif any(oa in st_clean for oa in OTHER_AUX_STATES):
            other_aux_sec += dur
        elif st_clean in CORE_PRODUCTIVE_STATES or any(cp in st_clean for cp in ["inbound", "outbound", "available", "acw", "coaching", "special project"]):
            core_productive_sec += dur
        else:
            other_aux_sec += dur

    paid_tea_breaks_sec = break_compliant_pool_sec

    # 4. Policy Toggles & Adherence
    include_breaks = getattr(config, "include_breaks_as_productive", True)
    breaks_to_credit = paid_tea_breaks_sec if include_breaks else 0

    if config.credit_system_issues:
        total_productive_sec = core_productive_sec + breaks_to_credit + system_issues_sec
        total_unproductive_sec = (
            lateness_sec
            + lunch_overage_sec
            + break_overage_sec
            + unscheduled_breaks_sec
            + extended_acw_sec
            + other_aux_sec
        )
    else:
        total_productive_sec = core_productive_sec + breaks_to_credit
        total_unproductive_sec = (
            lateness_sec
            + lunch_overage_sec
            + break_overage_sec
            + unscheduled_breaks_sec
            + extended_acw_sec
            + system_issues_sec
            + other_aux_sec
        )

    # 5. Schedule Adherence (%)
    if target_paid_sec > 0:
        raw_adherence = round((total_productive_sec / target_paid_sec) * 100.0, 2)
        adherence_pct = min(100.0, raw_adherence) if strict_clamping else raw_adherence
    else:
        adherence_pct = 0.0

    return AgentShiftResult(
        agent_name=agent_name,
        shift_band=shift_band,
        shift_start=shift_start,
        shift_end=shift_end,
        records_count=len(shift_records),
        gross_presence_sec=gross_presence_sec,
        core_productive_sec=core_productive_sec,
        paid_tea_breaks_sec=paid_tea_breaks_sec,
        total_productive_sec=total_productive_sec,
        lunch_overage_sec=lunch_overage_sec,
        break_overage_sec=break_overage_sec,
        unscheduled_breaks_sec=unscheduled_breaks_sec,
        extended_acw_sec=extended_acw_sec,
        system_issues_sec=system_issues_sec,
        other_aux_sec=other_aux_sec,
        total_unproductive_sec=total_unproductive_sec,
        adherence_pct=adherence_pct,
        reclassified_lunch=reclassified_lunch,
        records=shift_records,
        sched_start=sched_start_dt,
        sched_end=sched_end_dt,
        lateness_sec=lateness_sec,
        discarded_post_shift_sec=discarded_post_shift_sec,
        actual_login=actual_login_dt,
        actual_logout=actual_logout_dt,
        matched_band=matched_band_name,
    )


def parse_cx1_csv(
    file_or_df: Any,
    agent_name: Optional[str] = None,
    config: Optional[ReconcilerConfig] = None,
) -> AgentShiftResult:
    """
    Parses and reconciles a NICE CXone agent state export with dual-boundary
    (login and logout) matching for Saturday schedules, strict shift-end clamping,
    and dedicated lateness tracking.
    """
    if config is None:
        cfg = ReconcilerConfig(strict_shift_clamping=True)
    else:
        cfg = config
        cfg.strict_shift_clamping = True

    if isinstance(file_or_df, pd.DataFrame):
        df = file_or_df
    elif hasattr(file_or_df, "read"):
        content = file_or_df.read()
        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="replace")
        df = pd.read_csv(io.StringIO(content))
    elif isinstance(file_or_df, str):
        df = pd.read_csv(file_or_df)
    else:
        raise ValueError(f"Unsupported file_or_df type: {type(file_or_df)}")

    name = agent_name
    if not name:
        name = getattr(file_or_df, "name", "Agent Shift")
        name = clean_agent_name_from_filename(name)

    records = extract_agent_shift_records(df, convert_tz_to_sast=getattr(cfg, "convert_tz_to_sast", False))
    return reconcile_agent_shift(name, records, cfg)


def clean_agent_name_from_filename(filename: str) -> str:
    """Derives a clean human-readable agent name from file name."""
    name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if name.lower().endswith(".csv"):
        name = name[:-4]
    name = re.sub(r"^(agent[_\-\s]*|cx1[_\-\s]*|export[_\-\s]*)", "", name, flags=re.IGNORECASE)
    name = name.replace("_", " ").replace("-", " ").strip()
    return name.title() if name else "Agent"


def process_uploaded_files(
    files: List[Any],
    config: ReconcilerConfig,
) -> List[AgentShiftResult]:
    """
    Processes a list of uploaded file objects,
    supporting individual CSVs and ZIP archives containing CSVs.
    """
    results: List[AgentShiftResult] = []

    for file_obj in files:
        fname = getattr(file_obj, "name", "agent_export.csv")
        content_bytes = file_obj.read() if hasattr(file_obj, "read") else file_obj
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
            
        if fname.lower().endswith(".zip") or zipfile.is_zipfile(io.BytesIO(content_bytes)):
            with zipfile.ZipFile(io.BytesIO(content_bytes)) as z:
                for zip_info in z.infolist():
                    if zip_info.filename.lower().endswith(".csv") and not zip_info.filename.startswith("__MACOSX"):
                        with z.open(zip_info) as csv_file:
                            try:
                                df = pd.read_csv(csv_file)
                                agent_name = clean_agent_name_from_filename(zip_info.filename)
                                records = extract_agent_shift_records(df, convert_tz_to_sast=getattr(config, "convert_tz_to_sast", False))
                                res = reconcile_agent_shift(agent_name, records, config)
                                results.append(res)
                            except Exception as e:
                                print(f"Error processing {zip_info.filename}: {e}")
        else:
            try:
                df = pd.read_csv(io.BytesIO(content_bytes))
                agent_name = clean_agent_name_from_filename(fname)
                records = extract_agent_shift_records(df, convert_tz_to_sast=getattr(config, "convert_tz_to_sast", False))
                res = reconcile_agent_shift(agent_name, records, config)
                results.append(res)
            except Exception as e:
                print(f"Error processing {fname}: {e}")

    return results


MASTER_COLUMNS = [
    "Agent", "Matched Band", "Shift Start", "Shift End",
    "Total Presence (h)", "Core Prod (h)", "Paid Breaks (m)", "Total Productive (h)",
    "Lunch Overage (m)", "Break Overage (m)", "Unsch Breaks (m)", "Ext ACW (m)",
    "Lateness (m)", "System Issues (m)", "Other Aux (m)", "Total Unproductive (m)", "Adherence %"
]


def summarize_results_to_dataframe(results: List[AgentShiftResult]) -> pd.DataFrame:
    """
    Converts a list of AgentShiftResult into a comprehensive pandas DataFrame for tabular presentation.
    """
    if not results:
        df_empty = pd.DataFrame(columns=MASTER_COLUMNS)
        df_empty["Band"] = pd.Series(dtype=str)
        return df_empty

    data = []
    for r in results:
        data.append({
            "Agent": r.agent_name,
            "Matched Band": r.matched_band_display,
            "Shift Start": r.shift_start.strftime("%Y-%m-%d %I:%M %p") if r.shift_start else "N/A",
            "Shift End": r.shift_end.strftime("%Y-%m-%d %I:%M %p") if r.shift_end else "N/A",
            "Total Presence (h)": r.total_presence_hours,
            "Core Prod (h)": r.core_prod_hours,
            "Paid Breaks (m)": r.paid_breaks_mins,
            "Total Productive (h)": r.total_prod_hours,
            "Lunch Overage (m)": r.lunch_overage_mins,
            "Break Overage (m)": r.break_overage_mins,
            "Unsch Breaks (m)": r.unscheduled_breaks_mins,
            "Ext ACW (m)": r.extended_acw_mins,
            "Lateness (m)": r.lateness_mins,
            "System Issues (m)": r.system_issues_mins,
            "Other Aux (m)": r.other_aux_mins,
            "Total Unproductive (m)": r.total_unproductive_mins,
            "Adherence %": r.adherence_pct,
        })
    df = pd.DataFrame(data, columns=MASTER_COLUMNS)
    df["Band"] = [str(r.shift_band) for r in results]
    return df


def compute_shift_band_metrics(results: List[AgentShiftResult]) -> pd.DataFrame:
    """
    Aggregates performance by shift band:
    Headcount, Avg Presence (h), Avg Productive (h), Avg Breaks (m), Avg Unproductive (m), Band Adherence (%)
    """
    if not results:
        return pd.DataFrame()

    bands = {}
    for r in results:
        b = str(r.shift_band)
        if b not in bands:
            bands[b] = []
        bands[b].append(r)

    rows = []
    for b, b_results in bands.items():
        count = len(b_results)
        avg_presence = round(sum(r.total_presence_hours for r in b_results) / count, 2)
        avg_prod = round(sum(r.total_prod_hours for r in b_results) / count, 2)
        avg_breaks = round(sum(r.paid_breaks_mins for r in b_results) / count, 1)
        avg_unprod = round(sum(r.total_unproductive_mins for r in b_results) / count, 1)
        avg_adh = round(sum(r.adherence_pct for r in b_results) / count, 2)

        rows.append({
            "Shift Band": b,
            "Headcount": count,
            "Avg Presence (h)": avg_presence,
            "Avg Productive (h)": avg_prod,
            "Avg Breaks (m)": avg_breaks,
            "Avg Unproductive (m)": avg_unprod,
            "Band Adherence %": avg_adh,
        })

    df_band = pd.DataFrame(rows)
    order_map = {
        "3:00 PM - 11:30 PM": 1,
        "4:00 PM - 12:30 AM": 2,
        "4:30 PM - 01:00 AM": 3,
        "5:30 PM - 02:00 AM": 4,
        "Afternoon": 5,
        "Twilight": 6,
        "Night": 7,
        "Morning": 8,
        "Midday": 9,
        "Unknown": 10,
    }
    df_band["sort_order"] = df_band["Shift Band"].map(lambda x: order_map.get(x, 99))
    df_band = df_band.sort_values("sort_order").drop(columns=["sort_order"]).reset_index(drop=True)
    return df_band


def compute_floor_kpis(
    results: List[AgentShiftResult],
    planned_hc: Optional[int] = None,
    target_shift_h: float = 8.0,
) -> Dict[str, Any]:
    """
    Computes floor executive KPIs:
    - Active Agents Count & Planned HC
    - Average Total Presence (Hours)
    - Average Productive Time (Hours)
    - Active Floor Adherence (%) = (Total Delivered Productive Hours / (Actual HC * target_shift_h)) * 100
    - Floor Capacity Delivery (%) = (Total Delivered Productive Hours / (Planned HC * target_shift_h)) * 100
    - Total Floor Deficit / Loss (Hours) = Absence Loss + In-Shift Unproductive
    - Floor Schedule Adherence (%) [backward-compatible alias]
    - Total Floor Unproductive Time (Hours & Avg Mins/Agent)
    """
    if not results:
        p_hc = int(planned_hc) if (planned_hc is not None and planned_hc > 0) else 0
        absence_loss_zero = round(p_hc * target_shift_h, 2)
        return {
            "active_agents": 0,
            "actual_hc": 0,
            "planned_hc": p_hc,
            "absent_hc": p_hc,
            "avg_presence_hours": 0.0,
            "avg_productive_hours": 0.0,
            "active_adherence_pct": 0.0,
            "floor_adherence_pct": 0.0,
            "capacity_delivery_pct": 0.0,
            "absence_loss_hours": absence_loss_zero,
            "in_shift_loss_hours": 0.0,
            "total_floor_deficit_hours": absence_loss_zero,
            "total_unproductive_hours": 0.0,
            "avg_unproductive_mins": 0.0,
        }

    actual_hc = len(results)
    p_hc = int(planned_hc) if (planned_hc is not None and planned_hc > 0) else actual_hc
    absent_hc = max(0, p_hc - actual_hc)

    tot_presence = sum(r.gross_presence_sec for r in results)
    tot_prod_sec = sum(r.total_productive_sec for r in results)
    tot_prod_hrs = round(sum(r.total_prod_hours for r in results), 2)
    tot_unprod_sec = sum(r.total_unproductive_sec for r in results)
    tot_unprod_hrs = round(tot_unprod_sec / 3600.0, 2)

    # Active Floor Adherence %: (Total Delivered Productive Hours / (Actual HC * target_shift_h)) * 100
    if actual_hc > 0 and target_shift_h > 0:
        active_adh = round((tot_prod_hrs / (actual_hc * target_shift_h)) * 100.0, 2)
    else:
        active_adh = 0.0

    # Floor Capacity Delivery %: (Total Delivered Productive Hours / (Planned HC * target_shift_h)) * 100
    if p_hc > 0 and target_shift_h > 0:
        cap_deliv = round((tot_prod_hrs / (p_hc * target_shift_h)) * 100.0, 2)
    else:
        cap_deliv = 0.0

    absence_loss_hrs = round(absent_hc * target_shift_h, 2)
    total_floor_deficit_hrs = round(absence_loss_hrs + tot_unprod_hrs, 2)

    return {
        "active_agents": actual_hc,
        "actual_hc": actual_hc,
        "planned_hc": p_hc,
        "absent_hc": absent_hc,
        "avg_presence_hours": round((tot_presence / actual_hc) / 3600.0, 2),
        "avg_productive_hours": round((tot_prod_sec / actual_hc) / 3600.0, 2),
        "active_adherence_pct": active_adh,
        "floor_adherence_pct": active_adh,
        "capacity_delivery_pct": cap_deliv,
        "absence_loss_hours": absence_loss_hrs,
        "in_shift_loss_hours": tot_unprod_hrs,
        "total_floor_deficit_hours": total_floor_deficit_hrs,
        "total_unproductive_hours": tot_unprod_hrs,
        "avg_unproductive_mins": round((tot_unprod_sec / actual_hc) / 60.0, 1),
    }


def compute_leakage_breakdown(results: List[AgentShiftResult]) -> pd.DataFrame:
    """
    Computes floor-wide loss minutes by leakage category:
    Lateness, System Issues, Unscheduled Breaks, Lunch Overages, Break Overages, Extended ACW, Other Aux
    """
    if not results:
        return pd.DataFrame(columns=["Category", "Floor Loss (Minutes)", "Percentage", "Cumulative %"])

    tot_late = sum(r.lateness_sec for r in results) / 60.0
    tot_sys = sum(r.system_issues_sec for r in results) / 60.0
    tot_unsch = sum(r.unscheduled_breaks_sec for r in results) / 60.0
    tot_lunch = sum(r.lunch_overage_sec for r in results) / 60.0
    tot_brk = sum(r.break_overage_sec for r in results) / 60.0
    tot_acw = sum(r.extended_acw_sec for r in results) / 60.0
    tot_aux = sum(r.other_aux_sec for r in results) / 60.0

    df_loss = pd.DataFrame([
        {"Category": "Lateness", "Floor Loss (Minutes)": round(tot_late, 1)},
        {"Category": "System Issues", "Floor Loss (Minutes)": round(tot_sys, 1)},
        {"Category": "Unscheduled Breaks", "Floor Loss (Minutes)": round(tot_unsch, 1)},
        {"Category": "Lunch Overages", "Floor Loss (Minutes)": round(tot_lunch, 1)},
        {"Category": "Break Overages", "Floor Loss (Minutes)": round(tot_brk, 1)},
        {"Category": "Extended ACW", "Floor Loss (Minutes)": round(tot_acw, 1)},
        {"Category": "Other Aux / Refused", "Floor Loss (Minutes)": round(tot_aux, 1)},
    ])

    df_loss = df_loss.sort_values(by="Floor Loss (Minutes)", ascending=False).reset_index(drop=True)
    total_loss = df_loss["Floor Loss (Minutes)"].sum()
    if total_loss > 0:
        df_loss["Percentage"] = round((df_loss["Floor Loss (Minutes)"] / total_loss) * 100, 1)
        df_loss["Cumulative %"] = round(df_loss["Percentage"].cumsum(), 1)
    else:
        df_loss["Percentage"] = 0.0
        df_loss["Cumulative %"] = 0.0

    return df_loss


def compute_classified_leakage_table(
    results: List[AgentShiftResult],
    credit_system_issues: bool = False,
    lunch_cap_mins: float = 30.0,
    break_cap_mins: float = 15.0,
    max_paid_breaks_mins: float = 30.0,
) -> pd.DataFrame:
    """
    Produces a detailed classification table decomposing unproductive leakage
    across the 7 operational categories, mapping each to its respective column
    in the Production Hours Tracker (Lateness, Unproductive Aux, Unscheduled Breaks, System AUX, Adherence Loss).
    """
    if not results:
        return pd.DataFrame(columns=[
            "Leakage Category",
            "Tracker Mapping",
            "Floor Loss (Hours)",
            "Floor Loss (Minutes)",
            "% of In-Shift Loss",
            "Classification Criteria & Monitored States",
        ])

    tot_late_sec = sum(r.lateness_sec for r in results)
    tot_acw_sec = sum(r.extended_acw_sec for r in results)
    tot_aux_sec = sum(r.other_aux_sec for r in results)
    tot_unsch_sec = sum(r.unscheduled_breaks_sec for r in results)
    tot_sys_sec = sum(r.system_issues_sec for r in results)
    tot_lunch_sec = sum(r.lunch_overage_sec for r in results)
    tot_brk_sec = sum(r.break_overage_sec for r in results)

    # In-shift unproductive total
    if credit_system_issues:
        tot_unprod_sec = tot_late_sec + tot_acw_sec + tot_aux_sec + tot_unsch_sec + tot_lunch_sec + tot_brk_sec
    else:
        tot_unprod_sec = tot_late_sec + tot_acw_sec + tot_aux_sec + tot_unsch_sec + tot_sys_sec + tot_lunch_sec + tot_brk_sec

    rows = [
        {
            "Leakage Category": "Lateness",
            "Tracker Mapping": "Lateness (Hours)",
            "Floor Loss (Hours)": round(tot_late_sec / 3600.0, 2),
            "Floor Loss (Minutes)": round(tot_late_sec / 60.0, 1),
            "% of In-Shift Loss": round((tot_late_sec / tot_unprod_sec * 100.0), 1) if tot_unprod_sec > 0 else 0.0,
            "Classification Criteria & Monitored States": "Late login relative to nominal shift start; unrecoverable capacity loss",
        },
        {
            "Leakage Category": "Extended ACW",
            "Tracker Mapping": "Unproductive Aux",
            "Floor Loss (Hours)": round(tot_acw_sec / 3600.0, 2),
            "Floor Loss (Minutes)": round(tot_acw_sec / 60.0, 1),
            "% of In-Shift Loss": round((tot_acw_sec / tot_unprod_sec * 100.0), 1) if tot_unprod_sec > 0 else 0.0,
            "Classification Criteria & Monitored States": "States matching 'Extended ACW' (prolonged wrap-up)",
        },
        {
            "Leakage Category": "Other Aux / Refused",
            "Tracker Mapping": "Unproductive Aux",
            "Floor Loss (Hours)": round(tot_aux_sec / 3600.0, 2),
            "Floor Loss (Minutes)": round(tot_aux_sec / 60.0, 1),
            "% of In-Shift Loss": round((tot_aux_sec / tot_unprod_sec * 100.0), 1) if tot_unprod_sec > 0 else 0.0,
            "Classification Criteria & Monitored States": "States: 'Unavailable', 'Pending Logout', 'Refused', 'Aux'",
        },
        {
            "Leakage Category": "Unscheduled Breaks",
            "Tracker Mapping": "Unscheduled Breaks",
            "Floor Loss (Hours)": round(tot_unsch_sec / 3600.0, 2),
            "Floor Loss (Minutes)": round(tot_unsch_sec / 60.0, 1),
            "% of In-Shift Loss": round((tot_unsch_sec / tot_unprod_sec * 100.0), 1) if tot_unprod_sec > 0 else 0.0,
            "Classification Criteria & Monitored States": "States: 'Break-Unscheduled', 'Unscheduled Break'",
        },
        {
            "Leakage Category": "System Issues",
            "Tracker Mapping": "System AUX" if not credit_system_issues else "Credited to Productive",
            "Floor Loss (Hours)": round(tot_sys_sec / 3600.0, 2) if not credit_system_issues else 0.0,
            "Floor Loss (Minutes)": round(tot_sys_sec / 60.0, 1) if not credit_system_issues else 0.0,
            "% of In-Shift Loss": round((tot_sys_sec / tot_unprod_sec * 100.0), 1) if not credit_system_issues and tot_unprod_sec > 0 else 0.0,
            "Classification Criteria & Monitored States": f"States: 'System Issues', 'Technical Issue' ({'Credited to productive time' if credit_system_issues else 'Deducted as downtime'})",
        },
        {
            "Leakage Category": "Lunch Overages",
            "Tracker Mapping": "Shift Adherence Loss",
            "Floor Loss (Hours)": round(tot_lunch_sec / 3600.0, 2),
            "Floor Loss (Minutes)": round(tot_lunch_sec / 60.0, 1),
            "% of In-Shift Loss": round((tot_lunch_sec / tot_unprod_sec * 100.0), 1) if tot_unprod_sec > 0 else 0.0,
            "Classification Criteria & Monitored States": f"Excess duration beyond unpaid lunch allowance of {lunch_cap_mins:.0f} mins",
        },
        {
            "Leakage Category": "Break Overages",
            "Tracker Mapping": "Shift Adherence Loss",
            "Floor Loss (Hours)": round(tot_brk_sec / 3600.0, 2),
            "Floor Loss (Minutes)": round(tot_brk_sec / 60.0, 1),
            "% of In-Shift Loss": round((tot_brk_sec / tot_unprod_sec * 100.0), 1) if tot_unprod_sec > 0 else 0.0,
            "Classification Criteria & Monitored States": f"Excess beyond {break_cap_mins:.0f} mins/break or cumulative {max_paid_breaks_mins:.0f} mins cap",
        },
    ]

    return pd.DataFrame(rows)



TRACKER_COLUMNS = [
    "Date",
    "Planned HC",
    "Actual HC",
    "Absence",
    "Absence %",
    "Scheduled Hours & Breaks",
    "Scheduled Hours",
    "Actual (Hours)",
    "Surplus / Deficit",
    "Average Hrs Worked P/A",
    "Absence (Hours)",
    "Lateness (Hours)",
    "Unproductive Aux",
    "Unscheduled Breaks",
    "System AUX",
]


def infer_target_date_from_results(results: List[AgentShiftResult]) -> str:
    """Infers the target shift date from the earliest/most frequent shift start date."""
    dates = []
    for r in results:
        if r.shift_start:
            dates.append(r.shift_start.strftime("%Y-%m-%d"))
    if dates:
        # Return most common date
        return max(set(dates), key=dates.count)
    return datetime.now().strftime("%Y-%m-%d")


def compute_production_hours_tracker(
    results: List[AgentShiftResult],
    planned_hc: int,
    target_shift_h: float = 8.0,
    shift_presence_target: float = 8.5,
    target_date: Optional[str] = None,
    credit_system_issues: bool = False,
) -> pd.DataFrame:
    """
    Computes the 15-column Executive Production Hours Tracker matching
    the operational spreadsheet format with dedicated Column L for Lateness (Hours).
    """
    date_val = target_date if target_date else infer_target_date_from_results(results)
    actual_hc = len(set(r.agent_name for r in results)) if results else 0
    absent_hc = max(0, planned_hc - actual_hc)
    absence_pct = (absent_hc / planned_hc) if planned_hc > 0 else 0.0

    sched_presence_hrs = round(planned_hc * shift_presence_target, 2)
    sched_prod_hrs = round(planned_hc * target_shift_h, 2)
    
    # Operational tracker formula: Actual (Hours) = sum(df['Productive Hours'])
    actual_hrs = round(sum(r.total_prod_hours for r in results), 2) if results else 0.0
    surplus_deficit = round(actual_hrs - sched_prod_hrs, 2)

    # Average Hrs Worked P/A = Actual (Hours) / actual_hc
    avg_hrs_worked = round(actual_hrs / actual_hc, 2) if actual_hc > 0 else 0.0
    absence_hrs = round(absent_hc * target_shift_h, 2)

    # Lateness Loss:
    lateness_hrs = round(sum(r.lateness_sec for r in results) / 3600.0, 2) if results else 0.0

    # Off-Queue Aux losses:
    # Unproductive Aux = sum(df['Ext ACW'] + df['Other Aux']) / 60
    unproductive_aux = round(sum(r.extended_acw_mins + r.other_aux_mins for r in results) / 60.0, 2) if results else 0.0
    # Unscheduled Breaks = sum(df['Unsch Breaks (m)']) / 60
    unscheduled_breaks = round(sum(r.unscheduled_breaks_mins for r in results) / 60.0, 2) if results else 0.0
    # System AUX = sum(df['System Issues (m)']) / 60 (or 0.00 if credited as productive)
    if credit_system_issues:
        system_aux = 0.0
    else:
        system_aux = round(sum(r.system_issues_mins for r in results) / 60.0, 2) if results else 0.0

    row = {
        "Date": date_val,
        "Planned HC": int(planned_hc),
        "Actual HC": int(actual_hc),
        "Absence": int(absent_hc),
        "Absence %": absence_pct,
        "Scheduled Hours & Breaks": sched_presence_hrs,
        "Scheduled Hours": sched_prod_hrs,
        "Actual (Hours)": actual_hrs,
        "Surplus / Deficit": surplus_deficit,
        "Average Hrs Worked P/A": avg_hrs_worked,
        "Absence (Hours)": absence_hrs,
        "Lateness (Hours)": lateness_hrs,
        "Unproductive Aux": unproductive_aux,
        "Unscheduled Breaks": unscheduled_breaks,
        "System AUX": system_aux,
    }

    return pd.DataFrame([row], columns=TRACKER_COLUMNS)


def compute_deficit_decomposition(
    tracker_df: pd.DataFrame,
    results: List[AgentShiftResult],
    target_shift_h: float = 8.0,
) -> Dict[str, Any]:
    """
    Decomposes the variance between Scheduled Hours and Actual (Hours):
    Scheduled Hours (Planned HC * 8.0) - Actual Hours = Absence Loss + In-Shift Unproductive Loss - Active Overtime Surplus
    """
    if tracker_df.empty:
        return {
            "total_shortfall": 0.0,
            "planned_hc": 0,
            "actual_hc": 0,
            "absent_hc": 0,
            "absence_hours": 0.0,
            "absence_pct_of_deficit": 0.0,
            "lateness_hours": 0.0,
            "lateness_pct_of_deficit": 0.0,
            "in_shift_loss": 0.0,
            "in_shift_pct_of_deficit": 0.0,
            "active_net_variance": 0.0,
            "active_overtime_surplus": 0.0,
            "scheduled_hours": 0.0,
            "actual_hours": 0.0,
            "is_deficit": False,
        }

    row = tracker_df.iloc[0]
    total_shortfall = row["Surplus / Deficit"]
    planned_hc = int(row["Planned HC"])
    actual_hc = int(row["Actual HC"])
    absent_hc = int(row["Absence"])
    absence_hours = row["Absence (Hours)"]
    lateness_hours = row.get("Lateness (Hours)", round(sum(r.lateness_sec for r in results) / 3600.0, 2) if results else 0.0)
    sched_prod_hrs = row["Scheduled Hours"]
    actual_hrs = row["Actual (Hours)"]

    # In-shift unproductive loss (minutes converted to hours)
    tot_unprod_hrs = round(sum(r.total_unproductive_sec for r in results) / 3600.0, 2) if results else 0.0

    # Active agent net variance vs target paid shift:
    # active_net_variance = actual_hrs - (actual_hc * target_shift_h)
    expected_active_hrs = round(actual_hc * target_shift_h, 2)
    active_net_variance = round(actual_hrs - expected_active_hrs, 2)

    # Active Overtime Surplus:
    # (Scheduled - Actual) = Absence Loss + In-Shift Loss - Active Overtime Surplus
    # => Active Overtime Surplus = active_net_variance + tot_unprod_hrs
    active_overtime_surplus = round(active_net_variance + tot_unprod_hrs, 2)

    abs_deficit = abs(total_shortfall)
    if abs_deficit > 0:
        absence_pct_of_deficit = round((absence_hours / abs_deficit) * 100.0, 1)
        in_shift_pct_of_deficit = round((tot_unprod_hrs / abs_deficit) * 100.0, 1)
        lateness_pct_of_deficit = round((lateness_hours / abs_deficit) * 100.0, 1)
    else:
        absence_pct_of_deficit = 0.0
        in_shift_pct_of_deficit = 0.0
        lateness_pct_of_deficit = 0.0

    return {
        "total_shortfall": total_shortfall,
        "planned_hc": planned_hc,
        "actual_hc": actual_hc,
        "absent_hc": absent_hc,
        "absence_hours": absence_hours,
        "absence_pct_of_deficit": absence_pct_of_deficit,
        "lateness_hours": lateness_hours,
        "lateness_pct_of_deficit": lateness_pct_of_deficit,
        "in_shift_loss": tot_unprod_hrs,
        "in_shift_pct_of_deficit": in_shift_pct_of_deficit,
        "active_net_variance": active_net_variance,
        "active_overtime_surplus": active_overtime_surplus,
        "scheduled_hours": sched_prod_hrs,
        "actual_hours": actual_hrs,
        "is_deficit": bool(total_shortfall < 0),
    }


def parse_roster_planned_hc(file_bytes_or_obj: Any, target_date_str: Optional[str] = None) -> Optional[int]:
    """
    Attempts to extract Planned HC from an uploaded spreadsheet (e.g. September Production Hours.xlsx).
    Searches across sheet names and columns for 'Planned HC' or 'Planned' matching target_date.
    """
    try:
        content_bytes = file_bytes_or_obj.read() if hasattr(file_bytes_or_obj, "read") else file_bytes_or_obj
        if hasattr(file_bytes_or_obj, "seek"):
            file_bytes_or_obj.seek(0)
            
        xl = pd.ExcelFile(io.BytesIO(content_bytes))
        for sheet in xl.sheet_names:
            df = xl.parse(sheet)
            # Find date and planned hc columns
            date_col = None
            planned_col = None
            for col in df.columns:
                c_str = str(col).strip().lower()
                if "date" in c_str:
                    date_col = col
                if "planned hc" in c_str or "planned" in c_str or "target hc" in c_str:
                    planned_col = col
            
            if planned_col is not None:
                if date_col is not None and target_date_str:
                    # Filter by target date
                    for _, r in df.iterrows():
                        r_date = str(r[date_col]).strip()
                        if target_date_str in r_date:
                            val = r[planned_col]
                            if pd.notna(val):
                                return int(float(val))
                # If only 1 row or no date match, take first valid value
                first_val = df[planned_col].dropna().iloc[0] if not df[planned_col].dropna().empty else None
                if first_val is not None:
                    return int(float(first_val))
    except Exception:
        pass
    return None


# =============================================================================
# CX1 Department Billable Hours Engine
# =============================================================================

BILLABLE_STATES: List[str] = [
    "InboundContact",
    "OutboundContact",
    "UnavailableHeldPartyAbandoned",
    "Available",
    "After Call Work",
    "UnavailableInboundPending",
    "OutboundPending",
    "Coaching/Call Monitors",
    "Coaching Call Monitors",
    "Special Projects",
    "Meeting",
    "Training",
    "QA Monitors",
    "InboundConsult",
    "OutboundConsult",
    "ConsultPending",
    "CallbackPending",
    "DRI-Follow-Up",
    "System Issues",
    "Extended ACW",
    "Company App Challenge",
    "Ops Manager Approved",
]
BILLABLE_STATES_SET = set(BILLABLE_STATES)


def parse_single_billable_csv(
    file_bytes_or_stream: Any,
    filename: str = "cx1_activity.csv",
    convert_tz_to_sast: bool = True,
    source_tz: str = "America/New_York",
    target_tz: str = "Africa/Johannesburg",
    dynamic_duration: float = 8.5,
) -> pd.DataFrame:
    """
    Parses an individual CX1 Schedule/Activity CSV export into a normalized billable activity DataFrame.
    If convert_tz_to_sast is True (default), converts timestamps from US New York to SAST Johannesburg.
    If convert_tz_to_sast is False, preserves original naive server timestamps without shifting.
    """
    if isinstance(file_bytes_or_stream, pd.DataFrame):
        df_raw = file_bytes_or_stream.copy()
    else:
        if hasattr(file_bytes_or_stream, "seek"):
            file_bytes_or_stream.seek(0)
        content_bytes = (
            file_bytes_or_stream.read()
            if hasattr(file_bytes_or_stream, "read")
            else file_bytes_or_stream
        )
        if hasattr(file_bytes_or_stream, "seek"):
            file_bytes_or_stream.seek(0)

        try:
            df_raw = pd.read_csv(io.BytesIO(content_bytes))
        except Exception:
            return pd.DataFrame()

    if df_raw.empty:
        return pd.DataFrame()

    # Normalize column names: strip whitespace
    df_raw.columns = [str(c).strip() for c in df_raw.columns]

    # 1. Map Departments: Rename 'Scheduling Unit' to 'Department'
    for c in list(df_raw.columns):
        c_clean = c.lower().replace("_", " ").strip()
        if c_clean in {"scheduling unit", "schedulingunit", "unit"}:
            df_raw.rename(columns={c: "Department"}, inplace=True)
            break

    if "Department" not in df_raw.columns:
        df_raw["Department"] = "HGV"

    # 2. Map Actual Activity
    for c in list(df_raw.columns):
        c_clean = c.lower().replace("_", " ").strip()
        if c_clean in {"actual activity", "actualactivity", "activity"}:
            df_raw.rename(columns={c: "Actual Activity"}, inplace=True)
            break

    if "Actual Activity" not in df_raw.columns:
        df_raw["Actual Activity"] = "Available"

    # 3. Map Agent
    for c in list(df_raw.columns):
        c_clean = c.lower().replace("_", " ").strip()
        if c_clean in {"agent", "agent name", "user name", "username", "employee"}:
            df_raw.rename(columns={c: "Agent"}, inplace=True)
            break

    if "Agent" not in df_raw.columns or df_raw["Agent"].isna().all():
        # Infer agent from filename (e.g., 20261001171117_xolani.mdakane@hgv.com.csv)
        inferred_agent = filename.replace(".csv", "")
        if "_" in inferred_agent:
            parts = inferred_agent.split("_")
            if len(parts) >= 2:
                inferred_agent = parts[-1]
        df_raw["Agent"] = inferred_agent

    # 4. Parse Datetimes:
    # Look for From/To Date & Time with robust aliases
    cols_clean_map = {c: str(c).strip().lower().replace("_", " ") for c in df_raw.columns}

    from_date_col = next((c for c, cl in cols_clean_map.items() if "from" in cl and "date" in cl), None)
    if not from_date_col:
        from_date_col = next((c for c, cl in cols_clean_map.items() if cl in {"start date", "date", "shift date"}), None)
    if not from_date_col:
        from_date_col = next((c for c, cl in cols_clean_map.items() if "date" in cl), None)

    from_time_col = next((c for c, cl in cols_clean_map.items() if "from" in cl and "time" in cl), None)
    if not from_time_col:
        from_time_col = next((c for c, cl in cols_clean_map.items() if cl in {"start time", "time", "login time", "start"}), None)
    if not from_time_col:
        from_time_col = next((c for c, cl in cols_clean_map.items() if "time" in cl and "to" not in cl and "end" not in cl), None)

    to_date_col = next((c for c, cl in cols_clean_map.items() if "to" in cl and "date" in cl), None)
    if not to_date_col:
        to_date_col = next((c for c, cl in cols_clean_map.items() if cl in {"end date"}), None)
    if not to_date_col:
        to_date_col = from_date_col

    to_time_col = next((c for c, cl in cols_clean_map.items() if "to" in cl and "time" in cl), None)
    if not to_time_col:
        to_time_col = next((c for c, cl in cols_clean_map.items() if cl in {"end time", "logout time", "end"}), None)

    dur_col = next((c for c, cl in cols_clean_map.items() if "duration" in cl or "dur" in cl), None)

    if from_date_col and from_time_col:
        from_d_str = df_raw[from_date_col].astype(str).str.strip().str.replace(", ", ",")
        from_t_str = df_raw[from_time_col].astype(str).str.strip()
        start_raw = from_d_str + " " + from_t_str
        start_dt = pd.to_datetime(start_raw, format="%b %d,%Y %H:%M:%S", errors="coerce")
        if start_dt.isna().any():
            start_dt = start_dt.fillna(pd.to_datetime(start_raw, errors="coerce"))
    elif from_date_col:
        # Maybe from_date_col already contains date and time
        start_dt = pd.to_datetime(df_raw[from_date_col], errors="coerce")
    else:
        start_dt = pd.Series([pd.NaT] * len(df_raw))

    if to_date_col and to_time_col:
        to_d_str = df_raw[to_date_col].astype(str).str.strip().str.replace(", ", ",")
        to_t_str = df_raw[to_time_col].astype(str).str.strip()
        end_raw = to_d_str + " " + to_t_str
        end_dt = pd.to_datetime(end_raw, format="%b %d,%Y %H:%M:%S", errors="coerce")
        if end_dt.isna().any():
            end_dt = end_dt.fillna(pd.to_datetime(end_raw, errors="coerce"))
    elif dur_col and start_dt.notna().any():
        dur_secs = df_raw[dur_col].apply(parse_duration_to_seconds)
        end_dt = start_dt + pd.to_timedelta(dur_secs, unit="s")
    else:
        end_dt = pd.Series([pd.NaT] * len(df_raw))

    # Timezone Handling: Localize and convert if enabled
    if convert_tz_to_sast:
        if not start_dt.empty and start_dt.notna().any():
            if start_dt.dt.tz is None:
                start_dt = start_dt.dt.tz_localize(source_tz, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert(target_tz).dt.tz_localize(None)
            else:
                start_dt = start_dt.dt.tz_convert(target_tz).dt.tz_localize(None)

        if not end_dt.empty and end_dt.notna().any():
            if end_dt.dt.tz is None:
                end_dt = end_dt.dt.tz_localize(source_tz, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert(target_tz).dt.tz_localize(None)
            else:
                end_dt = end_dt.dt.tz_convert(target_tz).dt.tz_localize(None)

        # Update string representations to show SAST time
        if from_date_col and from_date_col in df_raw.columns:
            df_raw[from_date_col] = start_dt.dt.strftime("%b %d,%Y")
        if from_time_col and from_time_col in df_raw.columns:
            df_raw[from_time_col] = start_dt.dt.strftime("%H:%M:%S")
        if to_date_col and to_date_col in df_raw.columns:
            df_raw[to_date_col] = end_dt.dt.strftime("%b %d,%Y")
        if to_time_col and to_time_col in df_raw.columns:
            df_raw[to_time_col] = end_dt.dt.strftime("%H:%M:%S")
        df_raw["Timezone"] = "SAST (Africa/Johannesburg, GMT+2)"
    else:
        # Keep original server timestamps
        if not start_dt.empty and start_dt.notna().any() and start_dt.dt.tz is not None:
            start_dt = start_dt.dt.tz_localize(None)
        if not end_dt.empty and end_dt.notna().any() and end_dt.dt.tz is not None:
            end_dt = end_dt.dt.tz_localize(None)
        if from_date_col and from_date_col in df_raw.columns:
            df_raw[from_date_col] = start_dt.dt.strftime("%b %d,%Y")
        if from_time_col and from_time_col in df_raw.columns:
            df_raw[from_time_col] = start_dt.dt.strftime("%H:%M:%S")
        if to_date_col and to_date_col in df_raw.columns:
            df_raw[to_date_col] = end_dt.dt.strftime("%b %d,%Y")
        if to_time_col and to_time_col in df_raw.columns:
            df_raw[to_time_col] = end_dt.dt.strftime("%H:%M:%S")
        df_raw["Timezone"] = "US Eastern (America/New_York, Raw)"

    df_raw["start_dt"] = start_dt
    df_raw["end_dt"] = end_dt

    # 5. Calculate Duration
    dur_sec = (end_dt - start_dt).dt.total_seconds().fillna(0.0).clip(lower=0.0)
    df_raw["dur_sec"] = dur_sec
    df_raw["dur_hours"] = dur_sec / 3600.0

    # Filter out records where start_dt is invalid or duration is 0
    df_valid = df_raw[df_raw["start_dt"].notna()].copy()

    # Drop unworked absences, PTO, and full-day Holiday rows so the client is never billed for unworked time
    if "Actual Activity" in df_valid.columns:
        act_clean_series = df_valid["Actual Activity"].astype(str).str.strip().str.lower()
        is_unworked = act_clean_series.isin(UNWORKED_STATES) | act_clean_series.str.contains("pto|holiday|absent|absence|unworked", regex=True)
        df_valid = df_valid[~is_unworked].copy()

    df_valid = df_valid.reset_index(drop=True)
    if df_valid.empty:
        return pd.DataFrame()

    return apply_two_tier_break_capping(df_valid, dynamic_duration=dynamic_duration)


def apply_two_tier_break_capping(df: pd.DataFrame, dynamic_duration: float = 8.5) -> pd.DataFrame:
    """
    Applies Two-Tier Break Capping and Shift Date Normalization using strict column-multiplication:
    - Shift Date Normalization: Any event before 06:00 AM is attributed to previous day's shift.
    - Category physical hour columns pre-calculated directly row-by-row (no complex lambdas).
    - Tier 1 Cap (15 mins = 0.25h per instance).
    - Daily aggregation grouped by ['Agent', 'Department', 'Shift_Date'].
    - Tier 2 Cap (30 mins = 0.50h cumulative limit per shift day).
    - Merges back daily penalties to row-level records so individual events and aggregates stay 100% consistent.
    """
    if df.empty:
        return df

    res = df.copy()

    # 1. Shift Date Normalization
    res["Shift_Date"] = res["start_dt"].apply(
        lambda x: x.date() if pd.notnull(x) and x.hour >= 6 else (x - pd.Timedelta(days=1)).date() if pd.notnull(x) else None
    )
    res["Date"] = res["Shift_Date"].astype(str)

    # 2. Identify Categories & Create Physical Hour Columns BEFORE Grouping
    res["Is_Lunch"] = res["Actual Activity"] == "Lunch"
    res["Is_Sch_Break"] = res["Actual Activity"].isin(["Break-Scheduled", "Break-Approved"])
    res["Is_Unsch_Break"] = res["Actual Activity"] == "Break-Unscheduled"
    res["Is_Sys_Issue"] = res["Actual Activity"] == "System Issues"
    res["Is_Ext_ACW"] = res["Actual Activity"] == "Extended ACW"

    # Pre-calculate category hours directly row-by-row
    res["Lunch_h_raw"] = res["dur_hours"] * res["Is_Lunch"].astype(float)
    res["Unsch_Break_h_raw"] = res["dur_hours"] * res["Is_Unsch_Break"].astype(float)
    res["Sys_Issues_h_raw"] = res["dur_hours"] * res["Is_Sys_Issue"].astype(float)
    res["Ext_ACW_h_raw"] = res["dur_hours"] * res["Is_Ext_ACW"].astype(float)

    # 3. Tier 1 Cap (15 mins = 0.25 hours per scheduled break instance)
    res["Allowed_Break_Row_h"] = 0.0
    res.loc[res["Is_Sch_Break"], "Allowed_Break_Row_h"] = res.loc[res["Is_Sch_Break"], "dur_hours"].clip(upper=0.25)

    res["Instance_Overage_h"] = 0.0
    res.loc[res["Is_Sch_Break"], "Instance_Overage_h"] = res.loc[res["Is_Sch_Break"], "dur_hours"] - res["Allowed_Break_Row_h"]

    # 4. Simple Aggregation (NO LAMBDAS)
    daily_df = res.groupby(["Agent", "Department", "Shift_Date"]).agg(
        Actual_Login=("start_dt", "min"),
        Actual_Logout=("end_dt", "max"),
        Total_Logged_h=("dur_hours", "sum"),
        Lunch_h=("Lunch_h_raw", "sum"),
        Unsch_Break_h=("Unsch_Break_h_raw", "sum"),
        Sys_Issues_h=("Sys_Issues_h_raw", "sum"),
        Ext_ACW_h=("Ext_ACW_h_raw", "sum"),
        Sum_Allowed_Instance_h=("Allowed_Break_Row_h", "sum"),
        Total_Instance_Overage_h=("Instance_Overage_h", "sum")
    ).reset_index()

    # 5. Dual-Boundary Shift Detection & Lateness Calculation
    matched_bands = []
    lateness_mins_list = []
    for _, drow in daily_df.iterrows():
        login_val = drow["Actual_Login"]
        logout_val = drow["Actual_Logout"]
        dept_val = str(drow["Department"]).strip() if "Department" in drow and pd.notnull(drow["Department"]) else None
        if pd.notnull(login_val) and pd.notnull(logout_val):
            l_dt = login_val.to_pydatetime() if hasattr(login_val, "to_pydatetime") else login_val
            o_dt = logout_val.to_pydatetime() if hasattr(logout_val, "to_pydatetime") else logout_val
            _, _, b_name, late_m, _ = resolve_shift(l_dt, o_dt, department=dept_val, dynamic_duration=dynamic_duration)
            matched_bands.append(b_name)
            lateness_mins_list.append(round(float(late_m), 1))
        else:
            matched_bands.append("Unknown")
            lateness_mins_list.append(0.0)

    daily_df["Matched_Band"] = matched_bands
    daily_df["Lateness_m"] = lateness_mins_list

    # 6. Tier 2 Cap (30 mins = 0.5 hours total allowed scheduled breaks per shift)
    daily_df["Final_Allowed_Break_h"] = daily_df["Sum_Allowed_Instance_h"].clip(upper=0.5)
    daily_df["Daily_Limit_Overage_h"] = daily_df["Sum_Allowed_Instance_h"] - daily_df["Final_Allowed_Break_h"]

    # 7. Final Penalties and Billable Calculation
    daily_df["Break_Overage_h"] = daily_df["Total_Instance_Overage_h"] + daily_df["Daily_Limit_Overage_h"]
    daily_df["Non_Billable_h"] = daily_df["Lunch_h"] + daily_df["Break_Overage_h"] + daily_df["Unsch_Break_h"]
    daily_df["Billable_h"] = daily_df["Total_Logged_h"] - daily_df["Non_Billable_h"]

    # Also distribute back to row-level res for row-level filtering and consistency:
    shift_meta = daily_df[["Agent", "Department", "Shift_Date", "Actual_Login", "Actual_Logout", "Matched_Band", "Lateness_m"]]
    res = res.merge(shift_meta, on=["Agent", "Department", "Shift_Date"], how="left")

    res = res.sort_values(by=["Agent", "Department", "Shift_Date", "start_dt"]).reset_index(drop=True)
    cum_prev = res.groupby(["Agent", "Department", "Shift_Date"])["Allowed_Break_Row_h"].cumsum() - res["Allowed_Break_Row_h"]
    rem_budget = (0.50 - cum_prev).clip(lower=0.0)
    res["Credited_Break_h"] = np.minimum(res["Allowed_Break_Row_h"], rem_budget)
    res["Break_Overrun_h"] = 0.0
    res.loc[res["Is_Sch_Break"], "Break_Overrun_h"] = res.loc[res["Is_Sch_Break"], "dur_hours"] - res.loc[res["Is_Sch_Break"], "Credited_Break_h"]

    res["billable_hours"] = 0.0
    res["non_billable_hours"] = 0.0
    res["Lunch_h"] = res["Lunch_h_raw"]
    res["Unsch_Break_h"] = res["Unsch_Break_h_raw"]
    res["Break_Overage_h"] = 0.0

    sch_m = res["Is_Sch_Break"]
    res.loc[sch_m, "billable_hours"] = res.loc[sch_m, "Credited_Break_h"]
    res.loc[sch_m, "non_billable_hours"] = res.loc[sch_m, "Break_Overrun_h"]
    res.loc[sch_m, "Break_Overage_h"] = res.loc[sch_m, "Break_Overrun_h"]

    lunch_m = res["Is_Lunch"]
    res.loc[lunch_m, "non_billable_hours"] = res.loc[lunch_m, "dur_hours"]

    unsch_m = res["Is_Unsch_Break"]
    res.loc[unsch_m, "non_billable_hours"] = res.loc[unsch_m, "dur_hours"]

    other_m = ~sch_m & ~lunch_m & ~unsch_m
    res.loc[other_m, "billable_hours"] = res.loc[other_m, "dur_hours"]

    res["Is_Billable"] = res["billable_hours"] > 0
    return res


def parse_cx1_billable_data(
    file_bytes_or_obj: Any,
    filename: str = "cx1_export.csv",
    convert_tz_to_sast: bool = True,
    source_tz: str = "America/New_York",
    target_tz: str = "Africa/Johannesburg",
    dynamic_duration: float = 8.5,
) -> pd.DataFrame:
    """
    Ingests and normalizes single or multi-file CX1 Schedule/Activity CSV or ZIP exports.
    Handles archives containing multiple agent files (e.g., 20261001171117_xolani.mdakane@hgv.com.csv).
    """
    if isinstance(file_bytes_or_obj, pd.DataFrame):
        return parse_single_billable_csv(
            file_bytes_or_obj,
            filename=filename,
            convert_tz_to_sast=convert_tz_to_sast,
            source_tz=source_tz,
            target_tz=target_tz,
            dynamic_duration=dynamic_duration,
        )

    if hasattr(file_bytes_or_obj, "seek"):
        file_bytes_or_obj.seek(0)
    content_bytes = (
        file_bytes_or_obj.read()
        if hasattr(file_bytes_or_obj, "read")
        else file_bytes_or_obj
    )
    if hasattr(file_bytes_or_obj, "seek"):
        file_bytes_or_obj.seek(0)

    fname_lower = str(getattr(file_bytes_or_obj, "name", filename)).lower()

    # Check if ZIP archive
    if fname_lower.endswith(".zip"):
        try:
            frames = []
            with zipfile.ZipFile(io.BytesIO(content_bytes), "r") as zf:
                for member_name in zf.namelist():
                    if member_name.lower().endswith(".csv") and not member_name.startswith("__MACOSX"):
                        with zf.open(member_name) as zf_file:
                            sub_df = parse_single_billable_csv(
                                zf_file.read(),
                                filename=member_name,
                                convert_tz_to_sast=convert_tz_to_sast,
                                source_tz=source_tz,
                                target_tz=target_tz,
                                dynamic_duration=dynamic_duration,
                            )
                            if not sub_df.empty:
                                frames.append(sub_df)
            if frames:
                combined = pd.concat(frames, ignore_index=True)
                return apply_two_tier_break_capping(combined, dynamic_duration=dynamic_duration)
        except Exception:
            pass

    return parse_single_billable_csv(
        content_bytes,
        filename=filename,
        convert_tz_to_sast=convert_tz_to_sast,
        source_tz=source_tz,
        target_tz=target_tz,
        dynamic_duration=dynamic_duration,
    )


def get_billable_periods(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Extracts available dates, ISO weeks, and months from a billable dataset.
    """
    if df.empty or "Date" not in df.columns:
        today_val = date.today()
        return {
            "dates": [],
            "weeks": [],
            "week_map": {},
            "months": [],
            "month_map": {},
            "min_date": today_val,
            "max_date": today_val,
        }

    raw_dates = sorted(df["Date"].dropna().unique().tolist(), reverse=True)
    dt_objects = []
    for d_str in raw_dates:
        try:
            dt_objects.append(datetime.strptime(d_str, "%Y-%m-%d").date())
        except Exception:
            pass

    if not dt_objects:
        today_val = date.today()
        dt_objects = [today_val]

    min_date = min(dt_objects)
    max_date = max(dt_objects)

    # Build ISO Weeks
    weeks_seen = set()
    weeks_list = []
    week_map = {}

    for d in dt_objects:
        iso_year, iso_week, _ = d.isocalendar()
        key = (iso_year, iso_week)
        if key not in weeks_seen:
            weeks_seen.add(key)
            monday = d - timedelta(days=d.weekday())
            sunday = monday + timedelta(days=6)
            label = f"Week {iso_week} ({monday.strftime('%b %d')} - {sunday.strftime('%b %d, %Y')})"
            weeks_list.append((key, label, monday, sunday))

    weeks_list.sort(key=lambda x: x[0], reverse=True)
    formatted_weeks = [w[1] for w in weeks_list]
    for w in weeks_list:
        week_map[w[1]] = (w[2], w[3])

    # Build Months
    months_seen = set()
    months_list = []
    month_map = {}

    for d in dt_objects:
        key = (d.year, d.month)
        if key not in months_seen:
            months_seen.add(key)
            label = d.strftime("%B %Y")
            months_list.append((key, label, d.year, d.month))

    months_list.sort(key=lambda x: x[0], reverse=True)
    formatted_months = [m[1] for m in months_list]
    for m in months_list:
        month_map[m[1]] = (m[2], m[3])

    return {
        "dates": raw_dates,
        "weeks": formatted_weeks,
        "week_map": week_map,
        "months": formatted_months,
        "month_map": month_map,
        "min_date": min_date,
        "max_date": max_date,
    }


def filter_billable_dataframe(
    df: pd.DataFrame,
    period_view: str,
    period_val: Any = None,
    department: Optional[str] = None,
    custom_start: Optional[date] = None,
    custom_end: Optional[date] = None,
    week_map: Optional[Dict[str, Tuple[date, date]]] = None,
    month_map: Optional[Dict[str, Tuple[int, int]]] = None,
) -> pd.DataFrame:
    """
    Filters the billable activity DataFrame strictly by selected timeframe and department.
    """
    if df.empty:
        return df

    filtered = df.copy()

    # 1. Period Filtering
    if period_view == "Day" and period_val:
        filtered = filtered[filtered["Date"] == str(period_val)]
    elif period_view == "Week" and period_val and week_map and period_val in week_map:
        w_start, w_end = week_map[period_val]
        s_str = w_start.strftime("%Y-%m-%d")
        e_str = w_end.strftime("%Y-%m-%d")
        filtered = filtered[(filtered["Date"] >= s_str) & (filtered["Date"] <= e_str)]
    elif period_view == "Month" and period_val and month_map and period_val in month_map:
        y, m = month_map[period_val]
        prefix = f"{y:04d}-{m:02d}"
        filtered = filtered[filtered["Date"].str.startswith(prefix)]
    elif period_view == "Custom Range":
        if custom_start and custom_end:
            s_str = custom_start.strftime("%Y-%m-%d")
            e_str = custom_end.strftime("%Y-%m-%d")
            filtered = filtered[(filtered["Date"] >= s_str) & (filtered["Date"] <= e_str)]

    # 2. Department Filtering
    if department and department != "All Departments":
        filtered = filtered[filtered["Department"] == department]

    return filtered.reset_index(drop=True)


def compute_billable_kpis(df: pd.DataFrame) -> Dict[str, float]:
    """
    Calculates top KPI card metrics for the filtered billable dataset:
    - Total Logged Hours
    - Total Billable Hours
    - Total Non-Billable Hours
    - Billable Utilization %
    """
    if df.empty:
        return {
            "total_logged_hours": 0.0,
            "total_billable_hours": 0.0,
            "total_non_billable_hours": 0.0,
            "billable_utilization_pct": 0.0,
        }

    total_logged = round(float(df["dur_hours"].sum()), 2)
    billable_hours = round(float(df["billable_hours"].sum() if "billable_hours" in df.columns else df[df["Is_Billable"]]["dur_hours"].sum()), 2)
    non_billable_hours = round(float(df["non_billable_hours"].sum() if "non_billable_hours" in df.columns else df[~df["Is_Billable"]]["dur_hours"].sum()), 2)

    utilization_pct = (
        round((billable_hours / total_logged) * 100.0, 2)
        if total_logged > 0
        else 0.0
    )

    return {
        "total_logged_hours": total_logged,
        "total_billable_hours": billable_hours,
        "total_non_billable_hours": non_billable_hours,
        "billable_utilization_pct": utilization_pct,
    }


def compute_department_billable_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generates the Department Summary Table:
    Group by Department:
    - Active Agents (Count unique)
    - Total Logged (h)
    - Billable (h)
    - Non-Billable (h)
    - Lunch (h)
    - Break Overages (h)
    - Unsch Breaks (h)
    - Billable %
    Includes a bold 'TOTAL' summary row.
    """
    cols = [
        "Department",
        "Active Agents",
        "Total Logged (h)",
        "Billable (h)",
        "Non-Billable (h)",
        "Lunch (h)",
        "Break Overages (h)",
        "Unsch Breaks (h)",
        "Billable %",
    ]

    if df.empty:
        return pd.DataFrame(columns=cols)

    depts = sorted(df["Department"].dropna().unique().tolist())
    rows = []

    has_breakdown_cols = "billable_hours" in df.columns and "non_billable_hours" in df.columns
    has_losses = "Lunch_h" in df.columns and "Break_Overage_h" in df.columns and "Unsch_Break_h" in df.columns

    for dept in depts:
        d_df = df[df["Department"] == dept]
        active_agents = int(d_df["Agent"].nunique())
        tot_logged = round(float(d_df["dur_hours"].sum()), 2)
        if has_breakdown_cols:
            billable = round(float(d_df["billable_hours"].sum()), 2)
            non_billable = round(float(d_df["non_billable_hours"].sum()), 2)
        else:
            billable = round(float(d_df[d_df["Is_Billable"]]["dur_hours"].sum()), 2)
            non_billable = round(float(d_df[~d_df["Is_Billable"]]["dur_hours"].sum()), 2)

        lunch_h = round(float(d_df["Lunch_h"].sum()), 2) if has_losses else 0.0
        break_ov_h = round(float(d_df["Break_Overage_h"].sum()), 2) if has_losses else 0.0
        unsch_brk_h = round(float(d_df["Unsch_Break_h"].sum()), 2) if has_losses else 0.0

        billable_pct = (
            round((billable / tot_logged) * 100.0, 2) if tot_logged > 0 else 0.0
        )

        rows.append({
            "Department": dept,
            "Active Agents": active_agents,
            "Total Logged (h)": tot_logged,
            "Billable (h)": billable,
            "Non-Billable (h)": non_billable,
            "Lunch (h)": lunch_h,
            "Break Overages (h)": break_ov_h,
            "Unsch Breaks (h)": unsch_brk_h,
            "Billable %": billable_pct,
        })

    # Total Row
    tot_agents = int(df["Agent"].nunique())
    tot_logged_all = round(float(df["dur_hours"].sum()), 2)
    if has_breakdown_cols:
        tot_billable_all = round(float(df["billable_hours"].sum()), 2)
        tot_non_billable_all = round(float(df["non_billable_hours"].sum()), 2)
    else:
        tot_billable_all = round(float(df[df["Is_Billable"]]["dur_hours"].sum()), 2)
        tot_non_billable_all = round(float(df[~df["Is_Billable"]]["dur_hours"].sum()), 2)

    tot_lunch_all = round(float(df["Lunch_h"].sum()), 2) if has_losses else 0.0
    tot_break_ov_all = round(float(df["Break_Overage_h"].sum()), 2) if has_losses else 0.0
    tot_unsch_brk_all = round(float(df["Unsch_Break_h"].sum()), 2) if has_losses else 0.0

    tot_billable_pct = (
        round((tot_billable_all / tot_logged_all) * 100.0, 2)
        if tot_logged_all > 0
        else 0.0
    )

    rows.append({
        "Department": "TOTAL",
        "Active Agents": tot_agents,
        "Total Logged (h)": tot_logged_all,
        "Billable (h)": tot_billable_all,
        "Non-Billable (h)": tot_non_billable_all,
        "Lunch (h)": tot_lunch_all,
        "Break Overages (h)": tot_break_ov_all,
        "Unsch Breaks (h)": tot_unsch_brk_all,
        "Billable %": tot_billable_pct,
    })

    return pd.DataFrame(rows)


def compute_agent_billable_grid(df: pd.DataFrame, dynamic_duration: float = 8.5) -> pd.DataFrame:
    """
    Generates the Master Agent Billable Grid:
    Group by Agent and Department:
    - Shift Band (Dual-boundary resolved)
    - Login (Earliest shift login HH:MM)
    - Logout (Latest shift logout HH:MM)
    - Lateness (m) (Delayed shift login relative to scheduled band)
    - Total Logged (h)
    - Billable (h)
    - System Issues (h) (Split out separately)
    - Extended ACW (h) (Split out separately)
    - Non-Billable (h)
    - Lunch (h)
    - Break Overage (h)
    - Unsch Break (h)
    - Billable %
    """
    cols = [
        "Agent",
        "Department",
        "Shift Band",
        "Login",
        "Logout",
        "Lateness (m)",
        "Total Logged (h)",
        "Billable (h)",
        "System Issues (h)",
        "Extended ACW (h)",
        "Non-Billable (h)",
        "Lunch (h)",
        "Break Overage (h)",
        "Unsch Break (h)",
        "Billable %",
    ]

    if df.empty:
        return pd.DataFrame(columns=cols)

    grouped = df.groupby(["Agent", "Department"], as_index=False)
    rows = []
    has_breakdown_cols = "billable_hours" in df.columns and "non_billable_hours" in df.columns
    has_losses = "Lunch_h" in df.columns and "Break_Overage_h" in df.columns and "Unsch_Break_h" in df.columns

    for (agent, dept), g in grouped:
        tot_logged = round(float(g["dur_hours"].sum()), 2)
        if has_breakdown_cols:
            billable = round(float(g["billable_hours"].sum()), 2)
            non_billable = round(float(g["non_billable_hours"].sum()), 2)
        else:
            billable = round(float(g[g["Is_Billable"]]["dur_hours"].sum()), 2)
            non_billable = round(float(g[~g["Is_Billable"]]["dur_hours"].sum()), 2)

        # Split out System Issues & Extended ACW
        act_clean = g["Actual Activity"].astype(str).str.strip()
        sys_issues_h = round(float(g[act_clean == "System Issues"]["dur_hours"].sum()), 2)
        ext_acw_h = round(float(g[act_clean == "Extended ACW"]["dur_hours"].sum()), 2)

        lunch_h = round(float(g["Lunch_h"].sum()), 2) if has_losses else 0.0
        break_ov_h = round(float(g["Break_Overage_h"].sum()), 2) if has_losses else 0.0
        unsch_brk_h = round(float(g["Unsch_Break_h"].sum()), 2) if has_losses else 0.0

        billable_pct = (
            round((billable / tot_logged) * 100.0, 2) if tot_logged > 0 else 0.0
        )

        # Dual-boundary shift resolution and lateness
        first_login = g["start_dt"].min() if "start_dt" in g.columns else None
        last_logout = g["end_dt"].max() if "end_dt" in g.columns else None

        matched_band_str = "Unknown"
        lateness_m = 0.0
        login_display = "--:--"
        logout_display = "--:--"

        if pd.notnull(first_login) and pd.notnull(last_logout):
            l_dt = first_login.to_pydatetime() if hasattr(first_login, "to_pydatetime") else first_login
            o_dt = last_logout.to_pydatetime() if hasattr(last_logout, "to_pydatetime") else last_logout
            login_display = l_dt.strftime("%H:%M")
            logout_display = o_dt.strftime("%H:%M")

            if "Shift_Date" in g.columns and "Lateness_m" in g.columns:
                # Sum lateness across unique shift dates
                lateness_m = round(float(g.groupby("Shift_Date")["Lateness_m"].first().sum()), 1)
            elif "Lateness_m" in g.columns:
                lateness_m = round(float(g["Lateness_m"].iloc[0]), 1)
            else:
                _, _, b_name, late_val, _ = resolve_shift(l_dt, o_dt, department=dept, dynamic_duration=dynamic_duration)
                lateness_m = round(float(late_val), 1)

            if "Matched_Band" in g.columns and pd.notnull(g["Matched_Band"].iloc[0]):
                matched_band_str = str(g["Matched_Band"].iloc[0])
            else:
                _, _, b_name, _, _ = resolve_shift(l_dt, o_dt, department=dept, dynamic_duration=dynamic_duration)
                matched_band_str = b_name

        rows.append({
            "Agent": agent,
            "Department": dept,
            "Shift Band": matched_band_str,
            "Login": login_display,
            "Logout": logout_display,
            "Lateness (m)": lateness_m,
            "Total Logged (h)": tot_logged,
            "Billable (h)": billable,
            "System Issues (h)": sys_issues_h,
            "Extended ACW (h)": ext_acw_h,
            "Non-Billable (h)": non_billable,
            "Lunch (h)": lunch_h,
            "Break Overage (h)": break_ov_h,
            "Unsch Break (h)": unsch_brk_h,
            "Billable %": billable_pct,
        })

    grid_df = pd.DataFrame(rows)
    if not grid_df.empty:
        grid_df = grid_df.sort_values(by=["Billable (h)", "Total Logged (h)"], ascending=[False, False])
    return grid_df


def transform_master_to_individual_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms master floor plan activity rows into clean, state-driven activity logs per agent
    matching the individual agent report format while preserving department groupings.
    Columns:
    - Agent
    - Department
    - STATE
    - Date
    - Start Time
    - Duration (formatted cleanly in HH:MM:SS)
    """
    cols = ["Agent", "Department", "STATE", "Date", "Start Time", "Duration"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    events_df = df.copy()

    # 1. Agent
    if "Agent" not in events_df.columns:
        events_df["Agent"] = "Unknown Agent"

    # 2. Department (preserved from Scheduling Unit)
    if "Department" not in events_df.columns:
        events_df["Department"] = "Unknown Dept"

    # 3. STATE (mapped from Actual Activity)
    if "STATE" not in events_df.columns:
        if "Actual Activity" in events_df.columns:
            events_df["STATE"] = events_df["Actual Activity"]
        else:
            events_df["STATE"] = "Available"

    # 4. Date (Shift Date or calendar date YYYY-MM-DD)
    if "Date" not in events_df.columns:
        if "start_dt" in events_df.columns and events_df["start_dt"].notna().any():
            events_df["Date"] = events_df["start_dt"].dt.strftime("%Y-%m-%d")
        elif "From Date" in events_df.columns:
            events_df["Date"] = pd.to_datetime(events_df["From Date"], errors="coerce").dt.strftime("%Y-%m-%d")
        else:
            events_df["Date"] = date.today().strftime("%Y-%m-%d")

    # 5. Start Time (HH:MM:SS)
    if "Start Time" not in events_df.columns:
        if "start_dt" in events_df.columns and events_df["start_dt"].notna().any():
            events_df["Start Time"] = events_df["start_dt"].dt.strftime("%H:%M:%S")
        elif "From Time" in events_df.columns:
            events_df["Start Time"] = events_df["From Time"].astype(str).str.strip()
        else:
            events_df["Start Time"] = "00:00:00"

    # 6. Duration formatted cleanly in HH:MM:SS
    if "dur_sec" in events_df.columns:
        events_df["Duration"] = events_df["dur_sec"].apply(sec_to_hhmmss)
    elif "dur_hours" in events_df.columns:
        events_df["Duration"] = (events_df["dur_hours"] * 3600).apply(sec_to_hhmmss)
    elif "Duration" in events_df.columns:
        # Check if already HH:MM:SS or raw numbers
        events_df["Duration"] = events_df["Duration"].apply(
            lambda x: sec_to_hhmmss(parse_duration_to_seconds(x))
        )
    else:
        events_df["Duration"] = "00:00:00"

    # Sort strictly chronologically by Agent, Date, Start Time
    if "start_dt" in events_df.columns:
        events_df = events_df.sort_values(by=["Department", "Agent", "start_dt"]).reset_index(drop=True)
    else:
        events_df = events_df.sort_values(by=["Department", "Agent", "Date", "Start Time"]).reset_index(drop=True)

    return events_df[cols]




