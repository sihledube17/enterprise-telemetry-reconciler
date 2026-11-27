"""
Unit tests for the NICE CXone Shift & Adherence Reconciliation Engine.
"""

import io
from datetime import datetime, timedelta
import pandas as pd
import pytest

from reconciler_engine import (
    parse_duration_to_seconds,
    parse_datetime_unified,
    assign_shift_band,
    AgentStateRecord,
    ReconcilerConfig,
    filter_prior_day_carryover_and_span_midnight,
    reconcile_agent_shift,
    process_uploaded_files,
    summarize_results_to_dataframe,
    compute_shift_band_metrics,
    compute_floor_kpis,
    compute_leakage_breakdown,
    compute_classified_leakage_table,
    BILLABLE_STATES,
    parse_cx1_billable_data,
    get_billable_periods,
    filter_billable_dataframe,
    compute_billable_kpis,
    compute_department_billable_summary,
    compute_agent_billable_grid,
)
from sample_data import (
    generate_sample_agents_dataset,
    create_sample_zip_bytes,
    generate_sample_cx1_billable_dataset,
    create_sample_cx1_billable_csv_bytes,
    create_sample_cx1_billable_zip_bytes,
)
from database import (
    init_db,
    get_db_connection,
)



def test_parse_duration_to_seconds():
    # MM:SS
    assert parse_duration_to_seconds("05:30") == 330
    assert parse_duration_to_seconds("00:45") == 45
    # HH:MM:SS
    assert parse_duration_to_seconds("01:15:20") == 4520
    assert parse_duration_to_seconds("00:03:00") == 180
    assert parse_duration_to_seconds("08:00:00") == 28800
    # D:HH:MM:SS
    assert parse_duration_to_seconds("1:02:15:30") == 1 * 86400 + 2 * 3600 + 15 * 60 + 30
    # Integer/Float
    assert parse_duration_to_seconds(120) == 120
    assert parse_duration_to_seconds(120.0) == 120
    # Edge cases
    assert parse_duration_to_seconds("") == 0
    assert parse_duration_to_seconds(None) == 0


def test_parse_datetime_unified():
    dt1 = parse_datetime_unified("Sat Sep 19, 2026", "05:33:03 PM")
    assert dt1 == datetime(2026, 9, 19, 17, 33, 3)

    dt2 = parse_datetime_unified("2026-09-19", "14:30:00")
    assert dt2 == datetime(2026, 9, 19, 14, 30, 0)

    dt3 = parse_datetime_unified("09/19/2026", "02:15:00 AM")
    assert dt3 == datetime(2026, 9, 19, 2, 15, 0)


def test_shift_band_assignment():
    # Afternoon: 14:00 to 15:30
    assert assign_shift_band(datetime(2026, 9, 19, 14, 0)) == "Afternoon"
    assert assign_shift_band(datetime(2026, 9, 19, 15, 0)) == "Afternoon"
    assert assign_shift_band(datetime(2026, 9, 19, 15, 30)) == "Afternoon"

    # Twilight: 16:00 to 17:15
    assert assign_shift_band(datetime(2026, 9, 19, 16, 0)) == "Twilight"
    assert assign_shift_band(datetime(2026, 9, 19, 16, 45)) == "Twilight"
    assert assign_shift_band(datetime(2026, 9, 19, 17, 15)) == "Twilight"

    # Night: > 17:15
    assert assign_shift_band(datetime(2026, 9, 19, 17, 30)) == "Night"
    assert assign_shift_band(datetime(2026, 9, 19, 19, 0)) == "Night"

    # None
    assert assign_shift_band(None) == "Unknown"


def test_filter_prior_day_carryover():
    # Simulate agent with early morning carryover (00:00 to 02:00 AM), then shift login at 15:00
    t0 = datetime(2026, 9, 19, 0, 15)
    t1 = datetime(2026, 9, 19, 1, 0)
    t2 = datetime(2026, 9, 19, 2, 0)
    t3 = datetime(2026, 9, 19, 15, 0)  # Primary shift login
    t4 = datetime(2026, 9, 19, 15, 30)

    records = [
        AgentStateRecord("Available", "", "", t0, 2700, t0 + timedelta(seconds=2700)),
        AgentStateRecord("Inbound Contact", "CT1", "Care", t1, 3600, t1 + timedelta(seconds=3600)),
        AgentStateRecord("Logged Out", "", "", t2, 3600, t2 + timedelta(seconds=3600)),
        AgentStateRecord("Available", "", "", t3, 1800, t3 + timedelta(seconds=1800)),
        AgentStateRecord("Inbound Contact", "CT2", "Care", t4, 3600, t4 + timedelta(seconds=3600)),
    ]

    filtered, start, end = filter_prior_day_carryover_and_span_midnight(records)
    assert len(filtered) == 2
    assert filtered[0].start_time == t3
    assert start == t3


def test_overnight_shift_spanning():
    # Shift starting at 17:30 and spanning through 02:00 AM next day
    t_start = datetime(2026, 9, 19, 17, 30)
    t_mid = datetime(2026, 9, 19, 23, 30)
    t_past_midnight = datetime(2026, 9, 20, 1, 0)
    t_end = datetime(2026, 9, 20, 2, 0)

    records = [
        AgentStateRecord("Available", "", "", t_start, 3600, t_start + timedelta(hours=1)),
        AgentStateRecord("Inbound Contact", "CT3", "", t_mid, 5400, t_mid + timedelta(minutes=90)),
        AgentStateRecord("Available", "", "", t_past_midnight, 3600, t_past_midnight + timedelta(hours=1)),
        AgentStateRecord("Logged Out", "", "", t_end, 3600, t_end + timedelta(hours=1)),
    ]

    filtered, start, end = filter_prior_day_carryover_and_span_midnight(records)
    assert len(filtered) == 4
    assert start == t_start
    assert assign_shift_band(start) == "Night"


def test_edge_case_break_reallocation():
    # Agent with 0 lunch instances and 3 scheduled breaks: 12 min, 28 min, 14 min
    # The 28-min break (1680 sec >= 1500 sec) must be reallocated to lunch
    base_t = datetime(2026, 9, 19, 16, 0)
    records = [
        AgentStateRecord("Available", "", "", base_t, 3600, base_t + timedelta(hours=1)),
        AgentStateRecord("Break", "", "", base_t + timedelta(hours=1), 720, base_t + timedelta(hours=1, minutes=12)),
        AgentStateRecord("Available", "", "", base_t + timedelta(hours=2), 3600, base_t + timedelta(hours=3)),
        # 28 min break candidate for lunch
        AgentStateRecord("Break", "", "", base_t + timedelta(hours=3), 1680, base_t + timedelta(hours=3, minutes=28)),
        AgentStateRecord("Available", "", "", base_t + timedelta(hours=4), 3600, base_t + timedelta(hours=5)),
        AgentStateRecord("Break", "", "", base_t + timedelta(hours=5), 840, base_t + timedelta(hours=5, minutes=14)),
        AgentStateRecord("Inbound Contact", "CT4", "", base_t + timedelta(hours=6), 7200, base_t + timedelta(hours=8)),
    ]

    cfg = ReconcilerConfig(target_shift_hours=8.0, lunch_cap_minutes=30.0, break_cap_minutes=15.0, max_paid_breaks_minutes=30.0)
    res = reconcile_agent_shift("Amos Burton", records, cfg)

    assert res.reclassified_lunch is True
    # 28 min break was allocated to lunch -> no lunch overage because 28m <= 30m cap!
    assert res.lunch_overage_sec == 0
    # Remaining 2 breaks: 12m (720s) and 14m (840s). Total = 26 mins, both <= 15m and sum <= 30m
    assert res.paid_tea_breaks_sec == 720 + 840
    assert res.break_overage_sec == 0


def test_overages_and_unproductive_leakage():
    base_t = datetime(2026, 9, 19, 14, 0)
    records = [
        # Lunch 38 mins (2280 sec) -> 8 mins overage (480 sec)
        AgentStateRecord("Lunch", "", "", base_t, 2280, base_t + timedelta(minutes=38)),
        # Break 22 mins (1320 sec) -> 7 mins overage (420 sec), 15 mins compliant
        AgentStateRecord("Break", "", "", base_t + timedelta(hours=1), 1320, base_t + timedelta(hours=1, minutes=22)),
        # Unscheduled break 12 mins (720 sec)
        AgentStateRecord("Break-Unscheduled", "", "", base_t + timedelta(hours=2), 720, base_t + timedelta(hours=2, minutes=12)),
        # Extended ACW 10 mins (600 sec)
        AgentStateRecord("Extended ACW", "CT5", "", base_t + timedelta(hours=3), 600, base_t + timedelta(hours=3, minutes=10)),
        # System Issues 20 mins (1200 sec)
        AgentStateRecord("System Issues", "", "", base_t + timedelta(hours=4), 1200, base_t + timedelta(hours=4, minutes=20)),
        # Unavailable 15 mins (900 sec)
        AgentStateRecord("Unavailable", "", "", base_t + timedelta(hours=5), 900, base_t + timedelta(hours=5, minutes=15)),
        # Productive time: 6 hours (21600 sec)
        AgentStateRecord("Available", "", "", base_t + timedelta(hours=6), 21600, base_t + timedelta(hours=12)),
    ]

    # Without credit system issues
    cfg_no_credit = ReconcilerConfig(credit_system_issues=False)
    res_no = reconcile_agent_shift("John Reese", records, cfg_no_credit)

    assert res_no.lunch_overage_sec == 480  # 8 mins
    assert res_no.break_overage_sec == 420  # 7 mins
    assert res_no.unscheduled_breaks_sec == 720  # 12 mins
    assert res_no.extended_acw_sec == 600  # 10 mins
    assert res_no.system_issues_sec == 1200  # 20 mins
    assert res_no.other_aux_sec == 900  # 15 mins

    total_unprod_expected = 480 + 420 + 720 + 600 + 1200 + 900
    assert res_no.total_unproductive_sec == total_unprod_expected

    # With credit system issues
    cfg_credit = ReconcilerConfig(credit_system_issues=True)
    res_credit = reconcile_agent_shift("John Reese", records, cfg_credit)

    # System issues deducted from unproductive leakage
    assert res_credit.total_unproductive_sec == total_unprod_expected - 1200
    # System issues added to total productive time
    assert res_credit.total_productive_sec == res_no.total_productive_sec + 1200
    assert res_credit.adherence_pct > res_no.adherence_pct


def test_guardrails_empty_and_zero_division():
    cfg = ReconcilerConfig(target_shift_hours=0.0)
    res = reconcile_agent_shift("Empty Agent", [], cfg)
    assert res.adherence_pct == 0.0
    assert res.total_presence_hours == 0.0
    assert res.records_count == 0

    kpis = compute_floor_kpis([])
    assert kpis["active_agents"] == 0
    assert kpis["floor_adherence_pct"] == 0.0


def test_sample_dataset_generation_and_processing():
    datasets = generate_sample_agents_dataset("2026-09-19")
    assert len(datasets) == 12

    zip_bytes = create_sample_zip_bytes("2026-09-19")
    assert len(zip_bytes) > 1000

    # Test processing ZIP bytes
    class MockUploadedFile:
        def __init__(self, name: str, data: bytes):
            self.name = name
            self.data = data
            self.buf = io.BytesIO(data)

        def read(self):
            return self.data

        def seek(self, pos):
            self.buf.seek(pos)

    mock_zip = MockUploadedFile("shifts_export.zip", zip_bytes)
    cfg = ReconcilerConfig()
    results = process_uploaded_files([mock_zip], cfg)
    assert len(results) == 12

    df_summary = summarize_results_to_dataframe(results)
    assert len(df_summary) == 12
    assert "Agent" in df_summary.columns
    assert "Adherence %" in df_summary.columns

    df_band = compute_shift_band_metrics(results)
    assert len(df_band) >= 3

    kpis = compute_floor_kpis(results)
    assert kpis["active_agents"] == 12
    assert kpis["avg_presence_hours"] > 0
    assert kpis["floor_adherence_pct"] > 0

    df_loss = compute_leakage_breakdown(results)
    assert len(df_loss) == 7
    assert df_loss["Floor Loss (Minutes)"].sum() > 0


def test_production_hours_tracker_formulas():
    zip_bytes = create_sample_zip_bytes("2026-09-19")
    
    class MockUploadedFile:
        def __init__(self, name: str, data: bytes):
            self.name = name
            self.data = data
            self.buf = io.BytesIO(data)
        def read(self): return self.data
        def seek(self, pos): self.buf.seek(pos)

    mock_zip = MockUploadedFile("shifts.zip", zip_bytes)
    cfg = ReconcilerConfig()
    results = process_uploaded_files([mock_zip], cfg)
    assert len(results) == 12

    # Case 1: Planned HC = 14, Actual HC = 12 (2 absent)
    from reconciler_engine import compute_production_hours_tracker, compute_deficit_decomposition, TRACKER_COLUMNS
    tracker_df = compute_production_hours_tracker(results, planned_hc=14, target_shift_h=8.0, shift_presence_target=8.5, target_date="2026-09-19")
    
    assert list(tracker_df.columns) == TRACKER_COLUMNS
    row = tracker_df.iloc[0]
    assert row["Date"] == "2026-09-19"
    assert row["Planned HC"] == 14
    assert row["Actual HC"] == 12
    assert row["Absence"] == 2
    assert round(row["Absence %"], 4) == round(2 / 14, 4)
    assert row["Scheduled Hours & Breaks"] == 14 * 8.5  # 119.0
    assert row["Scheduled Hours"] == 14 * 8.0           # 112.0
    assert row["Absence (Hours)"] == 2 * 8.0            # 16.0
    assert row["Surplus / Deficit"] == round(row["Actual (Hours)"] - 112.0, 2)
    assert row["Average Hrs Worked P/A"] == round(row["Actual (Hours)"] / 12, 2)
    assert row["Unproductive Aux"] >= 0
    assert row["Unscheduled Breaks"] >= 0
    assert row["System AUX"] >= 0

    # Deficit decomposition test
    decomp = compute_deficit_decomposition(tracker_df, results, target_shift_h=8.0)
    assert decomp["is_deficit"] is True
    assert decomp["absent_hc"] == 2
    assert decomp["absence_hours"] == 16.0
    assert decomp["absence_pct_of_deficit"] > 0
    assert decomp["in_shift_loss"] > 0


def test_production_hours_tracker_zero_guardrails():
    from reconciler_engine import compute_production_hours_tracker, compute_deficit_decomposition
    # Zero planned HC
    df_zero = compute_production_hours_tracker([], planned_hc=0)
    assert df_zero.iloc[0]["Absence %"] == 0.0
    assert df_zero.iloc[0]["Average Hrs Worked P/A"] == 0.0
    assert df_zero.iloc[0]["Scheduled Hours"] == 0.0
    assert df_zero.iloc[0]["Actual (Hours)"] == 0.0

    decomp = compute_deficit_decomposition(df_zero, [])
    assert decomp["total_shortfall"] == 0.0


def test_roster_planned_hc_extraction():
    from reconciler_engine import parse_roster_planned_hc
    # Create mock Excel roster file
    buf = io.BytesIO()
    df_roster = pd.DataFrame([
        {"Date": "2026-09-18", "Planned HC": 15},
        {"Date": "2026-09-19", "Planned HC": 16},
        {"Date": "2026-09-20", "Planned HC": 14},
    ])
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_roster.to_excel(writer, sheet_name="Production Hours", index=False)
    buf.seek(0)

    extracted = parse_roster_planned_hc(buf.getvalue(), target_date_str="2026-09-19")
    assert extracted == 16


def test_include_breaks_as_productive_toggle():
    dt_base = datetime(2026, 9, 19, 15, 0, 0)
    records = [
        AgentStateRecord("Available", "", "", dt_base, 14400, dt_base + timedelta(hours=4)),
        AgentStateRecord("Break", "", "", dt_base + timedelta(hours=4), 900, dt_base + timedelta(hours=4, minutes=15)),
        AgentStateRecord("Available", "", "", dt_base + timedelta(hours=4, minutes=15), 12600, dt_base + timedelta(hours=7, minutes=45)),
        AgentStateRecord("Break", "", "", dt_base + timedelta(hours=7, minutes=45), 900, dt_base + timedelta(hours=8)),
        AgentStateRecord("Logged Out", "", "", dt_base + timedelta(hours=8), 0, dt_base + timedelta(hours=8)),
    ]
    # Total available = 14400 + 12600 = 27000 sec = 7.5 hrs
    # Paid tea breaks = 900 + 900 = 1800 sec = 30 mins = 0.5 hrs

    # Toggle ON (default)
    cfg_on = ReconcilerConfig(target_shift_hours=8.0, include_breaks_as_productive=True)
    res_on = reconcile_agent_shift("Agent Breaks", records, cfg_on)
    assert res_on.total_productive_sec == 27000 + 1800  # 28800 sec = 8.0 hrs
    assert res_on.total_prod_hours == 8.0
    assert res_on.adherence_pct == 100.0

    # Toggle OFF
    cfg_off = ReconcilerConfig(target_shift_hours=8.0, include_breaks_as_productive=False)
    res_off = reconcile_agent_shift("Agent Breaks", records, cfg_off)
    assert res_off.total_productive_sec == 27000  # 7.5 hrs (breaks excluded from productive time)
    assert res_off.total_prod_hours == 7.5
    assert res_off.adherence_pct == round((27000 / 28800) * 100.0, 2)  # 93.75%


def test_planned_hc_cascading_kpis():
    zip_bytes = create_sample_zip_bytes("2026-09-19")

    class MockFile:
        def __init__(self, data: bytes):
            self.data = data
            self.buf = io.BytesIO(data)
        def read(self): return self.data
        def seek(self, pos): self.buf.seek(pos)

    results = process_uploaded_files([MockFile(zip_bytes)], ReconcilerConfig())
    assert len(results) == 12

    # Test with Planned HC = 15 (3 absent agents)
    kpis = compute_floor_kpis(results, planned_hc=15, target_shift_h=8.0)
    assert kpis["actual_hc"] == 12
    assert kpis["planned_hc"] == 15
    assert kpis["absent_hc"] == 3
    assert kpis["absence_loss_hours"] == 24.0  # 3 * 8.0

    tot_prod_hrs = round(sum(r.total_prod_hours for r in results), 2)
    expected_active_adh = round((tot_prod_hrs / (12 * 8.0)) * 100.0, 2)
    expected_cap_deliv = round((tot_prod_hrs / (15 * 8.0)) * 100.0, 2)
    assert kpis["active_adherence_pct"] == expected_active_adh
    assert kpis["capacity_delivery_pct"] == expected_cap_deliv
    assert kpis["total_floor_deficit_hours"] == round(24.0 + kpis["in_shift_loss_hours"], 2)


def test_deficit_decomposition_reconciliation_identity():
    from reconciler_engine import compute_production_hours_tracker, compute_deficit_decomposition
    zip_bytes = create_sample_zip_bytes("2026-09-19")

    class MockFile:
        def __init__(self, data: bytes):
            self.data = data
            self.buf = io.BytesIO(data)
        def read(self): return self.data
        def seek(self, pos): self.buf.seek(pos)

    results = process_uploaded_files([MockFile(zip_bytes)], ReconcilerConfig())
    tracker_df = compute_production_hours_tracker(results, planned_hc=14, target_shift_h=8.0, credit_system_issues=True)

    # Check credit_system_issues zeroes out System AUX in tracker table
    assert tracker_df.iloc[0]["System AUX"] == 0.0

    decomp = compute_deficit_decomposition(tracker_df, results, target_shift_h=8.0)
    assert decomp["is_deficit"] is True

    # Identity check:
    # Scheduled Hours - Actual Hours = Absence Loss + In-Shift Unproductive Loss - Active Overtime Surplus
    scheduled = decomp["scheduled_hours"]
    actual = decomp["actual_hours"]
    shortfall = scheduled - actual
    reconciled = decomp["absence_hours"] + decomp["in_shift_loss"] - decomp["active_overtime_surplus"]
    assert round(shortfall, 2) == round(reconciled, 2)


def test_cx1_billable_parsing_and_datetime():
    df_raw = generate_sample_cx1_billable_dataset()
    parsed = parse_cx1_billable_data(df_raw)

    assert not parsed.empty
    expected_cols = {
        "Department", "Agent", "start_dt", "end_dt", "dur_sec",
        "dur_hours", "Actual Activity", "Is_Billable", "Date"
    }
    assert expected_cols.issubset(set(parsed.columns))

    # Check department mapping
    depts = set(parsed["Department"].unique())
    assert {"HVC", "HGV", "BG"}.issubset(depts)

    # Check duration calculation
    first_row = parsed.iloc[0]
    expected_sec = (first_row["end_dt"] - first_row["start_dt"]).total_seconds()
    assert first_row["dur_sec"] == expected_sec
    assert first_row["dur_hours"] == expected_sec / 3600.0


def test_cx1_billable_states_classification():
    # Explicit list from specifications: all states are billable except Lunch, Break-Unscheduled, and Break Overruns
    all_billable_aux = [
        "InboundContact", "OutboundContact", "UnavailableHeldPartyAbandoned",
        "Available", "After Call Work", "UnavailableInboundPending",
        "OutboundPending", "Coaching/Call Monitors", "Special Projects",
        "Meeting", "Training", "QA Monitors", "InboundConsult",
        "OutboundConsult", "ConsultPending", "CallbackPending",
        "DRI-Follow-Up", "System Issues", "Extended ACW", "Unavailable", "Unknown", "Refused"
    ]

    for state in all_billable_aux:
        test_df = pd.DataFrame([{
            "Scheduling Unit": "HGV",
            "Agent": "Test Agent",
            "From (Date)": "Oct 01,2026",
            "From (Time)": "08:00:00",
            "To (Date)": "Oct 01,2026",
            "To (Time)": "08:30:00",
            "Actual Activity": state,
        }])
        parsed = parse_cx1_billable_data(test_df)
        assert bool(parsed["Is_Billable"].iloc[0]) is True, f"Expected {state} to be Billable"
        assert parsed["billable_hours"].iloc[0] == 0.5

    # Purely Non-Billable states: Lunch & Break-Unscheduled
    pure_non_billable = ["Lunch", "Break-Unscheduled"]
    for state in pure_non_billable:
        test_df = pd.DataFrame([{
            "Scheduling Unit": "HVC",
            "Agent": "Test Agent",
            "From (Date)": "Oct 01,2026",
            "From (Time)": "08:00:00",
            "To (Date)": "Oct 01,2026",
            "To (Time)": "08:30:00",
            "Actual Activity": state,
        }])
        parsed = parse_cx1_billable_data(test_df)
        assert bool(parsed["Is_Billable"].iloc[0]) is False, f"Expected {state} to be Non-Billable"
        assert parsed["non_billable_hours"].iloc[0] == 0.5


def test_two_tier_break_capping_and_shift_date():
    # Test case covering:
    # 1. 15-min per-instance cap (a 25m break gives 15m billable, 10m overrun)
    # 2. 30-min cumulative daily cap (two 15m breaks hit 30m, third break is 100% overrun)
    # 3. Overnight shift date normalization (an event at 02:00 AM belongs to previous shift date)
    # 4. Conservation: total logged = billable + non-billable
    data = [
        # Shift 1 (Oct 01):
        # Break 1: 20 mins -> 15m billable, 5m non-billable (instance cap)
        {"Scheduling Unit": "HGV", "Agent": "Xolani", "From (Date)": "Oct 01,2026", "From (Time)": "08:00:00", "To (Date)": "Oct 01,2026", "To (Time)": "08:20:00", "Actual Activity": "Break-Scheduled"},
        # Break 2: 20 mins -> 15m allowed by instance, but only 15m remains in daily cap (30m total) -> 15m billable, 5m non-billable
        {"Scheduling Unit": "HGV", "Agent": "Xolani", "From (Date)": "Oct 01,2026", "From (Time)": "11:00:00", "To (Date)": "Oct 01,2026", "To (Time)": "11:20:00", "Actual Activity": "Break-Scheduled"},
        # Lunch: 30 mins -> 0m billable, 30m non-billable
        {"Scheduling Unit": "HGV", "Agent": "Xolani", "From (Date)": "Oct 01,2026", "From (Time)": "13:00:00", "To (Date)": "Oct 01,2026", "To (Time)": "13:30:00", "Actual Activity": "Lunch"},
        # Break 3: 15 mins -> 0m billable (daily 30m cap exhausted), 15m non-billable
        {"Scheduling Unit": "HGV", "Agent": "Xolani", "From (Date)": "Oct 01,2026", "From (Time)": "15:00:00", "To (Date)": "Oct 01,2026", "To (Time)": "15:15:00", "Actual Activity": "Break-Scheduled"},
        # Work past midnight in SAST: 02:00 AM SAST on Oct 02 corresponds to 20:00:00 NY on Oct 01
        {"Scheduling Unit": "HGV", "Agent": "Xolani", "From (Date)": "Oct 01,2026", "From (Time)": "20:00:00", "To (Date)": "Oct 01,2026", "To (Time)": "21:00:00", "Actual Activity": "InboundContact"},
        # Next shift in SAST: 09:00 AM SAST on Oct 02 corresponds to 03:00:00 NY on Oct 02 -> belongs to Shift_Date 2026-10-02, fresh 30m daily break budget
        {"Scheduling Unit": "HGV", "Agent": "Xolani", "From (Date)": "Oct 02,2026", "From (Time)": "03:00:00", "To (Date)": "Oct 02,2026", "To (Time)": "03:15:00", "Actual Activity": "Break-Scheduled"},
    ]
    df_test = pd.DataFrame(data)
    parsed = parse_cx1_billable_data(df_test)

    # Shift Date check
    shift_dates = parsed["Shift_Date"].tolist()
    assert str(shift_dates[0]) == "2026-10-01"
    assert str(shift_dates[1]) == "2026-10-01"
    assert str(shift_dates[2]) == "2026-10-01"
    assert str(shift_dates[3]) == "2026-10-01"
    assert str(shift_dates[4]) == "2026-10-01"  # 02:00 AM SAST mapped to previous day
    assert str(shift_dates[5]) == "2026-10-02"  # 09:00 AM SAST on next day

    # Break 1: 20m -> 15m billable (0.25h), 5m non-billable (5/60h)
    r0 = parsed.iloc[0]
    assert round(r0["billable_hours"], 4) == round(15 / 60, 4)
    assert round(r0["non_billable_hours"], 4) == round(5 / 60, 4)

    # Break 2: 20m -> 15m billable (0.25h), 5m non-billable (5/60h)
    r1 = parsed.iloc[1]
    assert round(r1["billable_hours"], 4) == round(15 / 60, 4)
    assert round(r1["non_billable_hours"], 4) == round(5 / 60, 4)

    # Lunch: 30m -> 0m billable, 30m non-billable (0.5h)
    r2 = parsed.iloc[2]
    assert r2["billable_hours"] == 0.0
    assert round(r2["non_billable_hours"], 4) == round(30 / 60, 4)

    # Break 3: 15m -> 0m billable (cap exhausted), 15m non-billable
    r3 = parsed.iloc[3]
    assert r3["billable_hours"] == 0.0
    assert round(r3["non_billable_hours"], 4) == round(15 / 60, 4)

    # Next shift Break: 15m -> 15m billable (fresh day)
    r5 = parsed.iloc[5]
    assert round(r5["billable_hours"], 4) == round(15 / 60, 4)
    assert r5["non_billable_hours"] == 0.0

    # Total conservation check
    assert round(parsed["billable_hours"].sum() + parsed["non_billable_hours"].sum(), 4) == round(parsed["dur_hours"].sum(), 4)


def test_cx1_billable_periods_and_filtering():
    df_raw = generate_sample_cx1_billable_dataset()
    parsed = parse_cx1_billable_data(df_raw)
    periods = get_billable_periods(parsed)

    assert len(periods["dates"]) > 0
    assert len(periods["weeks"]) > 0
    assert len(periods["months"]) > 0
    assert "week_map" in periods
    assert "month_map" in periods

    # 1. Day Filter
    target_date = periods["dates"][0]
    day_filtered = filter_billable_dataframe(parsed, period_view="Day", period_val=target_date)
    assert not day_filtered.empty
    assert (day_filtered["Date"] == target_date).all()

    # 2. Department Filter
    hvc_filtered = filter_billable_dataframe(parsed, period_view="Day", period_val=target_date, department="HVC")
    assert not hvc_filtered.empty
    assert (hvc_filtered["Department"] == "HVC").all()



def test_cx1_billable_kpis_calculation():
    df_raw = generate_sample_cx1_billable_dataset()
    parsed = parse_cx1_billable_data(df_raw)
    kpis = compute_billable_kpis(parsed)

    assert kpis["total_logged_hours"] > 0
    assert kpis["total_billable_hours"] > 0
    assert kpis["total_non_billable_hours"] > 0
    assert round(kpis["total_billable_hours"] + kpis["total_non_billable_hours"], 2) == round(kpis["total_logged_hours"], 2)
    assert 0 <= kpis["billable_utilization_pct"] <= 100

    # Empty protection
    empty_kpis = compute_billable_kpis(pd.DataFrame())
    assert empty_kpis["total_logged_hours"] == 0.0
    assert empty_kpis["billable_utilization_pct"] == 0.0


def test_cx1_billable_department_summary():
    df_raw = generate_sample_cx1_billable_dataset()
    parsed = parse_cx1_billable_data(df_raw)
    summary = compute_department_billable_summary(parsed)

    assert not summary.empty
    depts = summary["Department"].tolist()
    assert "TOTAL" in depts
    assert "HVC" in depts
    assert "HGV" in depts
    assert "BG" in depts

    expected_cols = {
        "Department", "Active Agents", "Total Logged (h)", "Billable (h)",
        "Non-Billable (h)", "Lunch (h)", "Break Overages (h)", "Unsch Breaks (h)", "Billable %"
    }
    assert expected_cols.issubset(set(summary.columns))

    total_row = summary[summary["Department"] == "TOTAL"].iloc[0]
    dept_rows = summary[summary["Department"] != "TOTAL"]
    assert round(float(dept_rows["Total Logged (h)"].sum()), 2) == round(float(total_row["Total Logged (h)"]), 2)
    assert round(float(dept_rows["Non-Billable (h)"].sum()), 2) == round(float(total_row["Non-Billable (h)"]), 2)


def test_cx1_billable_agent_grid():
    df_raw = generate_sample_cx1_billable_dataset()
    parsed = parse_cx1_billable_data(df_raw)
    grid = compute_agent_billable_grid(parsed)

    assert not grid.empty
    cols = set(grid.columns)
    expected_cols = {
        "Agent", "Department", "Shift Band", "Login", "Logout", "Lateness (m)",
        "Total Logged (h)", "Billable (h)",
        "System Issues (h)", "Extended ACW (h)", "Non-Billable (h)",
        "Lunch (h)", "Break Overage (h)", "Unsch Break (h)", "Billable %"
    }
    assert expected_cols.issubset(cols)
    assert "Xolani Mdakane" in grid["Agent"].values


def test_cx1_billable_dual_boundary_shift_detection_and_lateness():
    # Late login scenario: Shift scheduled at 15:00:00 (3:00 PM - 11:30 PM SAST)
    # 15:15 SAST corresponds to 09:15 NY time (CSV input)
    # 23:35 SAST corresponds to 17:35 NY time (CSV input)
    test_df = pd.DataFrame([
        {
            "Scheduling Unit": "HGV",
            "Agent": "Test Late Agent",
            "From (Date)": "Oct 01,2026",
            "From (Time)": "09:15:00",
            "To (Date)": "Oct 01,2026",
            "To (Time)": "09:45:00",
            "Actual Activity": "InboundContact",
        },
        {
            "Scheduling Unit": "HGV",
            "Agent": "Test Late Agent",
            "From (Date)": "Oct 01,2026",
            "From (Time)": "09:45:00",
            "To (Date)": "Oct 01,2026",
            "To (Time)": "17:35:00",
            "Actual Activity": "Available",
        },
    ])
    parsed = parse_cx1_billable_data(test_df)
    assert "Matched_Band" in parsed.columns
    assert "Lateness_m" in parsed.columns
    assert parsed["Matched_Band"].iloc[0] in {"3:00 PM (8.5h)", "3:00 PM - 11:30 PM"}
    assert parsed["Lateness_m"].iloc[0] == 15.0

    grid = compute_agent_billable_grid(parsed)
    assert not grid.empty
    agent_row = grid[grid["Agent"] == "Test Late Agent"].iloc[0]
    assert agent_row["Shift Band"] in {"3:00 PM (8.5h)", "3:00 PM - 11:30 PM"}
    assert agent_row["Login"] == "15:15"
    assert agent_row["Logout"] == "23:35"
    assert agent_row["Lateness (m)"] == 15.0


def test_cx1_billable_zip_ingestion():
    zip_bytes = create_sample_cx1_billable_zip_bytes()
    assert len(zip_bytes) > 0

    parsed = parse_cx1_billable_data(zip_bytes, filename="CX1_Agent_Exports_Sample.zip")
    assert not parsed.empty
    assert parsed["Agent"].nunique() == 12
    assert {"HVC", "HGV", "BG"}.issubset(set(parsed["Department"].unique()))



def test_compute_classified_leakage_table():
    zip_bytes = create_sample_zip_bytes("2026-09-19")
    class MockUploadedFile:
        def __init__(self, name: str, data: bytes):
            self.name = name
            self.data = data
            self.buf = io.BytesIO(data)
        def read(self):
            return self.data
        def seek(self, pos):
            self.buf.seek(pos)

    mock_zip = MockUploadedFile("shifts_export.zip", zip_bytes)
    results = process_uploaded_files([mock_zip], ReconcilerConfig())
    df_classified = compute_classified_leakage_table(results, credit_system_issues=False)

    assert not df_classified.empty
    assert len(df_classified) == 7
    assert list(df_classified.columns) == [
        "Leakage Category",
        "Tracker Mapping",
        "Floor Loss (Hours)",
        "Floor Loss (Minutes)",
        "% of In-Shift Loss",
        "Classification Criteria & Monitored States",
    ]
    # Verify Unproductive Aux contains Extended ACW and Other Aux
    aux_rows = df_classified[df_classified["Tracker Mapping"] == "Unproductive Aux"]
    assert set(aux_rows["Leakage Category"]) == {"Extended ACW", "Other Aux / Refused"}

    # Verify Lateness row
    late_rows = df_classified[df_classified["Leakage Category"] == "Lateness"]
    assert len(late_rows) == 1
    assert late_rows.iloc[0]["Tracker Mapping"] == "Lateness (Hours)"

    # Verify when credit_system_issues is True, system issues mapped properly
    df_credited = compute_classified_leakage_table(results, credit_system_issues=True)
    sys_row = df_credited[df_credited["Leakage Category"] == "System Issues"].iloc[0]
    assert sys_row["Floor Loss (Hours)"] == 0.0
    assert "Credited to Productive" in sys_row["Tracker Mapping"]


def test_strict_shift_clamping_and_lateness():
    from reconciler_engine import (
        snap_to_nominal_shift_start,
        parse_cx1_csv,
        MASTER_COLUMNS,
        TRACKER_COLUMNS,
        compute_production_hours_tracker,
    )

    # 1. Test nominal shift snapping
    d1 = datetime(2026, 9, 19, 15, 12, 0)
    assert snap_to_nominal_shift_start(d1) == datetime(2026, 9, 19, 15, 0, 0)

    d2 = datetime(2026, 9, 19, 16, 15, 0)
    assert snap_to_nominal_shift_start(d2) == datetime(2026, 9, 19, 15, 0, 0)

    d3 = datetime(2026, 9, 19, 16, 45, 0)
    assert snap_to_nominal_shift_start(d3) == datetime(2026, 9, 19, 16, 30, 0)

    d4 = datetime(2026, 9, 19, 17, 45, 0)
    assert snap_to_nominal_shift_start(d4) == datetime(2026, 9, 19, 17, 30, 0)

    d5 = datetime(2026, 9, 19, 18, 55, 0)
    assert snap_to_nominal_shift_start(d5) == datetime(2026, 9, 19, 19, 0, 0)

    d6 = datetime(2026, 9, 19, 20, 5, 0)
    assert snap_to_nominal_shift_start(d6) == datetime(2026, 9, 19, 20, 0, 0)

    d7 = datetime(2026, 9, 19, 23, 10, 0)
    assert snap_to_nominal_shift_start(d7) == datetime(2026, 9, 19, 23, 30, 0)

    d8 = datetime(2026, 9, 20, 0, 15, 0)  # Overnight post-midnight
    assert snap_to_nominal_shift_start(d8) == datetime(2026, 9, 19, 23, 30, 0)

    # 2. Test parse_cx1_csv with strict clamping
    # Nominal shift: 15:00:00 to 23:30:00 (8.5h window)
    # Agent logs in late at 15:20 (20 mins late)
    # Agent takes compliant lunch (30m) and 2 breaks (15m each)
    # Agent works until 23:50 (20 mins post-shift overlap)
    csv_data = """State,Start Date,Start Time,End Date,End Time,Duration
Available,2026-09-19,15:20:00,2026-09-19,17:20:00,02:00:00
Break,2026-09-19,17:20:00,2026-09-19,17:35:00,00:15:00
Available,2026-09-19,17:35:00,2026-09-19,19:00:00,01:25:00
Lunch,2026-09-19,19:00:00,2026-09-19,19:30:00,00:30:00
Available,2026-09-19,19:30:00,2026-09-19,21:00:00,01:30:00
Break,2026-09-19,21:00:00,2026-09-19,21:15:00,00:15:00
Inbound Contact,2026-09-19,21:15:00,2026-09-19,23:50:00,02:35:00
Logged Out,2026-09-19,23:50:00,2026-09-19,23:50:00,00:00:00
"""
    result = parse_cx1_csv(io.StringIO(csv_data), agent_name="Late Agent")

    # Shift start snapped to 15:00, end to 23:30
    assert result.sched_start == datetime(2026, 9, 19, 15, 0, 0)
    assert result.sched_end == datetime(2026, 9, 19, 23, 30, 0)
    assert result.shift_band == "Afternoon"

    # Lateness = 20 mins = 1200 sec
    assert result.lateness_sec == 1200
    assert result.lateness_mins == 20.0
    assert result.lateness_hours == round(20 / 60, 2)

    # Discarded post-shift overlap: 23:30 to 23:50 = 20 mins = 1200 sec
    assert result.discarded_post_shift_sec == 1200
    assert result.discarded_post_shift_mins == 20.0

    # Lateness is tracked as unproductive loss
    assert result.total_unproductive_sec >= 1200
    assert result.total_unproductive_mins >= 20.0

    # In-schedule productive time:
    # 15:20-17:20 (2h) + 17:20-17:35 break (15m) + 17:35-19:00 (1h25m) + 19:30-21:00 (1h30m) + 21:00-21:15 break (15m) + 21:15-23:30 (clamped 2h15m)
    # Total productive = 2h + 15m + 1h25m + 1h30m + 15m + 2h15m = 7h40m = 7.67h
    # Adherence = 7.67 / 8.0 = ~95.83%, capped at 100.0%
    assert result.adherence_pct <= 100.0
    assert result.adherence_pct == round((result.total_productive_sec / 28800) * 100.0, 2)

    # 3. Test Master columns and Tracker columns include Lateness
    assert "Lateness (m)" in MASTER_COLUMNS
    assert MASTER_COLUMNS.index("Lateness (m)") == MASTER_COLUMNS.index("Ext ACW (m)") + 1

    assert "Lateness (Hours)" in TRACKER_COLUMNS
    # Column L is index 11
    assert TRACKER_COLUMNS.index("Lateness (Hours)") == 11

    # Test tracker computation
    t_df = compute_production_hours_tracker([result], planned_hc=1, target_shift_h=8.0)
    assert t_df.iloc[0]["Lateness (Hours)"] == round(20 / 60, 2)


def test_saturday_shift_dual_boundary_candidate_bands():
    """
    Tests evaluation of all 4 supported Saturday 8.5-hour scheduled bands:
    1. 3:00 PM - 11:30 PM (15:00:00 to 23:30:00, same day)
    2. 4:00 PM - 12:30 AM (16:00:00 to 00:30:00, next day)
    3. 4:30 PM - 01:00 AM (16:30:00 to 01:00:00, next day)
    4. 5:30 PM - 02:00 AM (17:30:00 to 02:00:00, next day)
    """
    from reconciler_engine import (
        SATURDAY_SHIFT_BANDS,
        resolve_dual_boundary_shift_band,
        extract_shift_boundary_timestamps,
        AgentStateRecord,
    )

    # 1. Band 1: 3:00 PM - 11:30 PM
    login1 = datetime(2026, 9, 19, 14, 58, 0)
    logout1 = datetime(2026, 9, 19, 23, 32, 0)
    band1, start1, end1, err1 = resolve_dual_boundary_shift_band(login1, logout1)
    assert band1["name"] == "3:00 PM - 11:30 PM"
    assert start1 == datetime(2026, 9, 19, 15, 0, 0)
    assert end1 == datetime(2026, 9, 19, 23, 30, 0)
    assert err1 == 120 + 120  # 2m login + 2m logout = 240s

    # 2. Band 2: 4:00 PM - 12:30 AM (next day)
    login2 = datetime(2026, 9, 19, 16, 5, 0)
    logout2 = datetime(2026, 9, 20, 0, 31, 0)
    band2, start2, end2, err2 = resolve_dual_boundary_shift_band(login2, logout2)
    assert band2["name"] == "4:00 PM - 12:30 AM"
    assert start2 == datetime(2026, 9, 19, 16, 0, 0)
    assert end2 == datetime(2026, 9, 20, 0, 30, 0)
    assert err2 == 300 + 60  # 5m login + 1m logout = 360s

    # 3. Band 3: 4:30 PM - 01:00 AM (next day) - Prompt exact example
    login3 = datetime(2026, 9, 19, 16, 28, 0)
    logout3 = datetime(2026, 9, 20, 1, 0, 0)
    band3, start3, end3, err3 = resolve_dual_boundary_shift_band(login3, logout3)
    assert band3["name"] == "4:30 PM - 01:00 AM"
    assert start3 == datetime(2026, 9, 19, 16, 30, 0)
    assert end3 == datetime(2026, 9, 20, 1, 0, 0)
    assert err3 == 120 + 0  # 2m login + 0m logout = 120s

    # 4. Band 4: 5:30 PM - 02:00 AM (next day)
    login4 = datetime(2026, 9, 19, 17, 28, 0)
    logout4 = datetime(2026, 9, 20, 2, 5, 0)
    band4, start4, end4, err4 = resolve_dual_boundary_shift_band(login4, logout4)
    assert band4["name"] == "5:30 PM - 02:00 AM"
    assert start4 == datetime(2026, 9, 19, 17, 30, 0)
    assert end4 == datetime(2026, 9, 20, 2, 0, 0)
    assert err4 == 120 + 300  # 2m login + 5m logout = 420s


def test_parse_cx1_csv_dual_boundary_prompt_example():
    """
    Tests exact user specification in Section 2 & 3:
    - Actual login: 16:28 (via STATE == 'Logged In')
    - Actual logout: 01:00 (last active state + duration)
    - Matched Band: 4:30 PM - 01:00 AM
    - Lateness: 0.0m (login <= sched_start 16:30)
    - Master Grid display: Shift: 4:30 PM - 01:00 AM | Login: 16:28 | Logout: 01:00 | Lateness: 0.0m
    """
    from reconciler_engine import parse_cx1_csv, summarize_results_to_dataframe, compute_leakage_breakdown

    csv_data = """State,Start Date,Start Time,End Date,End Time,Duration
Logged In,2026-09-19,16:28:00,2026-09-19,16:28:00,00:00:00
Available,2026-09-19,16:28:00,2026-09-19,18:30:00,02:02:00
Break,2026-09-19,18:30:00,2026-09-19,18:45:00,00:15:00
Inbound Contact,2026-09-19,18:45:00,2026-09-19,20:30:00,01:45:00
Lunch,2026-09-19,20:30:00,2026-09-19,21:00:00,00:30:00
Available,2026-09-19,21:00:00,2026-09-19,22:30:00,01:30:00
Break,2026-09-19,22:30:00,2026-09-19,22:45:00,00:15:00
Inbound Contact,2026-09-19,22:45:00,2026-09-20,01:00:00,02:15:00
Logged Out,2026-09-20,01:00:00,2026-09-20,01:00:00,00:00:00
"""
    result = parse_cx1_csv(io.StringIO(csv_data), agent_name="Elena Vance")

    # 1. Dual-boundary timestamps extracted correctly
    assert result.actual_login == datetime(2026, 9, 19, 16, 28, 0)
    assert result.actual_logout == datetime(2026, 9, 20, 1, 0, 0)

    # 2. Candidate band selected: 4:30 PM - 01:00 AM
    assert result.matched_band == "4:30 PM - 01:00 AM"
    assert result.sched_start == datetime(2026, 9, 19, 16, 30, 0)
    assert result.sched_end == datetime(2026, 9, 20, 1, 0, 0)

    # 3. Lateness: 16:28 <= 16:30 -> 0 mins (0.0m)
    assert result.lateness_sec == 0
    assert result.lateness_mins == 0.0

    # 4. Zero-credit hard cutoff: 0 post-shift discarded
    assert result.discarded_post_shift_sec == 0
    assert result.discarded_post_shift_mins == 0.0

    # 5. UI Presentation string format
    expected_display = "Shift: 4:30 PM - 01:00 AM | Login: 16:28 | Logout: 01:00 | Lateness: 0.0m"
    assert result.matched_band_display == expected_display

    # 6. Master Grid representation
    df_grid = summarize_results_to_dataframe([result])
    assert "Matched Band" in df_grid.columns
    assert df_grid.iloc[0]["Matched Band"] == expected_display
    assert df_grid.iloc[0]["Lateness (m)"] == 0.0

    # 7. Pareto chart reflection
    df_pareto = compute_leakage_breakdown([result])
    late_row = df_pareto[df_pareto["Category"] == "Lateness"]
    assert not late_row.empty
    assert late_row.iloc[0]["Floor Loss (Minutes)"] == 0.0


def test_dual_boundary_early_login_zero_lateness():
    """
    Tests that when an agent logs in before or at sched_start_dt:
    - lateness_mins is 0.0
    - No lateness penalty is added
    """
    from reconciler_engine import parse_cx1_csv

    # Agent scheduled 5:30 PM - 02:00 AM logs in early at 17:25 (5 mins before 17:30)
    # and logs out at 02:02 (2 mins after 02:00)
    csv_data = """State,Start Date,Start Time,End Date,End Time,Duration
Logged In,2026-09-19,17:25:00,2026-09-19,17:25:00,00:00:00
Available,2026-09-19,17:25:00,2026-09-20,02:02:00,08:37:00
Logged Out,2026-09-20,02:02:00,2026-09-20,02:02:00,00:00:00
"""
    result = parse_cx1_csv(io.StringIO(csv_data), agent_name="Early Agent")

    assert result.matched_band == "5:30 PM - 02:00 AM"
    assert result.actual_login == datetime(2026, 9, 19, 17, 25, 0)
    assert result.actual_logout == datetime(2026, 9, 20, 2, 2, 0)
    assert result.lateness_sec == 0
    assert result.lateness_mins == 0.0

    # 2 mins post-shift discarded (02:00 to 02:02)
    assert result.discarded_post_shift_sec == 120

    # String format
    assert result.matched_band_display == "Shift: 5:30 PM - 02:00 AM | Login: 17:25 | Logout: 02:02 | Lateness: 0.0m"


def test_dual_boundary_fallback_to_active_state_when_no_logged_in_event():
    """
    Tests that when STATE == 'Logged In' is not explicitly in the export,
    actual_login_dt falls back to the first active state (e.g., Available).
    """
    from reconciler_engine import parse_cx1_csv

    csv_data = """State,Start Date,Start Time,End Date,End Time,Duration
Available,2026-09-19,16:02:00,2026-09-20,00:30:00,08:28:00
Logged Out,2026-09-20,00:30:00,2026-09-20,00:30:00,00:00:00
"""
    result = parse_cx1_csv(io.StringIO(csv_data), agent_name="No Login Row Agent")

    assert result.actual_login == datetime(2026, 9, 19, 16, 2, 0)
    assert result.actual_logout == datetime(2026, 9, 20, 0, 30, 0)
    assert result.matched_band == "4:00 PM - 12:30 AM"
    assert result.lateness_mins == 2.0
    assert result.matched_band_display == "Shift: 4:00 PM - 12:30 AM | Login: 16:02 | Logout: 00:30 | Lateness: 2.0m"


def test_zero_credit_hard_cutoff_cannot_offset_arrival_lateness():
    """
    Tests that post-shift activity occurring after sched_end_dt receives 0.00 credit
    and cannot offset arrival lateness.
    """
    from reconciler_engine import parse_cx1_csv

    # Agent is 15 mins late (15:15 instead of 15:00)
    # Agent tries to make up for it by working 45 mins past shift end (until 00:15)
    csv_data = """State,Start Date,Start Time,End Date,End Time,Duration
Logged In,2026-09-19,15:15:00,2026-09-19,15:15:00,00:00:00
Available,2026-09-19,15:15:00,2026-09-20,00:15:00,09:00:00
Logged Out,2026-09-20,00:15:00,2026-09-20,00:15:00,00:00:00
"""
    result = parse_cx1_csv(io.StringIO(csv_data), agent_name="Overtime Compensator")

    # Shift: 3:00 PM - 11:30 PM (sched_end is 23:30:00)
    assert result.matched_band == "3:00 PM - 11:30 PM"
    assert result.sched_start == datetime(2026, 9, 19, 15, 0, 0)
    assert result.sched_end == datetime(2026, 9, 19, 23, 30, 0)

    # Lateness is strictly 15 mins (900 sec)
    assert result.lateness_sec == 900
    assert result.lateness_mins == 15.0

    # 45 mins post-shift overlap (23:30 to 00:15 = 2700s) receives 0.00 credit and is discarded
    assert result.discarded_post_shift_sec == 2700
    assert result.discarded_post_shift_mins == 45.0

    # Credited productive time is capped strictly at 15:15 to 23:30 (8 hours 15 mins = 29700s)
    # Post-shift 45 mins did NOT get added to productive time
    assert result.total_productive_sec == 29700
    # Lateness of 15 mins is kept as unrecoverable loss
    assert result.total_unproductive_sec >= 900


def test_resolve_saturday_shift_function():
    """
    Directly tests SATURDAY_SHIFTS definitions and resolve_saturday_shift return signature:
    (sched_start, sched_end, band_name, lateness_mins, overlap_mins), including US overnight shifts.
    """
    from reconciler_engine import SATURDAY_SHIFTS, DEPARTMENT_SHIFT_CONFIGS, resolve_saturday_shift

    assert len(SATURDAY_SHIFTS) == 7
    band_names = [b["name"] for b in SATURDAY_SHIFTS]
    assert band_names == [
        "3:00 PM - 11:30 PM",
        "4:00 PM - 12:30 AM",
        "4:30 PM - 01:00 AM",
        "5:30 PM - 02:00 AM",
        "6:00 PM - 02:30 AM",
        "6:30 PM - 03:00 AM",
        "7:30 PM - 04:00 AM",
    ]
    assert "HVC" in DEPARTMENT_SHIFT_CONFIGS
    assert "HVC Club" in DEPARTMENT_SHIFT_CONFIGS
    assert "default" in DEPARTMENT_SHIFT_CONFIGS

    # Test exact 4:30 PM - 01:00 AM scenario
    login_dt = datetime(2026, 9, 19, 16, 28, 0)
    logout_dt = datetime(2026, 9, 20, 1, 2, 0)
    start, end, band, lateness, overlap = resolve_saturday_shift(login_dt, logout_dt)

    assert band == "4:30 PM - 01:00 AM"
    assert start == datetime(2026, 9, 19, 16, 30, 0)
    assert end == datetime(2026, 9, 20, 1, 0, 0)
    assert lateness == 0.0  # 16:28 is before 16:30 -> no lateness!
    assert overlap == 2.0   # 01:02 is 2 mins after 01:00

    # Test US overnight 6:00 PM - 02:30 AM band
    login_6pm = datetime(2026, 9, 19, 18, 5, 0)
    logout_230am = datetime(2026, 9, 20, 2, 30, 0)
    start_6, end_6, band_6, late_6, over_6 = resolve_saturday_shift(login_6pm, logout_230am)
    assert band_6 == "6:00 PM - 02:30 AM"
    assert start_6 == datetime(2026, 9, 19, 18, 0, 0)
    assert end_6 == datetime(2026, 9, 20, 2, 30, 0)
    assert late_6 == 5.0
    assert over_6 == 0.0

    # Test US overnight 6:30 PM - 03:00 AM band
    login_630pm = datetime(2026, 9, 19, 18, 29, 0)
    logout_3am = datetime(2026, 9, 20, 3, 5, 0)
    start_630, end_630, band_630, late_630, over_630 = resolve_saturday_shift(login_630pm, logout_3am)
    assert band_630 == "6:30 PM - 03:00 AM"
    assert start_630 == datetime(2026, 9, 19, 18, 30, 0)
    assert end_630 == datetime(2026, 9, 20, 3, 0, 0)
    assert late_630 == 0.0
    assert over_630 == 5.0

    # Test US overnight 7:30 PM - 04:00 AM band
    login_730pm = datetime(2026, 9, 19, 19, 33, 0)
    logout_4am = datetime(2026, 9, 20, 4, 1, 0)
    start_730, end_730, band_730, late_730, over_730 = resolve_saturday_shift(login_730pm, logout_4am)
    assert band_730 == "7:30 PM - 04:00 AM"
    assert start_730 == datetime(2026, 9, 19, 19, 30, 0)
    assert end_730 == datetime(2026, 9, 20, 4, 0, 0)
    assert late_730 == 3.0
    assert over_730 == 1.0


def test_agents_brenda_timothy_kim_shift_snapping():
    """
    Tests that Brenda Hlophe, Timothy Dimu, and Kim Motloung (working 16:30 - 01:00 shifts)
    are accurately resolved to '4:30 PM - 01:00 AM' rather than falsely snapped to 4:00 PM or 5:00 PM,
    preventing 20+ minutes of false lateness.
    """
    from reconciler_engine import resolve_saturday_shift, parse_cx1_csv

    # Brenda Hlophe: logs in at 16:28, logs out at 01:00
    brenda_login = datetime(2026, 9, 19, 16, 28, 0)
    brenda_logout = datetime(2026, 9, 20, 1, 0, 0)
    start, end, band, lateness, overlap = resolve_saturday_shift(brenda_login, brenda_logout)
    assert band == "4:30 PM - 01:00 AM"
    assert lateness == 0.0

    # Timothy Dimu: logs in at 16:30, logs out at 01:03
    timothy_login = datetime(2026, 9, 19, 16, 30, 0)
    timothy_logout = datetime(2026, 9, 20, 1, 3, 0)
    start, end, band, lateness, overlap = resolve_saturday_shift(timothy_login, timothy_logout)
    assert band == "4:30 PM - 01:00 AM"
    assert lateness == 0.0

    # Kim Motloung: logs in at 16:32 (genuine 2m lateness, NOT 32m false lateness from 16:00), logs out at 00:58
    kim_login = datetime(2026, 9, 19, 16, 32, 0)
    kim_logout = datetime(2026, 9, 20, 0, 58, 0)
    start, end, band, lateness, overlap = resolve_saturday_shift(kim_login, kim_logout)
    assert band == "4:30 PM - 01:00 AM"
    assert lateness == 2.0  # Only 2 mins lateness, not 32 mins!

    # Verify through parse_cx1_csv pipeline for Kim Motloung
    kim_csv = """State,Start Date,Start Time,End Date,End Time,Duration
Logged In,2026-09-19,16:32:00,2026-09-19,16:32:00,00:00:00
Available,2026-09-19,16:32:00,2026-09-20,00:58:00,08:26:00
Logged Out,2026-09-20,00:58:00,2026-09-20,00:58:00,00:00:00
"""
    result = parse_cx1_csv(io.StringIO(kim_csv), agent_name="Kim Motloung")
    assert result.matched_band == "4:30 PM - 01:00 AM"
    assert result.lateness_mins == 2.0
    assert result.lateness_sec == 120


def test_billable_timezone_conversion_toggle():
    from reconciler_engine import parse_single_billable_csv

    csv_data = """Scheduling Unit,Agent,From (Date),From (Time),To (Date),To (Time),Actual Activity
HGV,Xolani Mdakane,"Oct 01, 2026",08:00:00,"Oct 01, 2026",08:30:00,Available
"""
    # 1. With convert_tz_to_sast=True (NY EDT -> SAST is +6h: 08:00 -> 14:00)
    df_sast = parse_single_billable_csv(csv_data.encode("utf-8"), convert_tz_to_sast=True)
    assert not df_sast.empty
    assert df_sast["start_dt"].iloc[0].hour == 14
    assert df_sast["From (Time)"].iloc[0] == "14:00:00"
    assert "SAST" in df_sast["Timezone"].iloc[0]

    # 2. With convert_tz_to_sast=False (stays 08:00:00)
    df_ny = parse_single_billable_csv(csv_data.encode("utf-8"), convert_tz_to_sast=False)
    assert not df_ny.empty
    assert df_ny["start_dt"].iloc[0].hour == 8
    assert df_ny["From (Time)"].iloc[0] == "08:00:00"
    assert "New_York" in df_ny["Timezone"].iloc[0]


def test_billable_column_fallback_parsing():
    from reconciler_engine import parse_single_billable_csv

    # Alternate column names: "Date", "Start Time", "Duration"
    alt_csv = """Department,Agent,Date,Start Time,Duration,Actual Activity
BG,Camina Drummer,2026-10-01,10:00:00,01:30:00,Available
"""
    df = parse_single_billable_csv(alt_csv.encode("utf-8"), convert_tz_to_sast=False)
    assert not df.empty
    assert df["Agent"].iloc[0] == "Camina Drummer"
    assert df["start_dt"].iloc[0].hour == 10
    assert df["end_dt"].iloc[0].hour == 11
    assert df["end_dt"].iloc[0].minute == 30
    assert df["dur_hours"].iloc[0] == 1.5


def test_operational_tracker_timezone_toggle():
    from reconciler_engine import parse_cx1_csv, ReconcilerConfig

    shift_csv = """State,Start Date,Start Time,End Date,End Time,Duration
Logged In,2026-09-19,10:30:00,2026-09-19,10:30:00,00:00:00
Available,2026-09-19,10:30:00,2026-09-19,19:00:00,08:30:00
Logged Out,2026-09-19,19:00:00,2026-09-19,19:00:00,00:00:00
"""
    cfg_sast = ReconcilerConfig(convert_tz_to_sast=True)
    res_sast = parse_cx1_csv(io.StringIO(shift_csv), agent_name="Sarah Connor", config=cfg_sast)
    # 10:30 EDT + 6h = 16:30 SAST
    assert res_sast.actual_login.hour == 16
    assert res_sast.actual_login.minute == 30

    cfg_ny = ReconcilerConfig(convert_tz_to_sast=False)
    res_ny = parse_cx1_csv(io.StringIO(shift_csv), agent_name="Sarah Connor", config=cfg_ny)
    # Stays 10:30
    assert res_ny.actual_login.hour == 10
    assert res_ny.actual_login.minute == 30


def test_weighted_90_10_shift_detection_clinto_cisane():
    from reconciler_engine import resolve_billable_shift

    # Clinto Cisane scenario:
    # Scheduled for 4:30 PM (8.5h) -> 16:30 to 01:00 AM
    # Logs in at 16:32 (2m late), works overtime until 03:05 AM (logout 2h5m after nominal end)
    login_dt = datetime(2026, 10, 1, 16, 32, 0)
    logout_dt = datetime(2026, 10, 2, 3, 5, 0)

    sched_start, sched_end, band_name, lateness, overlap = resolve_billable_shift(
        login_dt, logout_dt, department="HVC-IB-Vendor"
    )

    # 90/10 weighting correctly anchors to 4:30 PM (8.5h), avoiding false snapping to 6:30 PM!
    assert "4:30 PM (8.5h)" in band_name
    assert lateness == 2.0  # Exactly 2 minutes late!
    assert sched_start == datetime(2026, 10, 1, 16, 30, 0)
    assert sched_end == datetime(2026, 10, 2, 1, 0, 0)  # 16:30 + 8.5h = 01:00 AM


def test_bg_club_variable_durations():
    from reconciler_engine import resolve_billable_shift

    # 1. BG Club 8:00 AM (9.0h) shift
    login_8am = datetime(2026, 10, 1, 8, 5, 0)
    logout_8am = datetime(2026, 10, 1, 17, 2, 0)
    s_start, s_end, b_name, late_m, _ = resolve_billable_shift(
        login_8am, logout_8am, department="BG Club"
    )
    assert "8:00 AM (9.0h)" in b_name
    assert late_m == 5.0
    assert s_end == datetime(2026, 10, 1, 17, 0, 0)  # 8:00 + 9.0h = 17:00

    # 2. BG Club 12:00 PM (8.0h) shift
    login_12pm = datetime(2026, 10, 1, 11, 58, 0)
    logout_12pm = datetime(2026, 10, 1, 20, 1, 0)
    s_start2, s_end2, b_name2, late_m2, _ = resolve_billable_shift(
        login_12pm, logout_12pm, department="BG Club"
    )
    assert "12:00 PM (8.0h)" in b_name2
    assert late_m2 == 0.0
    assert s_end2 == datetime(2026, 10, 1, 20, 0, 0)  # 12:00 + 8.0h = 20:00


def test_department_shift_configs_structure():
    from reconciler_engine import DEPARTMENT_SHIFT_CONFIGS

    assert "HVC-IB-Vendor" in DEPARTMENT_SHIFT_CONFIGS
    assert "BG-IB- Vendor" in DEPARTMENT_SHIFT_CONFIGS
    assert "HGV-IB-Vendor" in DEPARTMENT_SHIFT_CONFIGS
    assert "DEFAULT" in DEPARTMENT_SHIFT_CONFIGS

    # Check HVC-IB-Vendor has 5 bands and duration_h is 8.5
    hvc_bands = DEPARTMENT_SHIFT_CONFIGS["HVC-IB-Vendor"]
    assert len(hvc_bands) == 5
    for b in hvc_bands:
        assert b["duration_h"] == 8.5

    # Check BG-IB- Vendor has 3 bands with 8:00 AM (9.0h), 12:00 PM (8.0h), and 8:30 PM (8.5h)
    bg_bands = DEPARTMENT_SHIFT_CONFIGS["BG-IB- Vendor"]
    assert len(bg_bands) == 3
    assert bg_bands[0]["name"] == "8:00 AM" and bg_bands[0]["duration_h"] == 9.0
    assert bg_bands[1]["name"] == "12:00 PM" and bg_bands[1]["duration_h"] == 8.0
    assert bg_bands[2]["name"] == "8:30 PM" and bg_bands[2]["duration_h"] == 8.5


def test_resolve_shift_dynamic_duration():
    from reconciler_engine import resolve_shift

    login = datetime(2026, 10, 1, 15, 4, 0)
    logout = datetime(2026, 10, 1, 23, 35, 0)

    # Test default 8.5h
    s_start, s_end, b_name, late_m, _ = resolve_shift(login, logout, department="HVC-IB-Vendor")
    assert "3:00 PM (8.5h)" in str(b_name)
    assert late_m == 4.0
    assert s_end - s_start == timedelta(hours=8.5)

    # Test dynamic 9.0h duration
    s_start_9, s_end_9, b_name_9, late_m_9, _ = resolve_shift(login, logout, department="HVC-IB-Vendor", dynamic_duration=9.0)
    assert "3:00 PM (9.0h)" in str(b_name_9)
    assert late_m_9 == 4.0
    assert s_end_9 - s_start_9 == timedelta(hours=9.0)


def test_bg_830pm_shift_resolves_without_fake_lateness():
    from reconciler_engine import resolve_shift, parse_single_billable_csv, compute_agent_billable_grid

    # Agent in BG-IB- Vendor working 8:30 PM shift (e.g. 20:30 to 05:00 next day)
    # Logging in at 20:33 (3m late) and logging out at 05:02
    login_830pm = datetime(2026, 10, 1, 20, 33, 0)
    logout_830pm = datetime(2026, 10, 2, 5, 2, 0)

    # Test with both "BG-IB- Vendor" and "BG"
    for dept_name in ["BG-IB- Vendor", "BG-IB-Vendor", "BG"]:
        s_start, s_end, b_name, late_m, _ = resolve_shift(login_830pm, logout_830pm, department=dept_name)
        assert "8:30 PM" in str(b_name)
        assert late_m == 3.0  # Exactly 3 minutes, NOT 1000+ minutes!

    # Test through compute_agent_billable_grid
    csv_data = """Scheduling Unit,Agent,From (Date),From (Time),To (Date),To (Time),Actual Activity
BG-IB- Vendor,Dominic Torres,"Oct 01, 2026",20:33:00,"Oct 02, 2026",05:02:00,Inbound Contact
"""
    df = parse_single_billable_csv(csv_data.encode("utf-8"), convert_tz_to_sast=False)
    grid = compute_agent_billable_grid(df)
    assert not grid.empty
    row = grid.iloc[0]
    assert "8:30 PM" in str(row["Shift Band"])
    assert row["Lateness (m)"] == 3.0


def test_transform_master_to_individual_events():
    from reconciler_engine import parse_single_billable_csv, transform_master_to_individual_events

    raw_csv = """Scheduling Unit,Agent,From (Date),From (Time),To (Date),To (Time),Actual Activity
HGV-IB-Vendor,Sarah Connor,"Oct 01, 2026",15:00:00,"Oct 01, 2026",18:00:00,Available
HGV-IB-Vendor,Sarah Connor,"Oct 01, 2026",18:00:00,"Oct 01, 2026",18:15:00,Break-Scheduled
HGV-IB-Vendor,Sarah Connor,"Oct 01, 2026",18:15:00,"Oct 01, 2026",19:00:00,Lunch
HGV-IB-Vendor,Sarah Connor,"Oct 01, 2026",19:00:00,"Oct 01, 2026",23:30:00,Inbound Contact
"""
    df = parse_single_billable_csv(raw_csv.encode("utf-8"), convert_tz_to_sast=False)
    events = transform_master_to_individual_events(df)

    assert not events.empty
    expected_cols = ["Agent", "Department", "STATE", "Date", "Start Time", "Duration"]
    assert list(events.columns) == expected_cols
    assert events["Department"].iloc[0] == "HGV-IB-Vendor"
    assert events["Agent"].iloc[0] == "Sarah Connor"
    assert events["STATE"].tolist() == ["Available", "Break-Scheduled", "Lunch", "Inbound Contact"]
    assert events["Duration"].tolist() == ["03:00:00", "00:15:00", "00:45:00", "04:30:00"]


def test_unworked_rows_dropped_and_offline_whitelist():
    from reconciler_engine import parse_single_billable_csv, compute_department_billable_summary

    raw_csv = """Scheduling Unit,Agent,From (Date),From (Time),To (Date),To (Time),Actual Activity
HVC-IB-Vendor,John Doe,"Oct 01, 2026",15:00:00,"Oct 01, 2026",23:30:00,PTO
HVC-IB-Vendor,Jane Smith,"Oct 01, 2026",15:00:00,"Oct 01, 2026",23:30:00,Holiday
HVC-IB-Vendor,Bob Martin,"Oct 01, 2026",15:00:00,"Oct 01, 2026",16:00:00,Company App Challenge
HVC-IB-Vendor,Bob Martin,"Oct 01, 2026",16:00:00,"Oct 01, 2026",17:00:00,Ops Manager Approved
HVC-IB-Vendor,Bob Martin,"Oct 01, 2026",17:00:00,"Oct 01, 2026",17:30:00,Lunch
HVC-IB-Vendor,Bob Martin,"Oct 01, 2026",17:30:00,"Oct 01, 2026",23:30:00,Available
"""
    df = parse_single_billable_csv(raw_csv.encode("utf-8"), convert_tz_to_sast=False)

    # PTO and Holiday rows must be dropped
    agents_present = df["Agent"].unique().tolist()
    assert "John Doe" not in agents_present
    assert "Jane Smith" not in agents_present
    assert "Bob Martin" in agents_present

    # Bob Martin:
    # 1h Company App Challenge + 1h Ops Manager Approved + 0.5h Lunch + 6h Available = 8.5h Total Logged
    # Lunch = 0.5h (non-billable)
    # Billable = 8.5 - 0.5 = 8.0h
    dept_summary = compute_department_billable_summary(df)
    row = dept_summary[dept_summary["Department"] == "HVC-IB-Vendor"].iloc[0]
    assert row["Total Logged (h)"] == 8.5
    assert row["Lunch (h)"] == 0.5
    assert row["Billable (h)"] == 8.0


