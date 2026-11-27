"""
Sample NICE CXone Data Generator.

Generates realistic NICE CXone agent state CSV exports for testing and demonstration,
including overnight shifts spanning midnight, morning carryover tails from previous days,
break/lunch overages, system issues, and edge-case break reallocation.
"""

from __future__ import annotations

import io
import zipfile
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Any
import pandas as pd


def generate_agent_records(
    agent_id: str,
    target_date_str: str,  # e.g., "2026-09-19"
    shift_type: str,       # "Afternoon", "Twilight", "Night"
    scenarios: Dict[str, Any],
) -> List[Dict[str, str]]:
    """
    Generates realistic chronological NICE CXone agent export rows for one agent.
    Format:
    STATE, Contact ID, Skill, Date, Start Time, Duration
    """
    base_date = datetime.strptime(target_date_str, "%Y-%m-%d")
    records = []

    # 1. Previous-day carryover simulation if requested
    if scenarios.get("has_carryover", False):
        # 00:00 to 02:30 AM on target_date represents the tail of the PREVIOUS day's shift
        carryover_time = base_date.replace(hour=0, minute=0, second=0)
        records.extend([
            {
                "STATE": "Available",
                "Contact ID": "",
                "Skill": "Customer_Care_Tier1",
                "Date": carryover_time.strftime("%a %b %d, %Y"),
                "Start Time": carryover_time.strftime("%I:%M:%S %p"),
                "Duration": "00:45:00",
            },
            {
                "STATE": "Inbound Contact",
                "Contact ID": f"CT-{agent_id}-991",
                "Skill": "Customer_Care_Tier1",
                "Date": (carryover_time + timedelta(minutes=45)).strftime("%a %b %d, %Y"),
                "Start Time": (carryover_time + timedelta(minutes=45)).strftime("%I:%M:%S %p"),
                "Duration": "00:32:15",
            },
            {
                "STATE": "After Call Work",
                "Contact ID": f"CT-{agent_id}-991",
                "Skill": "Customer_Care_Tier1",
                "Date": (carryover_time + timedelta(minutes=77, seconds=15)).strftime("%a %b %d, %Y"),
                "Start Time": (carryover_time + timedelta(minutes=77, seconds=15)).strftime("%I:%M:%S %p"),
                "Duration": "00:03:45",
            },
            {
                "STATE": "Logged Out",
                "Contact ID": "",
                "Skill": "",
                "Date": (carryover_time + timedelta(minutes=81)).strftime("%a %b %d, %Y"),
                "Start Time": (carryover_time + timedelta(minutes=81)).strftime("%I:%M:%S %p"),
                "Duration": "05:19:00",
            },
        ])

    # 2. Determine Primary Shift Start Time
    if shift_type == "Afternoon":
        # 14:00 to 15:30
        start_hour = scenarios.get("start_hour", 14)
        start_min = scenarios.get("start_min", 30)
    elif shift_type == "Twilight":
        # 16:00 to 17:15
        start_hour = scenarios.get("start_hour", 16)
        start_min = scenarios.get("start_min", 30)
    else:  # Night
        # > 17:15
        start_hour = scenarios.get("start_hour", 17)
        start_min = scenarios.get("start_min", 45)

    curr_time = base_date.replace(hour=start_hour, minute=start_min, second=0)

    # Initial login
    records.append({
        "STATE": "Available",
        "Contact ID": "",
        "Skill": "Customer_Care_Tier1",
        "Date": curr_time.strftime("%a %b %d, %Y"),
        "Start Time": curr_time.strftime("%I:%M:%S %p"),
        "Duration": "00:15:00",
    })
    curr_time += timedelta(minutes=15)

    # Call 1
    call1_dur = scenarios.get("call1_dur_sec", 1320)  # 22 mins
    records.append({
        "STATE": "Inbound Contact",
        "Contact ID": f"CT-{agent_id}-001",
        "Skill": "Customer_Care_Tier1",
        "Date": curr_time.strftime("%a %b %d, %Y"),
        "Start Time": curr_time.strftime("%I:%M:%S %p"),
        "Duration": f"{call1_dur // 3600:02d}:{(call1_dur % 3600) // 60:02d}:{call1_dur % 60:02d}",
    })
    curr_time += timedelta(seconds=call1_dur)

    # ACW or Extended ACW
    if scenarios.get("has_extended_acw", False):
        acw_dur = scenarios.get("ext_acw_dur_sec", 600)  # 10 mins
        records.append({
            "STATE": "Extended ACW",
            "Contact ID": f"CT-{agent_id}-001",
            "Skill": "Customer_Care_Tier1",
            "Date": curr_time.strftime("%a %b %d, %Y"),
            "Start Time": curr_time.strftime("%I:%M:%S %p"),
            "Duration": f"{acw_dur // 3600:02d}:{(acw_dur % 3600) // 60:02d}:{acw_dur % 60:02d}",
        })
        curr_time += timedelta(seconds=acw_dur)
    else:
        acw_dur = 180  # 3 mins
        records.append({
            "STATE": "After Call Work",
            "Contact ID": f"CT-{agent_id}-001",
            "Skill": "Customer_Care_Tier1",
            "Date": curr_time.strftime("%a %b %d, %Y"),
            "Start Time": curr_time.strftime("%I:%M:%S %p"),
            "Duration": "00:03:00",
        })
        curr_time += timedelta(seconds=acw_dur)

    # Break 1
    brk1_dur = scenarios.get("break1_dur_sec", 840)  # default 14 mins
    records.append({
        "STATE": "Break",
        "Contact ID": "",
        "Skill": "",
        "Date": curr_time.strftime("%a %b %d, %Y"),
        "Start Time": curr_time.strftime("%I:%M:%S %p"),
        "Duration": f"{brk1_dur // 3600:02d}:{(brk1_dur % 3600) // 60:02d}:{brk1_dur % 60:02d}",
    })
    curr_time += timedelta(seconds=brk1_dur)

    # Available & Production
    records.append({
        "STATE": "Available",
        "Contact ID": "",
        "Skill": "Customer_Care_Tier1",
        "Date": curr_time.strftime("%a %b %d, %Y"),
        "Start Time": curr_time.strftime("%I:%M:%S %p"),
        "Duration": "01:10:00",
    })
    curr_time += timedelta(minutes=70)

    # Inbound call 2
    records.append({
        "STATE": "Inbound Contact",
        "Contact ID": f"CT-{agent_id}-002",
        "Skill": "Customer_Care_Tier1",
        "Date": curr_time.strftime("%a %b %d, %Y"),
        "Start Time": curr_time.strftime("%I:%M:%S %p"),
        "Duration": "00:25:30",
    })
    curr_time += timedelta(minutes=25, seconds=30)

    # Lunch or Reallocated Break
    if scenarios.get("no_lunch_edge_case", False):
        # 3 scheduled breaks where one is >= 25 mins (e.g. 28 mins)
        brk_realloc_dur = 1680  # 28 mins
        records.append({
            "STATE": "Break",
            "Contact ID": "",
            "Skill": "",
            "Date": curr_time.strftime("%a %b %d, %Y"),
            "Start Time": curr_time.strftime("%I:%M:%S %p"),
            "Duration": f"{brk_realloc_dur // 3600:02d}:{(brk_realloc_dur % 3600) // 60:02d}:{brk_realloc_dur % 60:02d}",
        })
        curr_time += timedelta(seconds=brk_realloc_dur)
    else:
        lunch_dur = scenarios.get("lunch_dur_sec", 1800)  # default 30 mins
        records.append({
            "STATE": "Lunch",
            "Contact ID": "",
            "Skill": "",
            "Date": curr_time.strftime("%a %b %d, %Y"),
            "Start Time": curr_time.strftime("%I:%M:%S %p"),
            "Duration": f"{lunch_dur // 3600:02d}:{(lunch_dur % 3600) // 60:02d}:{lunch_dur % 60:02d}",
        })
        curr_time += timedelta(seconds=lunch_dur)

    # System issues if simulated
    if scenarios.get("has_system_issues", False):
        sys_dur = scenarios.get("system_issues_sec", 1500)  # 25 mins
        records.append({
            "STATE": "System Issues",
            "Contact ID": "",
            "Skill": "",
            "Date": curr_time.strftime("%a %b %d, %Y"),
            "Start Time": curr_time.strftime("%I:%M:%S %p"),
            "Duration": f"{sys_dur // 3600:02d}:{(sys_dur % 3600) // 60:02d}:{sys_dur % 60:02d}",
        })
        curr_time += timedelta(seconds=sys_dur)

    # Outbound / Coaching
    records.append({
        "STATE": "Coaching/Call Monitors",
        "Contact ID": "",
        "Skill": "",
        "Date": curr_time.strftime("%a %b %d, %Y"),
        "Start Time": curr_time.strftime("%I:%M:%S %p"),
        "Duration": "00:45:00",
    })
    curr_time += timedelta(minutes=45)

    # Unscheduled Break if simulated
    if scenarios.get("has_unsch_break", False):
        unsch_dur = scenarios.get("unsch_break_sec", 720)  # 12 mins
        records.append({
            "STATE": "Break-Unscheduled",
            "Contact ID": "",
            "Skill": "",
            "Date": curr_time.strftime("%a %b %d, %Y"),
            "Start Time": curr_time.strftime("%I:%M:%S %p"),
            "Duration": f"{unsch_dur // 3600:02d}:{(unsch_dur % 3600) // 60:02d}:{unsch_dur % 60:02d}",
        })
        curr_time += timedelta(seconds=unsch_dur)

    # Break 2 (or 3 in edge case)
    brk2_dur = scenarios.get("break2_dur_sec", 840)  # 14 mins
    records.append({
        "STATE": "Break",
        "Contact ID": "",
        "Skill": "",
        "Date": curr_time.strftime("%a %b %d, %Y"),
        "Start Time": curr_time.strftime("%I:%M:%S %p"),
        "Duration": f"{brk2_dur // 3600:02d}:{(brk2_dur % 3600) // 60:02d}:{brk2_dur % 60:02d}",
    })
    curr_time += timedelta(seconds=brk2_dur)

    # Other Aux / Refused if simulated
    if scenarios.get("has_other_aux", False):
        aux_dur = scenarios.get("other_aux_sec", 900)  # 15 mins
        records.append({
            "STATE": "Unavailable",
            "Contact ID": "",
            "Skill": "",
            "Date": curr_time.strftime("%a %b %d, %Y"),
            "Start Time": curr_time.strftime("%I:%M:%S %p"),
            "Duration": f"{aux_dur // 3600:02d}:{(aux_dur % 3600) // 60:02d}:{aux_dur % 60:02d}",
        })
        curr_time += timedelta(seconds=aux_dur)

    # Additional calls until shift end (overnight shifts cross into next day!)
    records.append({
        "STATE": "Available",
        "Contact ID": "",
        "Skill": "Customer_Care_Tier1",
        "Date": curr_time.strftime("%a %b %d, %Y"),
        "Start Time": curr_time.strftime("%I:%M:%S %p"),
        "Duration": "01:30:00",
    })
    curr_time += timedelta(minutes=90)

    # Outbound Call
    records.append({
        "STATE": "Outbound Call",
        "Contact ID": f"CT-{agent_id}-003",
        "Skill": "Customer_Care_Tier1",
        "Date": curr_time.strftime("%a %b %d, %Y"),
        "Start Time": curr_time.strftime("%I:%M:%S %p"),
        "Duration": "00:35:10",
    })
    curr_time += timedelta(minutes=35, seconds=10)

    # Final wrap-up and Logged Out
    records.append({
        "STATE": "After Call Work",
        "Contact ID": f"CT-{agent_id}-003",
        "Skill": "Customer_Care_Tier1",
        "Date": curr_time.strftime("%a %b %d, %Y"),
        "Start Time": curr_time.strftime("%I:%M:%S %p"),
        "Duration": "00:04:50",
    })
    curr_time += timedelta(minutes=4, seconds=50)

    records.append({
        "STATE": "Logged Out",
        "Contact ID": "",
        "Skill": "",
        "Date": curr_time.strftime("%a %b %d, %Y"),
        "Start Time": curr_time.strftime("%I:%M:%S %p"),
        "Duration": "08:00:00",
    })

    return records


def generate_sample_agents_dataset(target_date: str = "2026-09-19") -> Dict[str, pd.DataFrame]:
    """
    Creates a full cohort of contact center agents across Afternoon, Twilight, and Night shifts
    with diverse, realistic performance profiles.
    """
    agents_spec = [
        # Afternoon Band (14:00 - 15:30)
        {
            "id": "101",
            "name": "Sarah Connor",
            "band": "Afternoon",
            "scenarios": {"start_hour": 14, "start_min": 30, "break1_dur_sec": 840, "break2_dur_sec": 840, "lunch_dur_sec": 1800},
        },
        {
            "id": "102",
            "name": "John Reese",
            "band": "Afternoon",
            "scenarios": {"start_hour": 15, "start_min": 0, "lunch_dur_sec": 2280, "break1_dur_sec": 840, "break2_dur_sec": 900},  # 8m lunch overage
        },
        {
            "id": "103",
            "name": "James Holden",
            "band": "Afternoon",
            "scenarios": {"start_hour": 15, "start_min": 15, "has_carryover": True, "break1_dur_sec": 840, "break2_dur_sec": 840},  # morning carryover test
        },
        {
            "id": "104",
            "name": "Clarissa Mao",
            "band": "Afternoon",
            "scenarios": {"start_hour": 14, "start_min": 45, "has_extended_acw": True, "ext_acw_dur_sec": 720},  # 12m extended acw
        },

        # Twilight Band (16:00 - 17:15)
        {
            "id": "201",
            "name": "Naomi Nagata",
            "band": "Twilight",
            "scenarios": {"start_hour": 16, "start_min": 15, "break1_dur_sec": 840, "break2_dur_sec": 840},
        },
        {
            "id": "202",
            "name": "Alex Kamal",
            "band": "Twilight",
            "scenarios": {"start_hour": 16, "start_min": 30, "break1_dur_sec": 1320, "break2_dur_sec": 840},  # 22m break (7m overage)
        },
        {
            "id": "203",
            "name": "Amos Burton",
            "band": "Twilight",
            "scenarios": {"start_hour": 17, "start_min": 0, "no_lunch_edge_case": True, "break1_dur_sec": 720, "break2_dur_sec": 840},  # 0 lunch, 3 breaks edge case!
        },
        {
            "id": "204",
            "name": "Camina Drummer",
            "band": "Twilight",
            "scenarios": {"start_hour": 16, "start_min": 45, "break1_dur_sec": 840, "break2_dur_sec": 840, "lunch_dur_sec": 1740},
        },

        # Night Band (> 17:15, crossing midnight)
        {
            "id": "301",
            "name": "Chrisjen Avasarala",
            "band": "Night",
            "scenarios": {"start_hour": 17, "start_min": 30, "has_system_issues": True, "system_issues_sec": 1800, "has_unsch_break": True, "unsch_break_sec": 900},
        },
        {
            "id": "302",
            "name": "Bobbie Draper",
            "band": "Night",
            "scenarios": {"start_hour": 18, "start_min": 0, "has_system_issues": True, "system_issues_sec": 2700},  # 45m system issues
        },
        {
            "id": "303",
            "name": "Detective Miller",
            "band": "Night",
            "scenarios": {"start_hour": 17, "start_min": 45, "has_other_aux": True, "other_aux_sec": 1200, "has_extended_acw": True, "ext_acw_dur_sec": 900},
        },
        {
            "id": "304",
            "name": "Marco Inaros",
            "band": "Night",
            "scenarios": {"start_hour": 18, "start_min": 15, "has_other_aux": True, "other_aux_sec": 1800, "lunch_dur_sec": 2400, "break1_dur_sec": 1200},
        },
    ]

    datasets = {}
    for spec in agents_spec:
        recs = generate_agent_records(
            agent_id=spec["id"],
            target_date_str=target_date,
            shift_type=spec["band"],
            scenarios=spec["scenarios"],
        )
        df = pd.DataFrame(recs)
        file_key = f"Agent_{spec['name'].replace(' ', '_')}.csv"
        datasets[file_key] = df

    return datasets


def create_sample_zip_bytes(target_date: str = "2026-09-19") -> bytes:
    """
    Packages all sample CSVs into an in-memory ZIP archive.
    """
    datasets = generate_sample_agents_dataset(target_date)
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname, df in datasets.items():
            csv_str = df.to_csv(index=False)
            zf.writestr(fname, csv_str)
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def generate_sample_cx1_billable_dataset(
    start_date_str: str = "2026-10-01",
    days: int = 7,
) -> pd.DataFrame:
    """
    Generates a realistic CX1 Schedule / Activity dataset matching CX1 activity export CSVs.
    Covers the 3 main departments: HVC, HGV, and BG.
    Columns:
    - Scheduling Unit (will be mapped to Department)
    - Agent
    - From (Date) formatted as '%b %d,%Y'
    - From (Time) formatted as '%H:%M:%S'
    - To (Date) formatted as '%b %d,%Y'
    - To (Time) formatted as '%H:%M:%S'
    - Actual Activity (InboundContact, Available, System Issues, Extended ACW, Lunch, etc.)
    """
    base_dt = datetime.strptime(start_date_str, "%Y-%m-%d").date()

    org_structure = {
        "HVC": ["Sarah Connor", "Elena Rostova", "John Reese", "Clarissa Mao"],
        "HGV": ["Xolani Mdakane", "Tariq Mansoor", "Sophia Lin", "Anderson Dawes"],
        "BG": ["Dominic Torres", "Camina Drummer", "Chrisjen Avasarala", "Bobbie Draper"],
    }

    rows = []

    for day_offset in range(days):
        current_date = base_dt + timedelta(days=day_offset)
        if current_date.weekday() == 6:  # Skip Sunday
            continue

        for dept, agents in org_structure.items():
            for a_idx, agent in enumerate(agents):
                # Staggered shift starts: 08:00, 09:00, 10:00
                start_h = 8 + (a_idx % 3)
                curr_time = datetime(current_date.year, current_date.month, current_date.day, start_h, 0, 0)

                activities = [
                    ("Available", 30),
                    ("InboundContact", 50),
                    ("After Call Work", 10),
                    ("Break-Scheduled", 15),
                    ("OutboundContact", 60),
                    ("InboundContact", 45),
                    ("Lunch", 30),
                    ("InboundContact", 75),
                ]

                # Specific department / agent variations with System Issues & Extended ACW
                if (day_offset + a_idx) % 3 == 0:
                    activities.append(("System Issues", 35))
                elif (day_offset + a_idx) % 4 == 0:
                    activities.append(("Extended ACW", 25))
                elif (day_offset + a_idx) % 5 == 0:
                    activities.append(("Meeting", 45))
                elif (day_offset + a_idx) % 7 == 0:
                    activities.append(("Break-Unscheduled", 20))
                else:
                    activities.append(("Coaching/Call Monitors", 30))

                activities.append(("InboundContact", 60))
                activities.append(("Available", 20))

                for act_name, dur_mins in activities:
                    from_d = curr_time.strftime("%b %d,%Y")
                    from_t = curr_time.strftime("%H:%M:%S")
                    end_time = curr_time + timedelta(minutes=dur_mins)
                    to_d = end_time.strftime("%b %d,%Y")
                    to_t = end_time.strftime("%H:%M:%S")

                    rows.append({
                        "Scheduling Unit": dept,
                        "Agent": agent,
                        "From (Date)": from_d,
                        "From (Time)": from_t,
                        "To (Date)": to_d,
                        "To (Time)": to_t,
                        "Actual Activity": act_name,
                    })
                    curr_time = end_time

    return pd.DataFrame(rows)


def create_sample_cx1_billable_csv_bytes() -> bytes:
    """
    Creates an in-memory CSV file of sample CX1 Billable Activity data.
    """
    df = generate_sample_cx1_billable_dataset()
    return df.to_csv(index=False).encode("utf-8")


def create_sample_cx1_billable_zip_bytes() -> bytes:
    """
    Packages sample CX1 Billable Activity into individual agent CSVs inside a ZIP file
    (e.g., 20261001171117_xolani.mdakane@hgv.com.csv).
    """
    df = generate_sample_cx1_billable_dataset()
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for agent, agent_df in df.groupby("Agent"):
            clean_name = str(agent).lower().replace(" ", ".")
            dept = str(agent_df["Scheduling Unit"].iloc[0]).lower()
            fname = f"20261001171117_{clean_name}@{dept}.com.csv"
            zf.writestr(fname, agent_df.to_csv(index=False))
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


