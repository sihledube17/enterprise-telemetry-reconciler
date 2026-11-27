"""
Production-grade Contact Center Shift & Adherence Reconciler.
Built with Streamlit, Pandas, and Plotly.
"""

from __future__ import annotations

import io
import zipfile
from datetime import datetime, date
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from reconciler_engine import (
    ReconcilerConfig,
    AgentShiftResult,
    reconcile_agent_shift,
    parse_cx1_csv,
    snap_to_nominal_shift_start,
    process_uploaded_files,
    summarize_results_to_dataframe,
    compute_shift_band_metrics,
    compute_floor_kpis,
    compute_leakage_breakdown,
    compute_classified_leakage_table,
    compute_production_hours_tracker,
    compute_deficit_decomposition,
    parse_roster_planned_hc,
    infer_target_date_from_results,
    MASTER_COLUMNS,
    TRACKER_COLUMNS,
    BILLABLE_STATES,
    parse_cx1_billable_data,
    get_billable_periods,
    filter_billable_dataframe,
    compute_billable_kpis,
    compute_department_billable_summary,
    compute_agent_billable_grid,
    transform_master_to_individual_events,
)
from sample_data import (
    generate_sample_agents_dataset,
    create_sample_zip_bytes,
    generate_sample_cx1_billable_dataset,
    create_sample_cx1_billable_csv_bytes,
    create_sample_cx1_billable_zip_bytes,
)
from database import init_db


# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Contact Center Shift & Adherence Reconciler",
    page_icon="⏱️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Executive Theme CSS
st.markdown("""
<style>
    /* Theme-Adaptive Header Typography */
    h1, h2, h3, h4, h5, h6, .stSubheader {
        color: var(--text-color) !important;
        font-weight: 600 !important;
    }

    /* Metric & Card Adaptation */
    .metric-card {
        background-color: var(--secondary-background-color) !important;
        border: 1px solid rgba(128, 128, 128, 0.2) !important;
        border-radius: 8px;
        padding: 16px;
        color: var(--text-color) !important;
    }
    
    /* Ensure table headers and cells inherit theme text colors */
    [data-testid="stDataFrame"] {
        color: var(--text-color) !important;
    }

    /* Global Typography & Backgrounds */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 1400px;
    }
    
    /* Header Container */
    .executive-header {
        background-color: var(--secondary-background-color) !important;
        padding: 24px 32px;
        border-radius: 12px;
        color: var(--text-color) !important;
        margin-bottom: 24px;
        border: 1px solid rgba(128, 128, 128, 0.2) !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
    .executive-header h1 {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin-bottom: 6px;
        color: var(--text-color) !important;
    }
    .executive-header p {
        font-size: 0.95rem;
        color: var(--text-color) !important;
        opacity: 0.85;
        margin-bottom: 0;
        line-height: 1.5;
    }

    /* KPI Cards Grid */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 14px;
        margin-bottom: 24px;
    }
    .kpi-card {
        background-color: var(--secondary-background-color) !important;
        border-radius: 10px;
        padding: 18px 20px;
        border: 1px solid rgba(128, 128, 128, 0.2) !important;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        color: var(--text-color) !important;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.07);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-color) !important;
        opacity: 0.8;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: var(--text-color) !important;
        line-height: 1.2;
    }
    .kpi-subtext {
        font-size: 0.8rem;
        color: var(--text-color) !important;
        opacity: 0.85;
        margin-top: 4px;
    }
    .kpi-accent-blue { border-left: 4px solid #2563eb !important; }
    .kpi-accent-emerald { border-left: 4px solid #059669 !important; }
    .kpi-accent-amber { border-left: 4px solid #d97706 !important; }
    .kpi-accent-rose { border-left: 4px solid #e11d48 !important; }
    .kpi-accent-indigo { border-left: 4px solid #4f46e5 !important; }

    /* Section Headers */
    .section-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: var(--text-color) !important;
        margin-top: 20px;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Badges */
    .badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-afternoon { background-color: rgba(59, 130, 246, 0.2); color: #3b82f6; }
    .badge-twilight { background-color: rgba(245, 158, 11, 0.2); color: #f59e0b; }
    .badge-night { background-color: rgba(99, 102, 241, 0.2); color: #818cf8; }
</style>
""", unsafe_allow_html=True)


# Initialize SQLite
init_db()

# Engine Build Version for Cache Invalidation
CX1_BUILD_VERSION = "2026.10.02-v8-dynamic-shift-duration"

# Initialize Session State
@st.cache_data
def load_cx1_billable_file(
    file_content: bytes,
    filename: str,
    convert_tz_to_sast: bool = True,
    dynamic_duration: float = 8.5,
    build_version: str = CX1_BUILD_VERSION,
) -> pd.DataFrame:
    """
    Ingestion function specifically cached for CX1 Schedule/Activity CSV exports.
    """
    return parse_cx1_billable_data(
        file_content,
        filename=filename,
        convert_tz_to_sast=convert_tz_to_sast,
        dynamic_duration=dynamic_duration,
    )


# Initialize Session State
mode_options = ["Operational Shift Tracker", "Department Billable Hours"]
if "operating_mode" not in st.session_state or st.session_state.operating_mode not in mode_options:
    st.session_state.operating_mode = "Operational Shift Tracker"

if "billable_df" not in st.session_state:
    st.session_state.billable_df = pd.DataFrame()
if "billable_source_name" not in st.session_state:
    st.session_state.billable_source_name = None
if "results" not in st.session_state:
    st.session_state.results = []
if "loaded_source_name" not in st.session_state:
    st.session_state.loaded_source_name = None
if "planned_headcount" not in st.session_state:
    st.session_state.planned_headcount = 14


# Sidebar Configuration Controls
with st.sidebar:
    st.markdown("### Platform Operating Mode")
    operating_mode = st.radio(
        "Platform Operating Mode",
        ["Operational Shift Tracker", "Department Billable Hours"],
        index=0 if st.session_state.operating_mode == "Operational Shift Tracker" else 1,
        help="Select between Operational Shift Tracker (NICE CXone shift logs) and Department Billable Hours."
    )
    st.session_state.operating_mode = operating_mode

    if operating_mode == "Department Billable Hours":
        if not st.session_state.billable_df.empty:
            st.markdown("---")
            st.markdown("### Period View")
            period_view = st.radio(
                "Period View",
                ["Day", "Week", "Month", "Custom Range"],
                index=0,
                help="Select aggregation timeframe."
            )

            periods = get_billable_periods(st.session_state.billable_df)

            selected_period_val = None
            custom_start_date = None
            custom_end_date = None

            if periods["dates"]:
                if period_view == "Day":
                    selected_period_val = st.selectbox(
                        "Select Date",
                        periods["dates"],
                        index=0,
                        help="Unique shift dates sorted descending."
                    )
                elif period_view == "Week":
                    selected_period_val = st.selectbox(
                        "Select Week",
                        periods["weeks"],
                        index=0,
                        help="ISO calendar weeks."
                    )
                elif period_view == "Month":
                    selected_period_val = st.selectbox(
                        "Select Month",
                        periods["months"],
                        index=0,
                        help="Calendar months."
                    )
                elif period_view == "Custom Range":
                    col_cr1, col_cr2 = st.columns(2)
                    with col_cr1:
                        custom_start_date = st.date_input("Start Date", value=periods["min_date"])
                    with col_cr2:
                        custom_end_date = st.date_input("End Date", value=periods["max_date"])

            # Filter strictly by selected period to determine available cascading departments
            period_filtered = filter_billable_dataframe(
                st.session_state.billable_df,
                period_view=period_view,
                period_val=selected_period_val,
                custom_start=custom_start_date,
                custom_end=custom_end_date,
                week_map=periods["week_map"],
                month_map=periods["month_map"],
            ) if not st.session_state.billable_df.empty else pd.DataFrame()

            st.markdown("---")
            st.markdown("### Department Filter")
            dept_options = ["All Departments"]
            if not period_filtered.empty and "Department" in period_filtered.columns:
                dept_options += sorted(period_filtered["Department"].dropna().unique().tolist())
            elif not st.session_state.billable_df.empty and "Department" in st.session_state.billable_df.columns:
                dept_options += sorted(st.session_state.billable_df["Department"].dropna().unique().tolist())

            selected_dept = st.selectbox("Department", dept_options, index=0)
        else:
            period_view = "Day"
            selected_period_val = None
            selected_dept = "All Departments"
            custom_start_date = None
            custom_end_date = None
            periods = {"dates": [], "weeks": [], "week_map": {}, "months": [], "month_map": {}}

        st.markdown("---")
        st.markdown("### Shift Detection Parameters")
        dynamic_shift_duration = st.slider(
            "Shift Duration (Hours)",
            min_value=4.0,
            max_value=12.0,
            value=8.5,
            step=0.25,
            help="Configurable scheduled shift duration used to calculate nominal shift end boundaries and lateness for Department Billable Hours (default: 8.5h)."
        )

        st.markdown("---")
        st.markdown("### Operational Timezone Setting")
        billable_tz_choice = st.radio(
            "Shift Timezone Setting",
            ["Convert to SAST (Africa/Johannesburg, GMT+2)", "Original Server Time (America/New_York, EDT/EST)"],
            index=0,
            help="Convert timestamps from US Eastern (New York) to South African Standard Time (SAST, GMT+2) for local contact center shift operations."
        )
        convert_billable_tz = ("Convert to SAST" in billable_tz_choice)

        # Auto-refresh sample dataset if active and timezone setting or shift duration toggles
        if (st.session_state.get("billable_source_name") and 
            "Sample CX1 Billable Activity" in st.session_state.get("billable_source_name", "") and
            (st.session_state.get("billable_tz_active") != billable_tz_choice or
             st.session_state.get("billable_duration_active") != dynamic_shift_duration)):
            sample_b = parse_cx1_billable_data(
                generate_sample_cx1_billable_dataset(),
                convert_tz_to_sast=convert_billable_tz,
                dynamic_duration=dynamic_shift_duration,
            )
            st.session_state.billable_df = sample_b
            st.session_state.billable_source_name = f"Sample CX1 Billable Activity ({'SAST' if convert_billable_tz else 'New York'}, {dynamic_shift_duration}h)"
            st.session_state["billable_tz_active"] = billable_tz_choice
            st.session_state["billable_duration_active"] = dynamic_shift_duration
            st.rerun()

        st.markdown("---")
        st.markdown("### Data Ingestion")
        if st.button("Load Sample CX1 Billable Activity Dataset", use_container_width=True, type="primary"):
            with st.spinner(f"Generating sample CX1 Billable dataset ({dynamic_shift_duration}h, {billable_tz_choice})..."):
                sample_b = parse_cx1_billable_data(
                    generate_sample_cx1_billable_dataset(),
                    convert_tz_to_sast=convert_billable_tz,
                    dynamic_duration=dynamic_shift_duration,
                )
                st.session_state.billable_df = sample_b
                st.session_state.billable_source_name = f"Sample CX1 Billable Activity ({'SAST' if convert_billable_tz else 'New York'}, {dynamic_shift_duration}h)"
                st.session_state["billable_tz_active"] = billable_tz_choice
                st.session_state["billable_duration_active"] = dynamic_shift_duration
                st.rerun()

        sample_csv_bytes = create_sample_cx1_billable_csv_bytes()
        st.download_button(
            label="Download Sample Billable Activity (.csv)",
            data=sample_csv_bytes,
            file_name="CX1_Billable_Activity_Sample.csv",
            mime="text/csv",
            use_container_width=True,
            help="Download synthetic CX1 activity dataset covering HVC, HGV, and BG."
        )

        sample_zip_bytes = create_sample_cx1_billable_zip_bytes()
        st.download_button(
            label="Download Multi-Agent Exports (.zip)",
            data=sample_zip_bytes,
            file_name="CX1_Agent_Exports_Sample.zip",
            mime="application/zip",
            use_container_width=True,
            help="Download synthetic CX1 activity dataset split into per-agent CSVs in a ZIP archive."
        )

        st.markdown("---")
        uploaded_billable_files = st.file_uploader(
            "Upload CX1 Schedule/Activity Exports (.csv / .zip)",
            type=["csv", "zip"],
            accept_multiple_files=True,
            key="billable_file_uploader",
            help="Upload one or more CX1 activity CSV exports (e.g. 20261001171117_xolani.mdakane@hgv.com.csv) or ZIP archive."
        )
        if uploaded_billable_files:
            upload_sig = (
                CX1_BUILD_VERSION,
                convert_billable_tz,
                dynamic_shift_duration,
                tuple((f.name, f.size) for f in uploaded_billable_files),
            )
            force_billable_reprocess = st.button("🔄 Re-process Dataset & Apply Timezone", use_container_width=True, type="secondary")
            if (st.session_state.get("last_billable_upload_sig") != upload_sig or force_billable_reprocess):
                with st.spinner(f"Ingesting {len(uploaded_billable_files)} export file(s) [{billable_tz_choice}, {dynamic_shift_duration}h]..."):
                    parsed_frames = []
                    for uf in uploaded_billable_files:
                        pdf = load_cx1_billable_file(
                            uf.getvalue(),
                            uf.name,
                            convert_tz_to_sast=convert_billable_tz,
                            dynamic_duration=dynamic_shift_duration,
                            build_version=CX1_BUILD_VERSION,
                        )
                        if not pdf.empty:
                            parsed_frames.append(pdf)
                    if parsed_frames:
                        comb_df = pd.concat(parsed_frames, ignore_index=True)
                        st.session_state.billable_df = comb_df
                        st.session_state.billable_source_name = f"{len(uploaded_billable_files)} file(s) ({len(comb_df)} rows)"
                        st.session_state["last_billable_upload_sig"] = upload_sig
                        st.session_state["billable_tz_active"] = billable_tz_choice
                        st.session_state["billable_duration_active"] = dynamic_shift_duration
                        st.success(f"Successfully ingested {len(comb_df)} activity records across {comb_df['Department'].nunique()} departments in {billable_tz_choice} ({dynamic_shift_duration}h shifts)!")
                        st.rerun()
                    else:
                        st.error("Could not parse records from uploaded file(s). Please verify column formats.")
                        st.session_state["last_billable_upload_sig"] = upload_sig
            else:
                st.caption(f"Active dataset: **{st.session_state.get('billable_source_name', 'Uploaded Dataset')}** [{billable_tz_choice}, {dynamic_shift_duration}h]")

        if not st.session_state.billable_df.empty:
            st.markdown("---")
            if st.button("Clear Billable Dataset", use_container_width=True):
                st.session_state.billable_df = pd.DataFrame()
                st.session_state.billable_source_name = None
                st.session_state["last_billable_upload_sig"] = None
                st.rerun()



    else:
        # CX1 Shift Event Logs Sidebar Controls
        st.markdown("---")
        st.markdown("### Engine Parameters")
        target_shift_hours = st.slider(
            "Base Paid Shift Target (Hours)",
            min_value=4.0,
            max_value=12.0,
            value=8.0,
            step=0.25,
            help="Standard scheduled paid production target per shift (e.g., 8.0h)."
        )
        target_presence_hours = st.slider(
            "Scheduled Presence Target (Hours)",
            min_value=4.0,
            max_value=14.0,
            value=8.5,
            step=0.25,
            help="Gross scheduled presence target including unpaid lunch (default: 8.5h)."
        )
        col_sb1, col_sb2 = st.columns(2)
        with col_sb1:
            lunch_cap_mins = st.number_input(
                "Lunch Cap (Mins)",
                min_value=15.0,
                max_value=60.0,
                value=30.0,
                step=5.0,
                help="Unpaid lunch duration threshold. Excess is classified as Lunch Overage."
            )
        with col_sb2:
            break_cap_mins = st.number_input(
                "Break Cap (Mins)",
                min_value=5.0,
                max_value=30.0,
                value=15.0,
                step=1.0,
                help="Maximum compliant duration per individual tea break."
            )

        max_paid_breaks_mins = st.number_input(
            "Max Cumulative Paid Breaks (Mins)",
            min_value=15.0,
            max_value=60.0,
            value=30.0,
            step=5.0,
            help="Maximum total paid tea break duration credited toward productive time."
        )

        st.markdown("---")
        st.markdown("### Workforce Targets")
        planned_hc = st.number_input(
            "Planned Headcount (Planned HC)",
            min_value=1,
            max_value=300,
            value=int(st.session_state.planned_headcount),
            step=1,
            help="Roster headcount target for the shift date (auto-extracted from operational spreadsheet if uploaded, or user-defined)."
        )
        st.session_state.planned_headcount = planned_hc

        st.markdown("---")
        st.markdown("### Policy Toggles")
        include_breaks_as_productive = st.checkbox(
            "Include 15-min Breaks as Productive Time",
            value=True,
            help="When checked, up to 30 mins of compliant tea breaks count toward total productive hours. When unchecked, breaks are excluded from productive time (matching raw ACD queue actuals)."
        )
        credit_system_issues = st.checkbox(
            "Credit System Issues as Productive Time",
            value=False,
            help="When checked, System Issues are credited to total productive time and deducted from unproductive leakage."
        )
        strict_shift_clamping = st.checkbox(
            "Strict Shift-End Clamping & Lateness Tracking",
            value=True,
            help="When enabled, dual-boundary matching resolves candidate Saturday bands (3:00 PM - 11:30 PM, 4:00 PM - 12:30 AM, 4:30 PM - 01:00 AM, 5:30 PM - 02:00 AM), clamping activities to 8.5h shift window. Activity after shift end is completely discarded (zero credit, no overtime offset), and late login is tracked as unrecoverable unproductive capacity loss."
        )
        convert_tz_to_sast = st.checkbox(
            "Convert Timestamps (US New York → SAST Johannesburg)",
            value=True,
            help="When enabled, shifts timestamps from America/New_York (US EDT/EST) to Africa/Johannesburg (SAST) to map US server logs into South African local operational shifts."
        )

        try:
            config = ReconcilerConfig(
                target_shift_hours=target_shift_hours,
                shift_presence_target=target_presence_hours,
                lunch_cap_minutes=lunch_cap_mins,
                break_cap_minutes=break_cap_mins,
                max_paid_breaks_minutes=max_paid_breaks_mins,
                credit_system_issues=credit_system_issues,
                include_breaks_as_productive=include_breaks_as_productive,
                strict_shift_clamping=strict_shift_clamping,
                convert_tz_to_sast=convert_tz_to_sast,
            )
        except TypeError:
            config = ReconcilerConfig(
                target_shift_hours=target_shift_hours,
                shift_presence_target=target_presence_hours,
                lunch_cap_minutes=lunch_cap_mins,
                break_cap_minutes=break_cap_mins,
                max_paid_breaks_minutes=max_paid_breaks_mins,
                credit_system_issues=credit_system_issues,
                include_breaks_as_productive=include_breaks_as_productive,
                strict_shift_clamping=strict_shift_clamping,
            )
            config.convert_tz_to_sast = convert_tz_to_sast

        st.markdown("---")
        st.markdown("### Data Ingestion")
        if st.button("Load Sample NICE CXone Shift Dataset", use_container_width=True, type="primary"):
            with st.spinner("Generating and reconciling 12-agent shift cohort..."):
                zip_bytes = create_sample_zip_bytes()
                
                class MemoryFile:
                    def __init__(self, name: str, data: bytes):
                        self.name = name
                        self.data = data
                        self.buf = io.BytesIO(data)
                    def read(self):
                        return self.data
                    def seek(self, pos):
                        self.buf.seek(pos)
                
                sample_file = MemoryFile("nice_cxone_shifts_sample.zip", zip_bytes)
                st.session_state.raw_cx1_files = [sample_file]
                st.session_state.results = process_uploaded_files([sample_file], config)
                st.session_state.loaded_source_name = "Sample Multi-Shift Cohort (12 Agents across Afternoon, Twilight & Night)"
                st.session_state.planned_headcount = 14
                st.session_state["last_operational_convert_tz"] = config.convert_tz_to_sast
                st.rerun()

        sample_zip_raw = create_sample_zip_bytes()
        st.download_button(
            label="Download Sample Raw ZIP (.zip)",
            data=sample_zip_raw,
            file_name="nice_cxone_sample_exports.zip",
            mime="application/zip",
            use_container_width=True,
            help="Download the synthetic NICE CXone CSV exports to inspect or upload manually."
        )

        st.markdown("---")
        uploaded_files = st.file_uploader(
            "Upload NICE CXone Agent State & Roster Files",
            type=["csv", "zip", "xlsx"],
            accept_multiple_files=True,
            key="cx1_files_uploader",
            help="Upload individual agent .csv files, a .zip archive, or an operational roster (.xlsx) such as 'September Production Hours.xlsx'."
        )
        if uploaded_files:
            cx_upload_sig = tuple((f.name, f.size) for f in uploaded_files)
            cx_cfg_sig = (
                CX1_BUILD_VERSION,
                config.target_shift_hours,
                config.shift_presence_target,
                config.lunch_cap_minutes,
                config.break_cap_minutes,
                config.max_paid_breaks_minutes,
                config.credit_system_issues,
                config.include_breaks_as_productive,
                config.strict_shift_clamping,
                config.convert_tz_to_sast,
            )
            force_reprocess = st.button("🔄 Re-run Shift Reconciliation", use_container_width=True, type="secondary")
            if (st.session_state.get("last_cx_upload_sig") != cx_upload_sig or
                st.session_state.get("last_cx_cfg_sig") != cx_cfg_sig or force_reprocess):

                cx_files = []
                for f in uploaded_files:
                    if f.name.lower().endswith(".xlsx"):
                        extracted_hc = parse_roster_planned_hc(f)
                        if extracted_hc is not None:
                            st.session_state.planned_headcount = extracted_hc
                            st.success(f"✓ Detected Planned HC = {extracted_hc} from {f.name}")
                    else:
                        cx_files.append(f)
                if cx_files:
                    with st.spinner(f"Reconciling {len(cx_files)} uploaded shift file(s)..."):
                        st.session_state.raw_cx1_files = cx_files
                        st.session_state.results = process_uploaded_files(cx_files, config)
                        st.session_state.loaded_source_name = f"{len(cx_files)} Uploaded File(s)"
                        st.session_state["last_operational_convert_tz"] = config.convert_tz_to_sast
                st.session_state["last_cx_upload_sig"] = cx_upload_sig
                st.session_state["last_cx_cfg_sig"] = cx_cfg_sig


# Main Executive Header
mode_subtitle = (
    "Reconciliation of billable hours from CX1 activity events across departments (HVC, HGV, BG)."
    if operating_mode == "Department Billable Hours"
    else "Automated NICE CXone chronological shift reconstruction, midnight boundary tracking, and granular leakage isolation."
)
st.markdown(f"""
<div class="executive-header">
    <h1>Contact Center Shift & Adherence Reconciler</h1>
    <p><strong>{operating_mode}:</strong> {mode_subtitle}</p>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# Operating Mode Routing
# =============================================================================

if operating_mode == "Department Billable Hours":
    # -------------------------------------------------------------------------
    # Mode 1: Department Billable Hours
    # -------------------------------------------------------------------------
    if st.session_state.billable_df.empty:
        st.info("Welcome to the CX1 Department Billable Hours Reconciler. Please upload your CX1 Schedule/Activity .csv / .zip export files via the sidebar, or click 'Load Sample CX1 Billable Activity Dataset' to explore with pre-built activity data.")
        if st.button("Load Sample CX1 Billable Activity Dataset", key="btn_load_sample_billable_main", type="primary"):
            sample_b = parse_cx1_billable_data(
                generate_sample_cx1_billable_dataset(),
                convert_tz_to_sast=convert_billable_tz,
            )
            st.session_state.billable_df = sample_b
            st.session_state.billable_source_name = f"Sample CX1 Billable Activity ({'SAST' if convert_billable_tz else 'New York'})"
            st.session_state["billable_tz_active"] = billable_tz_choice
            st.rerun()
        st.stop()

    # Filter strictly by selected period and department before aggregating
    filtered_billable = filter_billable_dataframe(
        st.session_state.billable_df,
        period_view=period_view,
        period_val=selected_period_val,
        department=selected_dept,
        custom_start=custom_start_date,
        custom_end=custom_end_date,
        week_map=periods["week_map"],
        month_map=periods["month_map"],
    )

    if filtered_billable.empty:
        st.warning("No records matched the selected timeframe and department filters. Please adjust the sidebar filter selections.")
        st.stop()

    # Active filter chips
    period_display = selected_period_val if period_view != "Custom Range" else f"{custom_start_date} to {custom_end_date}"
    st.markdown(f"""
    <div style="display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 18px; align-items: center;">
        <span class="badge" style="background-color: rgba(59, 130, 246, 0.15); color: #3b82f6; font-size: 0.82rem; padding: 6px 12px; border-radius: 6px;">
            <strong>Period:</strong> {period_view} ({period_display})
        </span>
        <span class="badge" style="background-color: rgba(14, 165, 233, 0.15); color: #0284c7; font-size: 0.82rem; padding: 6px 12px; border-radius: 6px;">
            <strong>Timezone:</strong> {'SAST (UTC+2)' if convert_billable_tz else 'US Eastern (EDT/EST)'}
        </span>
        <span class="badge" style="background-color: rgba(99, 102, 241, 0.15); color: #6366f1; font-size: 0.82rem; padding: 6px 12px; border-radius: 6px;">
            <strong>Shift Duration:</strong> {dynamic_shift_duration}h
        </span>
        <span class="badge" style="background-color: rgba(16, 185, 129, 0.15); color: #10b981; font-size: 0.82rem; padding: 6px 12px; border-radius: 6px;">
            <strong>Department:</strong> {selected_dept}
        </span>
        <span class="badge" style="background-color: rgba(139, 92, 246, 0.15); color: #8b5cf6; font-size: 0.82rem; padding: 6px 12px; border-radius: 6px;">
            <strong>Activity Events:</strong> {len(filtered_billable):,} Records
        </span>
        <span class="badge" style="background-color: rgba(245, 158, 11, 0.15); color: #f59e0b; font-size: 0.82rem; padding: 6px 12px; border-radius: 6px;">
            <strong>Active Agents:</strong> {filtered_billable['Agent'].nunique()} Staff
        </span>
    </div>
    """, unsafe_allow_html=True)

    # ----------------------------------------------------
    # A. Top KPI Cards
    # ----------------------------------------------------
    kpi_data = compute_billable_kpis(filtered_billable)

    util_color = "emerald" if kpi_data["billable_utilization_pct"] >= 85.0 else ("amber" if kpi_data["billable_utilization_pct"] >= 75.0 else "rose")

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card kpi-accent-blue">
            <div class="kpi-label">Total Logged Hours</div>
            <div class="kpi-value">{kpi_data['total_logged_hours']:,.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">All agent logged durations</div>
        </div>
        <div class="kpi-card kpi-accent-emerald">
            <div class="kpi-label">Total Billable Hours</div>
            <div class="kpi-value">{kpi_data['total_billable_hours']:,.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">Productive + Sys/Ext ACW + Credited Breaks</div>
        </div>
        <div class="kpi-card kpi-accent-rose">
            <div class="kpi-label">Total Non-Billable Hours</div>
            <div class="kpi-value">{kpi_data['total_non_billable_hours']:,.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">Lunch + Break Overruns + Unscheduled Breaks</div>
        </div>
        <div class="kpi-card kpi-accent-{util_color}">
            <div class="kpi-label">Billable Utilization %</div>
            <div class="kpi-value">{kpi_data['billable_utilization_pct']:.2f}%</div>
            <div class="kpi-subtext">{'✓ Meeting target (≥85%)' if kpi_data['billable_utilization_pct'] >= 85.0 else '⚠ Below target (<85%)'}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ----------------------------------------------------
    # B. Breakdown of Non-Billable Losses
    # ----------------------------------------------------
    st.markdown('<div class="section-title">Breakdown of Non-Billable Losses</div>', unsafe_allow_html=True)

    tot_lunch_h = float(filtered_billable["Lunch_h"].sum()) if "Lunch_h" in filtered_billable.columns else 0.0
    tot_break_ov_h = float(filtered_billable["Break_Overage_h"].sum()) if "Break_Overage_h" in filtered_billable.columns else 0.0
    tot_unsch_break_h = float(filtered_billable["Unsch_Break_h"].sum()) if "Unsch_Break_h" in filtered_billable.columns else 0.0

    # Lateness in hours across shift days
    if "Shift_Date" in filtered_billable.columns and "Lateness_m" in filtered_billable.columns:
        tot_lateness_m = float(filtered_billable.groupby(["Agent", "Shift_Date"])["Lateness_m"].first().sum())
    elif "Lateness_m" in filtered_billable.columns:
        tot_lateness_m = float(filtered_billable["Lateness_m"].sum())
    else:
        tot_lateness_m = 0.0
    tot_lateness_h = tot_lateness_m / 60.0

    col_loss1, col_loss2, col_loss3, col_loss4 = st.columns(4)

    with col_loss1:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 3px solid #3b82f6 !important; padding: 14px 16px;">
            <div style="font-size: 0.78rem; text-transform: uppercase; font-weight: 700; opacity: 0.75; margin-bottom: 4px;">Total Lunch</div>
            <div style="font-size: 1.55rem; font-weight: 800; color: #3b82f6;">{tot_lunch_h:,.2f} hrs</div>
            <div style="font-size: 0.80rem; opacity: 0.85; margin-top: 4px; line-height: 1.35;">
                {tot_lunch_h * 60:,.0f} mins unpaid meal duration
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_loss2:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 3px solid #f59e0b !important; padding: 14px 16px;">
            <div style="font-size: 0.78rem; text-transform: uppercase; font-weight: 700; opacity: 0.75; margin-bottom: 4px;">Total Break Overages</div>
            <div style="font-size: 1.55rem; font-weight: 800; color: #f59e0b;">{tot_break_ov_h:,.2f} hrs</div>
            <div style="font-size: 0.80rem; opacity: 0.85; margin-top: 4px; line-height: 1.35;">
                {tot_break_ov_h * 60:,.0f} mins exceeding 15m/instance or 30m/day cap
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_loss3:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 3px solid #ef4444 !important; padding: 14px 16px;">
            <div style="font-size: 0.78rem; text-transform: uppercase; font-weight: 700; opacity: 0.75; margin-bottom: 4px;">Total Unscheduled Breaks</div>
            <div style="font-size: 1.55rem; font-weight: 800; color: #ef4444;">{tot_unsch_break_h:,.2f} hrs</div>
            <div style="font-size: 0.80rem; opacity: 0.85; margin-top: 4px; line-height: 1.35;">
                {tot_unsch_break_h * 60:,.0f} mins out-of-schedule downtime
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_loss4:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 3px solid #e11d48 !important; padding: 14px 16px;">
            <div style="font-size: 0.78rem; text-transform: uppercase; font-weight: 700; opacity: 0.75; margin-bottom: 4px;">Total Lateness</div>
            <div style="font-size: 1.55rem; font-weight: 800; color: #e11d48;">{tot_lateness_h:,.2f} hrs</div>
            <div style="font-size: 0.80rem; opacity: 0.85; margin-top: 4px; line-height: 1.35;">
                {tot_lateness_m:,.0f} mins delayed shift logins
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Optional Loss Distribution Visualization
    tot_losses = tot_lunch_h + tot_break_ov_h + tot_unsch_break_h + tot_lateness_h
    if tot_losses > 0:
        fig_loss_bar = go.Figure()
        fig_loss_bar.add_trace(go.Bar(
            y=["Non-Billable Losses"],
            x=[tot_lunch_h],
            name="Lunch (h)",
            orientation="h",
            marker_color="#3b82f6",
            hovertemplate="Lunch: %{x:.2f} hrs<extra></extra>",
        ))
        fig_loss_bar.add_trace(go.Bar(
            y=["Non-Billable Losses"],
            x=[tot_break_ov_h],
            name="Break Overages (h)",
            orientation="h",
            marker_color="#f59e0b",
            hovertemplate="Break Overages: %{x:.2f} hrs<extra></extra>",
        ))
        fig_loss_bar.add_trace(go.Bar(
            y=["Non-Billable Losses"],
            x=[tot_unsch_break_h],
            name="Unscheduled Breaks (h)",
            orientation="h",
            marker_color="#ef4444",
            hovertemplate="Unscheduled Breaks: %{x:.2f} hrs<extra></extra>",
        ))
        if tot_lateness_h > 0:
            fig_loss_bar.add_trace(go.Bar(
                y=["Non-Billable Losses"],
                x=[tot_lateness_h],
                name="Lateness (h)",
                orientation="h",
                marker_color="#e11d48",
                hovertemplate="Lateness: %{x:.2f} hrs<extra></extra>",
            ))
        fig_loss_bar.update_layout(
            barmode="stack",
            height=140,
            margin=dict(l=20, r=20, t=25, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(title="Hours Lost", showgrid=True),
            yaxis=dict(showticklabels=False),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_loss_bar, use_container_width=True)

    # ----------------------------------------------------
    # C. Department Summary Table
    # ----------------------------------------------------
    st.markdown('<div class="section-title">Department Summary Table</div>', unsafe_allow_html=True)
    df_dept_summary = compute_department_billable_summary(filtered_billable)

    def style_dept_summary(df):
        styler = df.style

        def highlight_total(row):
            if row["Department"] == "TOTAL":
                return ["font-weight: 800; background-color: rgba(59, 130, 246, 0.18);" for _ in row]
            return ["" for _ in row]

        def style_billable_pct(v):
            if isinstance(v, (int, float)):
                if v >= 85.0:
                    return "color: #10b981; font-weight: 700;"
                elif v >= 75.0:
                    return "color: #f59e0b; font-weight: 700;"
                else:
                    return "color: #ef4444; font-weight: 700;"
            return ""

        styler = styler.apply(highlight_total, axis=1)
        if hasattr(styler, "map"):
            styler = styler.map(style_billable_pct, subset=["Billable %"])
        else:
            styler = styler.applymap(style_billable_pct, subset=["Billable %"])

        format_dict = {
            "Active Agents": "{:d}",
            "Total Logged (h)": "{:,.2f} hrs",
            "Billable (h)": "{:,.2f} hrs",
            "Non-Billable (h)": "{:,.2f} hrs",
            "Lunch (h)": "{:,.2f} hrs",
            "Break Overages (h)": "{:,.2f} hrs",
            "Unsch Breaks (h)": "{:,.2f} hrs",
            "Billable %": "{:.2f}%",
        }
        active_formats = {k: v for k, v in format_dict.items() if k in df.columns}
        return styler.format(active_formats)

    st.dataframe(style_dept_summary(df_dept_summary), use_container_width=True, hide_index=True)

    # Department Breakdown Chart (Plotly)
    if len(df_dept_summary[df_dept_summary["Department"] != "TOTAL"]) > 0:
        dept_chart_df = df_dept_summary[df_dept_summary["Department"] != "TOTAL"].copy()
        fig_dept = go.Figure()
        billable_col = "Billable (h)" if "Billable (h)" in dept_chart_df.columns else "Billable Hours"
        non_billable_col = "Non-Billable (h)" if "Non-Billable (h)" in dept_chart_df.columns else "Non-Billable Hours"
        fig_dept.add_trace(go.Bar(
            x=dept_chart_df["Department"],
            y=dept_chart_df[billable_col],
            name="Billable (h)",
            marker_color="#10b981",
        ))
        fig_dept.add_trace(go.Bar(
            x=dept_chart_df["Department"],
            y=dept_chart_df[non_billable_col],
            name="Non-Billable (h)",
            marker_color="#f87171",
        ))
        fig_dept.update_layout(
            barmode="stack",
            title="Department Hours Distribution (Billable vs Non-Billable)",
            height=320,
            margin=dict(l=20, r=20, t=40, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            yaxis=dict(title="Hours"),
            xaxis=dict(title="Department"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_dept, use_container_width=True)

    # ----------------------------------------------------
    # D. Master Agent Billable Grid
    # ----------------------------------------------------
    st.markdown("---")
    st.markdown('<div class="section-title">Master Agent Billable Grid</div>', unsafe_allow_html=True)

    col_ag1, col_ag2 = st.columns([7, 3])
    with col_ag1:
        search_agent = st.text_input("Search Agent", placeholder="e.g. Xolani, Elena, Sarah, Torres...", key="billable_agent_search")
    with col_ag2:
        sort_choice = st.selectbox(
            "Sort Grid By",
            ["Billable (h) (Desc)", "Billable % (Desc)", "Total Logged (h) (Desc)", "Agent Name (Asc)"],
            index=0,
            key="billable_sort_choice"
        )

    df_agent_grid = compute_agent_billable_grid(filtered_billable, dynamic_duration=dynamic_shift_duration)
    login_hdr = f"Login ({'SAST' if convert_billable_tz else 'NY'})"
    logout_hdr = f"Logout ({'SAST' if convert_billable_tz else 'NY'})"
    df_agent_grid = df_agent_grid.rename(columns={"Login": login_hdr, "Logout": logout_hdr})
    if search_agent.strip():
        q = search_agent.strip().lower()
        df_agent_grid = df_agent_grid[df_agent_grid["Agent"].str.lower().str.contains(q)]

    if sort_choice == "Billable (h) (Desc)":
        df_agent_grid = df_agent_grid.sort_values(by="Billable (h)", ascending=False)
    elif sort_choice == "Billable % (Desc)":
        df_agent_grid = df_agent_grid.sort_values(by="Billable %", ascending=False)
    elif sort_choice == "Total Logged (h) (Desc)":
        df_agent_grid = df_agent_grid.sort_values(by="Total Logged (h)", ascending=False)
    elif sort_choice == "Agent Name (Asc)":
        df_agent_grid = df_agent_grid.sort_values(by="Agent", ascending=True)

    def style_agent_grid(df):
        styler = df.style

        def style_billable_pct(v):
            if isinstance(v, (int, float)):
                if v >= 85.0:
                    return "background-color: rgba(16, 185, 129, 0.18); color: #10b981; font-weight: 600;"
                elif v >= 75.0:
                    return "background-color: rgba(245, 158, 11, 0.18); color: #f59e0b; font-weight: 600;"
                else:
                    return "background-color: rgba(239, 68, 68, 0.18); color: #ef4444; font-weight: 600;"
            return ""

        def style_lateness(v):
            if isinstance(v, (int, float)) and v > 0:
                return "background-color: rgba(239, 68, 68, 0.18); color: #ef4444; font-weight: 700;"
            return ""

        if hasattr(styler, "map"):
            styler = styler.map(style_billable_pct, subset=["Billable %"])
            if "Lateness (m)" in df.columns:
                styler = styler.map(style_lateness, subset=["Lateness (m)"])
        else:
            styler = styler.applymap(style_billable_pct, subset=["Billable %"])
            if "Lateness (m)" in df.columns:
                styler = styler.applymap(style_lateness, subset=["Lateness (m)"])

        format_dict = {
            "Lateness (m)": "{:,.1f} m",
            "Total Logged (h)": "{:,.2f} hrs",
            "Billable (h)": "{:,.2f} hrs",
            "System Issues (h)": "{:,.2f} hrs",
            "Extended ACW (h)": "{:,.2f} hrs",
            "Non-Billable (h)": "{:,.2f} hrs",
            "Lunch (h)": "{:,.2f} hrs",
            "Break Overage (h)": "{:,.2f} hrs",
            "Unsch Break (h)": "{:,.2f} hrs",
            "Billable %": "{:.2f}%",
        }
        active_formats = {k: v for k, v in format_dict.items() if k in df.columns}
        return styler.format(active_formats)

    if not df_agent_grid.empty:
        st.dataframe(style_agent_grid(df_agent_grid), use_container_width=True, hide_index=True)
        st.caption(f"ℹ️ Shift bands, logins, and logouts localized in **{'South African Standard Time (SAST, GMT+2)' if convert_billable_tz else 'Original US Eastern Server Time (America/New_York, EDT/EST)'}**.")
    else:
        st.warning("No agents matched the selected filters.")

    # ----------------------------------------------------
    # D. Export Reconciled Reports
    # ----------------------------------------------------
    st.markdown("---")
    st.markdown('<div class="section-title">Export Billable Hours Reports</div>', unsafe_allow_html=True)

    col_exp1, col_exp2, col_exp3 = st.columns(3)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    with col_exp1:
        csv_dept_bytes = df_dept_summary.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Department Summary (CSV)",
            data=csv_dept_bytes,
            file_name=f"department_billable_summary_{timestamp_str}.csv",
            mime="text/csv",
            use_container_width=True,
            help="Export department billable hours breakdown."
        )

    with col_exp2:
        csv_grid_bytes = df_agent_grid.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Master Agent Grid (CSV)",
            data=csv_grid_bytes,
            file_name=f"master_agent_billable_grid_{timestamp_str}.csv",
            mime="text/csv",
            use_container_width=True,
            help="Export agent billable and auxiliary hours grid."
        )

    with col_exp3:
        excel_billable_buf = io.BytesIO()
        with pd.ExcelWriter(excel_billable_buf, engine="openpyxl") as writer:
            df_dept_summary.to_excel(writer, sheet_name="Department Summary", index=False)
            df_agent_grid.to_excel(writer, sheet_name="Master Agent Grid", index=False)
            filtered_billable.to_excel(writer, sheet_name="Filtered Activity Events", index=False)
        excel_billable_buf.seek(0)
        st.download_button(
            label="Download Executive Report (Excel .xlsx)",
            data=excel_billable_buf.getvalue(),
            file_name=f"executive_billable_reconciliation_{timestamp_str}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            help="Export multi-tab operational workbook containing Department Summary, Master Agent Grid, and Raw Events."
        )

    # ----------------------------------------------------
    # E. Individual Agent Activity Event Logs (Report View)
    # ----------------------------------------------------
    st.markdown("---")
    st.markdown('<div class="section-title">Individual Agent Activity Event Logs (Individual Report Style)</div>', unsafe_allow_html=True)
    st.caption("Clean, state-driven activity logs extracted directly from the master floor plan export with noise stripped, preserving department groupings.")

    transformed_events = transform_master_to_individual_events(filtered_billable)

    col_filter_ev1, col_filter_ev2 = st.columns([6, 4])
    with col_filter_ev1:
        agent_names_list = sorted(transformed_events["Agent"].unique().tolist()) if not transformed_events.empty else []
        selected_log_agent = st.selectbox(
            "Select Agent to View Event Stream",
            ["All Agents in Department View"] + agent_names_list,
            index=0,
            key="selected_log_agent"
        )
    with col_filter_ev2:
        search_log_state = st.text_input(
            "Filter Activity State",
            placeholder="e.g. Lunch, Break, Available, Meeting...",
            key="search_log_state"
        )

    view_events_df = transformed_events.copy()
    if selected_log_agent != "All Agents in Department View":
        view_events_df = view_events_df[view_events_df["Agent"] == selected_log_agent]

    if search_log_state.strip():
        q_st = search_log_state.strip().lower()
        view_events_df = view_events_df[view_events_df["STATE"].astype(str).str.lower().str.contains(q_st)]

    if not view_events_df.empty:
        st.dataframe(view_events_df, use_container_width=True, hide_index=True)
        st.caption(f"Showing **{len(view_events_df):,}** chronological activity event(s) across **{view_events_df['Agent'].nunique()}** agent(s) and **{view_events_df['Department'].nunique()}** department(s).")
        
        # Download Individual Event Stream CSV
        csv_events_bytes = view_events_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"Download {'Individual Agent Event Stream' if selected_log_agent != 'All Agents in Department View' else 'Department Activity Event Stream'} (CSV)",
            data=csv_events_bytes,
            file_name=f"agent_activity_events_{selected_log_agent.replace(' ', '_')}_{timestamp_str}.csv",
            mime="text/csv",
            use_container_width=False,
            help="Download clean chronological activity log with [Agent, Department, STATE, Date, Start Time, Duration]."
        )
    else:
        st.info("No activity events found matching the filter criteria.")


else:
    # -------------------------------------------------------------------------
    # Mode 2: CX1 Shift Event Logs (Micro Event Mode)
    # -------------------------------------------------------------------------
    # If parameters changed and we have results, re-evaluate them with active config
    if st.session_state.results:
        if (st.session_state.get("last_operational_convert_tz") is not None and
            st.session_state.get("last_operational_convert_tz") != config.convert_tz_to_sast and
            st.session_state.get("raw_cx1_files")):
            st.session_state.results = process_uploaded_files(st.session_state["raw_cx1_files"], config)
            st.session_state["last_operational_convert_tz"] = config.convert_tz_to_sast
        else:
            recomputed = []
            for r in st.session_state.results:
                recomputed.append(reconcile_agent_shift(r.agent_name, r.records, config))
            st.session_state.results = recomputed
            st.session_state["last_operational_convert_tz"] = config.convert_tz_to_sast

    results: list[AgentShiftResult] = st.session_state.results

    if not results:
        st.info("Welcome to the CX1 Shift Event Logs Reconciler. Please upload your NICE CXone .csv / .zip export files via the sidebar, or click 'Load Sample NICE CXone Shift Dataset' to explore with pre-built shift data.")
        st.stop()


    # ----------------------------------------------------
    # 1. Executive KPI Cards
    # ----------------------------------------------------
    kpis = compute_floor_kpis(results, planned_hc=int(planned_hc), target_shift_h=target_shift_hours)

    actual_hc = kpis["actual_hc"]
    absent_hc = kpis["absent_hc"]
    if absent_hc > 0:
        hc_delta_str = f"-{absent_hc} Absent"
        hc_delta_color = "#ef4444"
    elif actual_hc > planned_hc:
        hc_delta_str = f"+{actual_hc - planned_hc} Over Plan"
        hc_delta_color = "#10b981"
    else:
        hc_delta_str = "0 Absent"
        hc_delta_color = "#10b981"

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card {'kpi-accent-rose' if absent_hc > 0 else 'kpi-accent-blue'}">
            <div class="kpi-label">Headcount</div>
            <div class="kpi-value">{actual_hc} / {planned_hc} <span style="font-size: 1.05rem; font-weight: 500;">Agents</span></div>
            <div class="kpi-subtext" style="color: {hc_delta_color}; font-weight: 600;">{hc_delta_str}</div>
        </div>
        <div class="kpi-card kpi-accent-indigo">
            <div class="kpi-label">Avg Total Presence</div>
            <div class="kpi-value">{kpis['avg_presence_hours']:.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">Target: {target_presence_hours:.1f}h scheduled</div>
        </div>
        <div class="kpi-card kpi-accent-emerald">
            <div class="kpi-label">Avg Productive Time</div>
            <div class="kpi-value">{kpis['avg_productive_hours']:.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">Target Paid: {target_shift_hours:.1f}h</div>
        </div>
        <div class="kpi-card kpi-accent-{'emerald' if kpis['active_adherence_pct'] >= 90 else ('amber' if kpis['active_adherence_pct'] >= 80 else 'rose')}">
            <div class="kpi-label">Active Floor Adherence</div>
            <div class="kpi-value">{kpis['active_adherence_pct']:.2f}%</div>
            <div class="kpi-subtext">{'✓ Meeting benchmark' if kpis['active_adherence_pct'] >= 90 else '⚠ Below benchmark'}</div>
        </div>
        <div class="kpi-card kpi-accent-{'emerald' if kpis['capacity_delivery_pct'] >= 90 else ('amber' if kpis['capacity_delivery_pct'] >= 80 else 'rose')}">
            <div class="kpi-label">Floor Capacity Delivery</div>
            <div class="kpi-value">{kpis['capacity_delivery_pct']:.2f}%</div>
            <div class="kpi-subtext">Target: {planned_hc * target_shift_hours:.1f}h planned</div>
        </div>
        <div class="kpi-card kpi-accent-rose">
            <div class="kpi-label">Total Floor Deficit / Loss</div>
            <div class="kpi-value">-{kpis['total_floor_deficit_hours']:.2f} <span style="font-size: 1.05rem; font-weight: 500;">hrs</span></div>
            <div class="kpi-subtext">Absence: {kpis['absence_loss_hours']:.1f}h | Aux: {kpis['in_shift_loss_hours']:.1f}h</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


    # ----------------------------------------------------
    # 2. Production Hours Tracker (Operations Executive View)
    # ----------------------------------------------------
    st.markdown('<div class="section-title">Production Hours Tracker (Operations Executive View)</div>', unsafe_allow_html=True)

    tracker_df = compute_production_hours_tracker(
        results=results,
        planned_hc=int(planned_hc),
        target_shift_h=target_shift_hours,
        shift_presence_target=target_presence_hours,
        credit_system_issues=credit_system_issues,
    )

    def style_tracker_table(df):
        styler = df.style

        def style_surplus(v):
            if isinstance(v, (int, float)) and v < 0:
                return "color: #ef4444; font-weight: 800; background-color: rgba(239, 68, 68, 0.18);"
            elif isinstance(v, (int, float)) and v > 0:
                return "color: #10b981; font-weight: 800; background-color: rgba(16, 185, 129, 0.18);"
            return ""

        def style_absence(v):
            if isinstance(v, (int, float)) and v > 0:
                return "color: #f59e0b; font-weight: 800; background-color: rgba(245, 158, 11, 0.18);"
            return ""

        if hasattr(styler, "map"):
            styler = styler.map(style_surplus, subset=["Surplus / Deficit"])
            styler = styler.map(style_absence, subset=["Absence"])
        else:
            styler = styler.applymap(style_surplus, subset=["Surplus / Deficit"])
            styler = styler.applymap(style_absence, subset=["Absence"])

        return styler.format({
            "Planned HC": "{:d}",
            "Actual HC": "{:d}",
            "Absence": "{:d}",
            "Absence %": "{:.1%}",
            "Scheduled Hours & Breaks": "{:.2f} hrs",
            "Scheduled Hours": "{:.2f} hrs",
            "Actual (Hours)": "{:.2f} hrs",
            "Surplus / Deficit": "{:+.2f} hrs",
            "Average Hrs Worked P/A": "{:.2f} hrs",
            "Absence (Hours)": "{:.2f} hrs",
            "Lateness (Hours)": "{:.2f} hrs",
            "Unproductive Aux": "{:.2f} hrs",
            "Unscheduled Breaks": "{:.2f} hrs",
            "System AUX": "{:.2f} hrs",
        })

    st.dataframe(style_tracker_table(tracker_df), use_container_width=True, hide_index=True)

    # Deficit Decomposition Bar
    decomp = compute_deficit_decomposition(tracker_df, results, target_shift_h=target_shift_hours)

    if decomp["is_deficit"]:
        st.markdown(f"""
        <div class="metric-card" style="border-left: 5px solid #ef4444 !important; margin-top: 8px; margin-bottom: 22px;">
            <div style="font-weight: 700; font-size: 0.96rem; color: var(--text-color); margin-bottom: 6px;">
                <strong>Deficit Decomposition:</strong> Scheduled ({decomp['scheduled_hours']:.2f}h) − Actual ({decomp['actual_hours']:.2f}h) = Total Deficit <span style="color: #ef4444; font-weight: 800;">{abs(decomp['total_shortfall']):.2f} hrs</span>
            </div>
            <div style="font-family: 'Consolas', 'Courier New', monospace; font-size: 0.88rem; color: var(--text-color); opacity: 0.9; line-height: 1.65;">
                ├─ <strong>Absence Loss ({decomp['absent_hc']} Absent Agent{'s' if decomp['absent_hc'] != 1 else ''}):</strong> <span style="color: #ef4444; font-weight: 700;">+{decomp['absence_hours']:.2f} hrs</span> ({decomp['absence_pct_of_deficit']:.1f}% of deficit)<br>
                ├─ <strong>Lateness Loss:</strong> <span style="color: #e63946; font-weight: 700;">+{decomp.get('lateness_hours', 0.0):.2f} hrs</span> ({decomp.get('lateness_pct_of_deficit', 0.0):.1f}% of deficit)<br>
                ├─ <strong>In-Shift Unproductive Loss:</strong> <span style="color: #ef4444; font-weight: 700;">+{decomp['in_shift_loss']:.2f} hrs</span> ({decomp['in_shift_pct_of_deficit']:.1f}% of deficit)<br>
                └─ <strong>Active Overtime Surplus Offset:</strong> <span style="color: {'#10b981' if decomp['active_overtime_surplus'] >= 0 else '#ef4444'}; font-weight: 700;">{decomp['active_overtime_surplus']:+.2f} hrs</span> ({'Overtime retention mitigating deficit' if decomp['active_overtime_surplus'] >= 0 else 'In-shift undertime / early logouts'})
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="metric-card" style="border-left: 5px solid #10b981 !important; margin-top: 8px; margin-bottom: 22px;">
            <div style="font-weight: 700; font-size: 0.96rem; color: var(--text-color); margin-bottom: 6px;">
                <strong>Production Variance:</strong> Net Surplus = <span style="color: #10b981; font-weight: 800;">{decomp['total_shortfall']:+.2f} hrs</span>
            </div>
            <div style="font-family: 'Consolas', 'Courier New', monospace; font-size: 0.88rem; color: var(--text-color); opacity: 0.9; line-height: 1.65;">
                ├─ <strong>Floor Overtime & Retention:</strong> <span style="color: #10b981; font-weight: 700;">{decomp['active_overtime_surplus']:+.2f} hrs</span><br>
                └─ <strong>In-Shift Unproductive Loss Offset:</strong> -{decomp['in_shift_loss']:.2f} hrs
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ----------------------------------------------------
    # Unproductive Leakage Classification & Operational Mapping
    # ----------------------------------------------------
    df_classified = compute_classified_leakage_table(
        results=results,
        credit_system_issues=credit_system_issues,
        lunch_cap_mins=lunch_cap_mins,
        break_cap_mins=break_cap_mins,
        max_paid_breaks_mins=max_paid_breaks_mins,
    )

    tot_late_h = round(sum(r.lateness_sec for r in results) / 3600.0, 2) if results else 0.0
    tot_acw_h = round(sum(r.extended_acw_mins for r in results) / 60.0, 2) if results else 0.0
    tot_aux_h = round(sum(r.other_aux_mins for r in results) / 60.0, 2) if results else 0.0
    tot_unprod_aux_h = round(tot_acw_h + tot_aux_h, 2)
    tot_unsch_h = round(sum(r.unscheduled_breaks_mins for r in results) / 60.0, 2) if results else 0.0
    tot_sys_h = 0.0 if credit_system_issues else (round(sum(r.system_issues_mins for r in results) / 60.0, 2) if results else 0.0)
    raw_sys_h = round(sum(r.system_issues_mins for r in results) / 60.0, 2) if results else 0.0
    tot_overages_h = round(sum((r.lunch_overage_mins + r.break_overage_mins) for r in results) / 60.0, 2) if results else 0.0

    with st.expander("🔍 Unproductive Leakage Classification & Operational Mapping", expanded=True):
        st.markdown("""
        <div style="font-size: 0.92rem; color: var(--text-color); opacity: 0.9; margin-bottom: 14px; line-height: 1.55;">
            Decomposition of in-shift non-productive floor time and its mathematical alignment to the operational columns in the <strong>Production Hours Tracker</strong> above:
        </div>
        """, unsafe_allow_html=True)

        col_leak0, col_leak1, col_leak2, col_leak3, col_leak4 = st.columns(5)
        with col_leak0:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 3px solid #e63946 !important; padding: 12px 14px;">
                <div style="font-size: 0.75rem; text-transform: uppercase; font-weight: 700; opacity: 0.75; margin-bottom: 4px;">Lateness Loss</div>
                <div style="font-size: 1.45rem; font-weight: 800; color: #e63946;">{tot_late_h:.2f} hrs</div>
                <div style="font-size: 0.78rem; opacity: 0.85; margin-top: 4px; line-height: 1.35;">
                    {tot_late_h * 60:.0f} mins delayed shift logins
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_leak1:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 3px solid #ef4444 !important; padding: 12px 14px;">
                <div style="font-size: 0.75rem; text-transform: uppercase; font-weight: 700; opacity: 0.75; margin-bottom: 4px;">Unproductive Aux</div>
                <div style="font-size: 1.45rem; font-weight: 800; color: #ef4444;">{tot_unprod_aux_h:.2f} hrs</div>
                <div style="font-size: 0.78rem; opacity: 0.85; margin-top: 4px; line-height: 1.35;">
                    Ext ACW ({tot_acw_h:.2f}h) + Other Aux ({tot_aux_h:.2f}h)
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_leak2:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 3px solid #f97316 !important; padding: 12px 14px;">
                <div style="font-size: 0.75rem; text-transform: uppercase; font-weight: 700; opacity: 0.75; margin-bottom: 4px;">Unscheduled Breaks</div>
                <div style="font-size: 1.45rem; font-weight: 800; color: #f97316;">{tot_unsch_h:.2f} hrs</div>
                <div style="font-size: 0.78rem; opacity: 0.85; margin-top: 4px; line-height: 1.35;">
                    {tot_unsch_h * 60:.0f} mins out-of-schedule breaks
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_leak3:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 3px solid {'#10b981' if credit_system_issues else '#f59e0b'} !important; padding: 12px 14px;">
                <div style="font-size: 0.75rem; text-transform: uppercase; font-weight: 700; opacity: 0.75; margin-bottom: 4px;">System AUX</div>
                <div style="font-size: 1.45rem; font-weight: 800; color: {'#10b981' if credit_system_issues else '#f59e0b'};">{tot_sys_h:.2f} hrs</div>
                <div style="font-size: 0.78rem; opacity: 0.85; margin-top: 4px; line-height: 1.35;">
                    {"Credited as productive time" if credit_system_issues else f"{raw_sys_h:.2f}h IT / technical downtime"}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_leak4:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 3px solid #6366f1 !important; padding: 12px 14px;">
                <div style="font-size: 0.75rem; text-transform: uppercase; font-weight: 700; opacity: 0.75; margin-bottom: 4px;">Lunch & Break Overages</div>
                <div style="font-size: 1.45rem; font-weight: 800; color: #6366f1;">{tot_overages_h:.2f} hrs</div>
                <div style="font-size: 0.78rem; opacity: 0.85; margin-top: 4px; line-height: 1.35;">
                    {tot_overages_h * 60:.0f} mins exceeding policy caps
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        def style_classified_table(df):
            styler = df.style

            def style_mapping(v):
                val_str = str(v)
                if val_str == "Lateness (Hours)":
                    return "color: #e63946; font-weight: 700; background-color: rgba(230, 57, 70, 0.12);"
                elif val_str == "Unproductive Aux":
                    return "color: #ef4444; font-weight: 700; background-color: rgba(239, 68, 68, 0.12);"
                elif val_str == "Unscheduled Breaks":
                    return "color: #f97316; font-weight: 700; background-color: rgba(249, 115, 22, 0.12);"
                elif "System AUX" in val_str:
                    return "color: #f59e0b; font-weight: 700; background-color: rgba(245, 158, 11, 0.12);"
                elif "Credited" in val_str:
                    return "color: #10b981; font-weight: 700; background-color: rgba(16, 185, 129, 0.12);"
                elif "Adherence Loss" in val_str:
                    return "color: #6366f1; font-weight: 700; background-color: rgba(99, 102, 241, 0.12);"
                return ""

            if hasattr(styler, "map"):
                styler = styler.map(style_mapping, subset=["Tracker Mapping"])
            else:
                styler = styler.applymap(style_mapping, subset=["Tracker Mapping"])

            return styler.format({
                "Floor Loss (Hours)": "{:.2f} hrs",
                "Floor Loss (Minutes)": "{:.1f} mins",
                "% of In-Shift Loss": "{:.1f}%",
            })

        st.dataframe(style_classified_table(df_classified), use_container_width=True, hide_index=True)

        st.markdown(f"""
        <div style="background-color: rgba(128, 128, 128, 0.08); border-radius: 6px; padding: 10px 14px; margin-top: 10px; font-size: 0.85rem; line-height: 1.55; color: var(--text-color); opacity: 0.95;">
            <strong>Operational Accounting Formula:</strong><br>
            • <code>Lateness (Hours)</code> = Delayed login duration relative to nominal shift band (unrecoverable capacity loss)<br>
            • <code>Unproductive Aux (Hours)</code> = <code>(Extended ACW [mins] + Other Aux [mins]) / 60</code><br>
            • <code>Unscheduled Breaks (Hours)</code> = <code>Unscheduled Breaks [mins] / 60</code><br>
            • <code>System AUX (Hours)</code> = <code>System Issues [mins] / 60</code> (or <code>0.00</code> when policy toggle credits IT downtime as productive)<br>
            • <code>Lunch & Break Overages</code> = Unpaid meal durations > {lunch_cap_mins:.0f}m + tea breaks > {break_cap_mins:.0f}m (or cumulative > {max_paid_breaks_mins:.0f}m), reducing schedule adherence.
        </div>
        """, unsafe_allow_html=True)



    # ----------------------------------------------------
    # 3. Performance by Shift Band & Leakage Pareto
    # ----------------------------------------------------
    col_left, col_right = st.columns([5, 5])

    with col_left:
        st.markdown('<div class="section-title">Shift Band Performance Summary</div>', unsafe_allow_html=True)
        df_band = compute_shift_band_metrics(results)
        if not df_band.empty:
            # Style dataframe for presentation
            st.dataframe(
                df_band.style.format({
                    "Avg Presence (h)": "{:.2f}",
                    "Avg Productive (h)": "{:.2f}",
                    "Avg Breaks (m)": "{:.1f}",
                    "Avg Unproductive (m)": "{:.1f}",
                    "Band Adherence %": "{:.2f}%",
                }),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.write("No shift band data available.")

        # Adherence Distribution Boxplot
        df_all = summarize_results_to_dataframe(results)
        color_map = {
            "3:00 PM - 11:30 PM": "#3b82f6",
            "4:00 PM - 12:30 AM": "#10b981",
            "4:30 PM - 01:00 AM": "#f59e0b",
            "5:30 PM - 02:00 AM": "#6366f1",
            "Afternoon": "#3b82f6",
            "Twilight": "#f59e0b",
            "Night": "#6366f1",
        }
        fig_box = px.box(
            df_all,
            x="Band",
            y="Adherence %",
            color="Band",
            points="all",
            title="Schedule Adherence Distribution by Shift Band",
            color_discrete_map=color_map,
        )
        fig_box.update_layout(
            height=280,
            margin=dict(l=20, r=20, t=40, b=20),
            yaxis=dict(title="Adherence (%)", range=[0, 110]),
            xaxis=dict(title=""),
            showlegend=False,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-title">Root Cause Unproductive Leakage (Pareto)</div>', unsafe_allow_html=True)
        df_loss = compute_leakage_breakdown(results)
        
        # Dual-axis Pareto Chart
        fig_pareto = go.Figure()
        
        pareto_color_map = {
            "Lateness": "#e63946",
            "System Issues": "#f59e0b",
            "Unscheduled Breaks": "#f97316",
            "Lunch Overages": "#8b5cf6",
            "Break Overages": "#ec4899",
            "Extended ACW": "#ef4444",
            "Other Aux / Refused": "#6b7280",
        }
        bar_colors = [pareto_color_map.get(cat, "#3b82f6") for cat in df_loss["Category"]]

        # Bar trace
        fig_pareto.add_trace(
            go.Bar(
                x=df_loss["Category"],
                y=df_loss["Floor Loss (Minutes)"],
                name="Loss (Minutes)",
                marker=dict(
                    color=bar_colors,
                    line=dict(color="rgba(128, 128, 128, 0.2)", width=1),
                ),
                text=df_loss["Floor Loss (Minutes)"].apply(lambda x: f"{x:.0f}m"),
                textposition="auto",
                yaxis="y1",
            )
        )
        
        # Cumulative % line trace
        fig_pareto.add_trace(
            go.Scatter(
                x=df_loss["Category"],
                y=df_loss["Cumulative %"],
                name="Cumulative %",
                mode="lines+markers",
                marker=dict(color="#38bdf8", size=8),
                line=dict(color="#38bdf8", width=2.5, dash="solid"),
                yaxis="y2",
            )
        )

        fig_pareto.update_layout(
            title="Floor Minutes Lost by Category & Cumulative Impact",
            height=410,
            margin=dict(l=20, r=20, t=40, b=30),
            yaxis=dict(title="Floor Loss (Minutes)", showgrid=True),
            yaxis2=dict(
                title="Cumulative %",
                overlaying="y",
                side="right",
                range=[0, 105],
                showgrid=False,
                ticksuffix="%",
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_pareto, use_container_width=True)
        st.caption("ℹ️ **Dual-Boundary Lateness Metric:** Arrival lateness reflects genuine delays calculated against the dual-matched rostered Saturday shift band (3:00 PM - 11:30 PM, 4:00 PM - 12:30 AM, 4:30 PM - 01:00 AM, 5:30 PM - 02:00 AM).")


    # ----------------------------------------------------
    # 3. Master Agent Reconciliation Grid
    # ----------------------------------------------------
    st.markdown("---")
    st.markdown('<div class="section-title">Master Agent Shift Reconciliation Grid</div>', unsafe_allow_html=True)

    col_f1, col_f2, col_f3 = st.columns([3, 4, 3])
    with col_f1:
        band_options = ["All Bands"] + sorted(list(set(str(r.shift_band) for r in results)))
        selected_band = st.selectbox("Filter by Shift Band", band_options)

    with col_f2:
        search_query = st.text_input("Search Agent Name", placeholder="e.g., Sarah, Connor, Reese...")

    with col_f3:
        st.write("")
        st.write("")
        total_matching = len(results)

    # Filter Data
    filtered_results = results
    if selected_band != "All Bands":
        filtered_results = [r for r in filtered_results if str(r.shift_band) == selected_band or r.shift_band == selected_band]
    if search_query.strip():
        q = search_query.strip().lower()
        filtered_results = [r for r in filtered_results if q in r.agent_name.lower()]

    df_master = summarize_results_to_dataframe(filtered_results)

    if not df_master.empty:
        # Color-coded formatting for adherence
        def style_adherence(val):
            if val >= 95.0:
                return "background-color: rgba(16, 185, 129, 0.18); color: #10b981; font-weight: 600;"
            elif val >= 85.0:
                return "background-color: rgba(245, 158, 11, 0.18); color: #f59e0b; font-weight: 600;"
            else:
                return "background-color: rgba(239, 68, 68, 0.18); color: #ef4444; font-weight: 600;"

        def style_lateness(val):
            if isinstance(val, (int, float)) and val > 0:
                return "background-color: rgba(239, 68, 68, 0.18); color: #ef4444; font-weight: 700;"
            return ""

        grid_cols = [c for c in MASTER_COLUMNS if c in df_master.columns]
        styler = df_master[grid_cols].style
        if hasattr(styler, "map"):
            styled_df = styler.map(style_adherence, subset=["Adherence %"])
            styled_df = styled_df.map(style_lateness, subset=["Lateness (m)"])
        else:
            styled_df = styler.applymap(style_adherence, subset=["Adherence %"])
            styled_df = styled_df.applymap(style_lateness, subset=["Lateness (m)"])
        styled_df = styled_df.format({
            "Total Presence (h)": "{:.2f}",
            "Core Prod (h)": "{:.2f}",
            "Paid Breaks (m)": "{:.1f}",
            "Total Productive (h)": "{:.2f}",
            "Lunch Overage (m)": "{:.1f}",
            "Break Overage (m)": "{:.1f}",
            "Unsch Breaks (m)": "{:.1f}",
            "Ext ACW (m)": "{:.1f}",
            "Lateness (m)": "{:.1f}",
            "System Issues (m)": "{:.1f}",
            "Other Aux (m)": "{:.1f}",
            "Total Unproductive (m)": "{:.1f}",
            "Adherence %": "{:.2f}%",
        })

        st.dataframe(styled_df, use_container_width=True, hide_index=True)

        total_discarded_m = round(sum(r.discarded_post_shift_sec for r in filtered_results) / 60.0, 1)
        if total_discarded_m > 0:
            st.caption(f"ℹ️ **Post-Shift Overlap Clamping:** {total_discarded_m:.1f} mins of post-shift activity occurring after nominal shift end ({target_presence_hours:.1f}h window) were clamped and discarded (zero credit, no overtime offset).")
        else:
            st.caption(f"ℹ️ **Post-Shift Overlap Policy:** Activities occurring after nominal shift end ({target_presence_hours:.1f}h window) receive zero credit and cannot compensate for early-shift downtime or late logins.")
    else:
        st.warning("No agents matched the selected filters.")


    # ----------------------------------------------------
    # 4. Agent Timeline Chronological Audit Inspection
    # ----------------------------------------------------
    st.markdown("---")
    st.markdown('<div class="section-title">Individual Shift Chronology & State Timeline Drilldown</div>', unsafe_allow_html=True)

    agent_names = [r.agent_name for r in results]
    selected_agent_name = st.selectbox("Select Agent for Granular State Audit", agent_names)

    agent_result = next((r for r in results if r.agent_name == selected_agent_name), None)

    if agent_result and agent_result.records:
        col_ag1, col_ag2, col_ag3, col_ag4 = st.columns(4)
        with col_ag1:
            st.metric("Shift Band", str(agent_result.matched_band if agent_result.matched_band else agent_result.shift_band))
        with col_ag2:
            st.metric("Adherence", f"{agent_result.adherence_pct}%")
        with col_ag3:
            st.metric("Total Presence", f"{agent_result.total_presence_hours} hrs")
        with col_ag4:
            st.metric("Unproductive Leakage", f"{agent_result.total_unproductive_mins} mins")

        st.caption(f"**Dual-Boundary Match:** `{agent_result.matched_band_display}`")

        if agent_result.reclassified_lunch:
            st.info("Break Reallocation Applied: Agent logged 0 lunch states and took 3 scheduled breaks where one was ≥ 25 minutes. The 28-min break was automatically allocated to Lunch.")

        # Build Gantt / State Timeline
        timeline_rows = []
        for rec in agent_result.records:
            st_lower = rec.state.lower()
            if "inbound" in st_lower or "outbound" in st_lower or "acw" in st_lower or "available" in st_lower or "coaching" in st_lower:
                cat = "Productive Queue"
            elif "lunch" in st_lower:
                cat = "Lunch"
            elif "break" in st_lower and "unscheduled" not in st_lower:
                cat = "Scheduled Break"
            elif "unscheduled" in st_lower:
                cat = "Unscheduled Break"
            elif "system" in st_lower:
                cat = "System Issues"
            elif "extended" in st_lower:
                cat = "Extended ACW"
            elif "logout" in st_lower or "logged out" in st_lower:
                cat = "Logged Out"
            else:
                cat = "Other Aux / Refused"

            timeline_rows.append({
                "State": rec.state,
                "Category": cat,
                "Start": rec.start_time,
                "End": rec.end_time,
                "Duration (m)": round(rec.duration_sec / 60.0, 1),
                "Skill / Contact": rec.contact_id or rec.skill or "N/A",
            })

        df_timeline = pd.DataFrame(timeline_rows)
        df_timeline_plot = df_timeline[df_timeline["Category"] != "Logged Out"]

        color_map = {
            "Productive Queue": "#22c55e",
            "Lunch": "#3b82f6",
            "Scheduled Break": "#06b6d4",
            "System Issues": "#f97316",
            "Extended ACW": "#eab308",
            "Unscheduled Break": "#ef4444",
            "Other Aux / Refused": "#a855f7",
        }

        fig_timeline = px.timeline(
            df_timeline_plot,
            x_start="Start",
            x_end="End",
            y="State",
            color="Category",
            color_discrete_map=color_map,
            hover_data=["Duration (m)", "Skill / Contact"],
            title=f"Chronological State Sequence for {agent_result.agent_name} (Crosses Midnight)",
        )
        fig_timeline.update_yaxes(autorange="reversed")
        fig_timeline.update_layout(
            height=320,
            margin=dict(l=20, r=20, t=40, b=20),
            xaxis=dict(title="Time"),
            yaxis=dict(title=""),
        )
        st.plotly_chart(fig_timeline, use_container_width=True)

        with st.expander("View Raw Chronological Shift Records"):
            st.dataframe(df_timeline, use_container_width=True)


    # ----------------------------------------------------
    # 5. Export Features
    # ----------------------------------------------------
    st.markdown("---")
    st.markdown('<div class="section-title">Export Reconciled Reports</div>', unsafe_allow_html=True)

    col_exp1, col_exp2, col_exp3 = st.columns(3)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    with col_exp1:
        tracker_df_export = tracker_df.copy()
        tracker_df_export.insert(4, "Absent HC", int(tracker_df["Absence"].iloc[0]))
        tracker_df_export["15-Min Break Policy"] = "Included (Productive)" if include_breaks_as_productive else "Excluded (Raw ACD)"
        tracker_df_export["System Issues Policy"] = "Credited as Productive" if credit_system_issues else "Unproductive AUX"
        csv_daily = tracker_df_export.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Daily Summary (CSV)",
            data=csv_daily,
            file_name=f"production_hours_summary_{timestamp_str}.csv",
            mime="text/csv",
            use_container_width=True,
            help="Export the 14-column operational reconciliation summary matching the spreadsheet format."
        )

    with col_exp2:
        df_export_master = df_master.copy()
        df_export_master.insert(1, "Planned HC", int(planned_hc))
        df_export_master.insert(2, "Absent HC", int(kpis["absent_hc"]))
        df_export_master["15-Min Break Policy"] = "Included (Productive)" if include_breaks_as_productive else "Excluded (Raw ACD)"
        csv_master = df_export_master.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Agent Drilldown (CSV)",
            data=csv_master,
            file_name=f"nice_cxone_agent_drilldown_{timestamp_str}.csv",
            mime="text/csv",
            use_container_width=True,
            help="Export the granular agent-level shift reconciliation table."
        )

    with col_exp3:
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            tracker_df_export.to_excel(writer, sheet_name="Daily Summary", index=False)
            df_export_master.to_excel(writer, sheet_name="Agent Drilldown", index=False)
            df_band.to_excel(writer, sheet_name="Shift Band Summary", index=False)
            df_loss.to_excel(writer, sheet_name="Leakage Breakdown", index=False)
            df_classified.to_excel(writer, sheet_name="Leakage Classification", index=False)
        excel_buffer.seek(0)

        st.download_button(
            label="Download Executive Report (Excel .xlsx)",
            data=excel_buffer.getvalue(),
            file_name=f"production_hours_executive_{timestamp_str}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            help="Export multi-tab operational workbook: Daily Summary, Agent Drilldown, Shift Bands, and Leakage."
        )

