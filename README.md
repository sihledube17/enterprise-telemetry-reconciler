# Contact Center Shift & Adherence Reconciler

A production-grade, enterprise web application designed to ingest raw **NICE CXone (CX1)** agent state export files (`.csv` or multi-file `.zip` archives), reconstruct exact chronological shifts across midnight calendar boundaries, isolate unproductive leakage categories, and dynamically calculate scheduled adherence.

---

## Key Features

1. **Robust Ingestion Engine**
   - Multi-file uploader accepting individual `.csv` exports or compressed `.zip` archives.
   - 1-click **"Load Sample NICE CXone Shift Dataset"** button for immediate testing with 12 diverse agent profiles across all shift bands.
   - Comprehensive duration parser handling `MM:SS`, `HH:MM:SS`, `D:HH:MM:SS`, and raw seconds.
   - Unified datetime parser handling varied date formats (e.g. `"Sat Sep 19, 2026"` + `"05:33:03 PM"`).

2. **Shift Chronology & Midnight Spanning Logic**
   - **Prior-Day Carryover Exclusion:** Automatically detects the primary shift login on the target date (first active login after 12:00 PM midday) and discards previous-day morning shift tails (00:00 to 06:00 AM).
   - **Midnight Span Continuation:** Contiguously stitches afternoon/evening shifts across midnight into the following morning until the final `Logged Out` event.
   - **Dynamic Shift Banding:**
     - **Afternoon:** Shift starts between `14:00` and `15:30` (e.g., 15:00 – 23:30).
     - **Twilight:** Shift starts between `16:00` and `17:15` (e.g., 16:30 – 01:00 AM).
     - **Night:** Shift starts after `17:15` (e.g., 17:30 – 02:00 / 02:30 AM).

3. **Mathematical Engine & Granular Leakage Isolation**
   - **Gross Presence:** Total seconds logged in active states (`STATE != 'Logged Out'`).
   - **Core Productive States:** `Inbound Contact`, `Outbound Contact`, `Outbound Call`, `Held Party Abandoned`, `Available`, `After Call Work` (ACW), `Inbound Pending`, `Outbound Pending`, `Coaching/Call Monitors`, and `Special Projects`.
   - **Break & Lunch Engine:**
     - *Lunch Allowance:* Default 30.0 mins cap. Excess duration classified as `Lunch Overage`.
     - *Edge-Case Lunch Reallocation:* If an agent logs 0 instances of `Lunch` but takes 3 scheduled breaks where one is $\ge 25\text{ mins}$, that break is automatically reclassified as lunch and capped at 30 mins.
     - *Tea Break Allowance:* Max 15.0 mins per break, up to a cumulative 30.0 mins paid break time. Excess per break or exceeding the 30-min cumulative pool is classified as `Break Overage`.
   - **6 Unproductive Leakage Categories:**
     1. `Lunch Overages` (past 30 mins)
     2. `Break Overages` (past 15 mins/instance or cumulative cap)
     3. `Unscheduled Breaks` (`STATE == "Break-Unscheduled"`)
     4. `Extended ACW` (`STATE == "Extended ACW"`)
     5. `System Issues` (`STATE == "System Issues"`)
     6. `Other Aux / Refused` (`Unavailable`, `Pending Logout`, `Refused`)
   - **Policy Toggles:**
     - **Include 15-min Breaks as Productive Time (`True` by default):** Credits compliant tea breaks (up to 30 mins) as productive time. When unchecked, compliant breaks are excluded (matching raw ACD queue actuals).
     - **Credit System Issues as Productive Time (`False` by default):** Credits system issues to total productive time and deducts them from unproductive leakage (`System AUX = 0.00`).
   - **Schedule Adherence (%):**
     $$\text{Adherence \%} = \left(\frac{\text{Core Productive Hours} + [\,\text{Paid Breaks if toggled}\,] + [\,\text{System Issues if credited}\,]}{\text{Target Paid Shift Hours}}\right) \times 100$$

4. **Executive Production Hours Tracker View (Operational Spreadsheet Mirror)**
   - Operational reconciliation table directly above the agent drilldown mirroring `September Production Hours.xlsx`.
   - **14 Dynamically Calculated Columns:** `Date`, `Planned HC`, `Actual HC`, `Absence`, `Absence %`, `Scheduled Hours & Breaks`, `Scheduled Hours`, `Actual (Hours)`, `Surplus / Deficit`, `Average Hrs Worked P/A`, `Absence (Hours)`, `Unproductive Aux`, `Unscheduled Breaks`, `System AUX`.
   - **Globally Reactive Planned HC:** Changing Planned Headcount in the sidebar instantly updates the 6 Top KPI cards, Scheduled Hours, Absence, Deficit Decomposition, and Exports.
   - **Deficit Decomposition Identity:**
     $$\text{Scheduled Hours (Planned HC } \times 8.0\text{)} - \text{Actual Hours} = \text{Absence Loss} + \text{In-Shift Unproductive Loss} - \text{Active Overtime Surplus}$$
   - **Cell Highlighting:** Red (`#d90429`) for hour deficits, Green (`#2a9d8f`) for hour surpluses, Amber (`#f77f00`) for absence > 0.

5. **Dual Operating Modes**
   - **Operational Shift Tracker:** Granular NICE CXone single-shift event log reconstruction, prior-day carryover exclusion, midnight stitching, and schedule adherence calculations.
   - **Department Billable Hours:** Direct reconciliation of billable hours from CX1 activity events across the 3 main departments (**HVC**, **HGV**, and **BG**). Categorizes billable states (including System Issues & Extended ACW) vs. non-billable states (lunch, breaks, aux, refused), provides cascading Day/Week/Month/Custom Range period filters, top KPI cards, department summaries with bold total rows, master agent billable grids, and multi-format exports.

---


## Project Structure

```
├── app.py                   # Streamlit executive dashboard application
├── reconciler_engine.py     # Core mathematical and shift reconciliation logic
├── sample_data.py           # Realistic synthetic NICE CXone shift cohort generator
├── tests/
│   └── test_reconciler.py   # Unit test suite covering parser, engine, and edge cases
└── README.md                # Documentation and operational manual
```

---

## Running the Application

1. **Install Dependencies:**
   ```bash
   pip install streamlit plotly pandas openpyxl pytest
   ```

2. **Run Tests:**
   ```bash
   python -m pytest tests/test_reconciler.py
   ```

3. **Launch the Dashboard:**
   ```bash
   python -m streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.
