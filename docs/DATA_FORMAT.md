# Input data format

## Input workbook

The original analysis uses an Excel workbook named `数据总表.xlsx` (master dataset), placed in the project root directory. Module 01 reads the worksheet `Sheet1` by default. Keep the original column names below, including capitalization, punctuation, and the Chinese sample identifier. Each row represents a daily observation. The experimental dataset is not included in this repository.

## Required columns

| Column name | Description | Unit / type |
| --- | --- | --- |
| 样本序号 | Original sample identifier | Positive integer |
| Date | Observation date | Calendar date |
| Aerobic_DO | Dissolved oxygen in the aerobic zone | mg/L |
| HRT | Total hydraulic retention time | h |
| Anaerobic_Feed_Fraction | Fraction of influent directed to the anaerobic zone | Dimensionless (0–1) |
| Anaerobic_Volume_Fraction | Anaerobic zone volume fraction | Dimensionless (0–1) |
| Anoxic_Volume_Fraction | Anoxic zone volume fraction | Dimensionless (0–1) |
| Inf.TP | Influent total phosphorus | mg P/L |
| Inf.TN | Influent total nitrogen | mg N/L |
| Inf.NH4+-N | Influent ammonium nitrogen | mg N/L |
| Inf.COD | Influent chemical oxygen demand | mg/L |
| eff.TP | Effluent total phosphorus | mg P/L |
| eff.TN | Effluent total nitrogen | mg N/L |
| eff.NH4+-N | Effluent ammonium nitrogen | mg N/L |
| eff.COD | Effluent chemical oxygen demand | mg/L |

## Optional columns

- `Stage_ID`: experimental stage identifier. Use Module 01's `--use-stage-id` option only when complete stage identifiers have been independently verified against experimental records. The default workflow identifies operating blocks from the five operational and structural variables.
- `Q`: an optional original flow record, if available. It is not a required model input. The audit script separately derives nominal flow in L/h and L/d from the reactor volume (57.6 L) and HRT.

## Input conventions

- Use unique positive integer sample identifiers and unique dates, with identifiers increasing in chronological order. Dates must represent calendar days without nonzero time-of-day values or time-zone information.
- Use numeric observations and fractions, not percentages, for operating and structural variables. The sum of the anaerobic and anoxic volume fractions must be less than one for an eligible operating record.
- Represent unavailable measurements with blank cells. Do not substitute zeros for missing measurements or pre-impute values. Use recorded values rather than Excel formulas.
- Retain the original observation identities. Module 01 audits invalid values and flags statistical extremes; subsequent modules apply their own sample eligibility and training-only preprocessing rules. Missing effluent targets are not imputed.
- The published workflow uses study-specific physical screening rules and reference concentrations. Consult the scripts and manuscript before adapting the workflow to other datasets.

## Data access

The original experimental observations and data-derived intermediate files are not publicly available in this repository. Requests for access to the experimental data may be directed to the corresponding authors. This document provides the input schema only and does not contain individual experimental observations.
