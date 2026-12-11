# Computational workflow

## Software environment

The original analysis was conducted on Windows using Python 3.8.20. The direct dependencies and their recorded versions are listed in `requirements.txt`. This file is not a complete environment lockfile. The package installation and command sequence below have not been tested in a newly created environment.

After activating an appropriate Python environment, run the following from the repository root:

```powershell
python --version
python -m pip install -r requirements.txt
```

## Project layout

```text
project_root/
  scripts/
    01_data_audit.py
    ...
    12_result_audit.py
  docs/
    DATA_FORMAT.md
    WORKFLOW.md
  requirements.txt
  README.md
  .gitignore
  数据总表.xlsx       # required locally; not distributed
  outputs/           # generated locally; not distributed
```

The source scripts retain the original study's default Windows paths and file names. Use the command-line arguments below to specify a different project location without editing the scripts. Keep the workbook name and the `scripts/` and `outputs/` directory structure because downstream modules check these paths and file fingerprints.

## Execution order

The following example uses Windows PowerShell. Open a terminal in the repository root, place the authorized input workbook there, and execute each command in sequence after the preceding module has successfully completed. The commands use the original default analysis settings, without smoke-test or attachment-review modes.

```powershell
$root = (Get-Location).Path

python scripts/01_data_audit.py --input "$root/数据总表.xlsx" --output-dir "$root/outputs/01_data_audit" --sheet Sheet1
python scripts/02_preprocessing.py --input-dir "$root/outputs/01_data_audit" --output-dir "$root/outputs/02_preprocessing"
python scripts/03_nested_validation.py --input-dir "$root/outputs/02_preprocessing" --audit-dir "$root/outputs/01_data_audit" --preprocessing-script "$root/scripts/02_preprocessing.py" --output-dir "$root/outputs/03_nested_validation"
python scripts/04_ablation_baseline.py --root "$root"
python scripts/05_model_freeze.py --root "$root"
python scripts/06_generalization_ad.py --root "$root"
python scripts/07_prediction_uncertainty.py --root "$root"
python scripts/08_model_interpretation.py --root "$root"
python scripts/09_conditional_response.py --root "$root"
python scripts/10_TP_risk_classification.py --root "$root"
python scripts/11_risk_stratification.py --root "$root"
python scripts/12_result_audit.py --root "$root"
```

Check the exit status and generated manifest after each module. Stop if a module fails or its audit status indicates a problem. Modules with extensive model fitting, interpretation or resampling may require substantial computational resources and disk space. The available command-line options can be inspected with `--help` in the required Python environment.

## Module responsibilities

| Module | Analysis |
| --- | --- |
| 01 | Raw data auditing, cleaning, descriptive statistics and operating-condition analysis |
| 02 | Historical feature construction, missing-value treatment evaluation and temporal split preparation |
| 03 | Nested temporal validation and predictive model selection |
| 04 | Feature ablation, historical baseline comparisons and statistical inference |
| 05 | Full-data model selection, freezing and reproducibility checks |
| 06 | Temporal generalization and applicability domain analysis |
| 07 | Temporally calibrated prediction intervals and uncertainty evaluation |
| 08 | Model interpretation and feature contribution stability |
| 09 | Conditional responses under historical data support |
| 10 | Total phosphorus exceedance classification and probability calibration |
| 11 | Risk stratification and reliability evaluation |
| 12 | Final audit and manuscript evidence consolidation |

## Output integrity

Modules 01–11 are distributed unchanged. The public version of Module 12 omits two internal manuscript-preparation worksheets; the numerical auditing routines are unchanged. Module 12 has a distinct public version identifier and SHA-256 fingerprint, and any newly generated audit manifest records the actual public script. The public audit workbook will therefore differ from the original internal workbook.

- Retain all locally generated outputs, manifests, model artifacts and detail files for downstream analysis. Do not rename or manually modify these files between modules.
- The workflow uses SHA-256 file fingerprints and other integrity checks. Changing source scripts or input files can invalidate previously generated artifacts. Rerun the affected modules and downstream analyses when necessary; do not bypass the checks.
- Module 12 is a study-specific audit of the original 696-day sequence, including fixed temporal windows. The scripts are not an unrestricted, general-purpose pipeline for arbitrary datasets.
- Load only trusted, locally generated model files. Do not load serialized model files obtained from unknown sources.
- Standalone scripts for preparing the final manuscript and supplementary figures are not included. Some of the analysis modules generate their own diagnostic figures.

## Reproducibility scope

The repository provides computational analysis source code, not the underlying experimental dataset, fitted models, or original output files. Reproduction of the original numerical results requires authorized access to the experimental dataset and an appropriate software environment. Full reproduction from the public repository alone is therefore not possible.
