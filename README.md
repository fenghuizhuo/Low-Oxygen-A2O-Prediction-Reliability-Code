# Reliability of machine learning-based effluent prediction and total phosphorus exceedance identification in a predominantly low-oxygen A2/O process

## Overview

This repository contains the computational analysis source code associated with the manuscript of the same title. The study evaluates pollutant-specific incremental predictive value, information dependence, model applicability, conditional responses, prediction uncertainty, and total phosphorus exceedance identification.

## Computational workflow

| Module | Description |
| --- | --- |
| 01 | Data audit and operating-condition analysis |
| 02 | Data preprocessing and feature construction |
| 03 | Nested temporal validation |
| 04 | Feature ablation and baseline comparisons |
| 05 | Final model selection and freezing |
| 06 | Generalization and applicability domain analysis |
| 07 | Prediction uncertainty and prediction intervals |
| 08 | Model interpretation and stability analysis |
| 09 | Conditional response analysis |
| 10 | Total phosphorus exceedance classification |
| 11 | Risk stratification and reliability assessment |
| 12 | Final result auditing and evidence consolidation |

## Repository structure

- [`scripts/`](scripts/): analysis modules 01–12.
- [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md): input workbook schema and data conventions.
- [`docs/WORKFLOW.md`](docs/WORKFLOW.md): software environment, execution commands, module dependencies and output integrity.
- [`requirements.txt`](requirements.txt): recorded versions of the direct Python dependencies.

## Installation and execution

The original analysis used Windows and Python 3.8.20. In an appropriate Python environment, install the recorded direct dependencies:

```powershell
python -m pip install -r requirements.txt
```

With authorized access to the required experimental dataset, execute Modules 01–12 in sequence following the [workflow instructions](docs/WORKFLOW.md). The package installation and full workflow have not been tested in a newly created environment.

## Code version and scope

Modules 01–11 are distributed unchanged from the original analysis. The public version of Module 12 omits two internal manuscript-preparation worksheets; its numerical auditing routines are unchanged. Module 12 has a separate public version identifier and file fingerprint. Its generated audit workbook and manifest will differ from the original internal versions. Standalone scripts for producing the final manuscript and supplementary figures are not included.

## Data availability

The experimental data supporting this study are maintained as internal laboratory research records and are not publicly available in this repository. Requests for access to the data may be directed to the corresponding authors. The original dataset, data-derived intermediate files, and fitted models are not distributed here. Reproducing the original numerical results requires authorized access to the dataset and a suitable software environment.

## Citation

Please cite the associated manuscript when referring to this analysis in academic research. Publication information will be updated when available.
