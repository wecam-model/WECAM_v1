# WECAM _v1

The Water–Energy–Carbon Analysis Model calculates water-related energy use and greenhouse gas emissions in China. It covers 31 provincial regions for 2002–2023 and six future scenarios for 2024–2060. The future scenarios combine BAU, NDC and CN energy pathways with REF and WS water policies.

## Installation

The reference environment is Python 3.13.1. Install the pinned dependencies from the project directory:

```bash
python -m pip install -r requirements-lock.txt
```

The model runs as ordinary Python code in a terminal, an editor or an IDE. Input paths are relative to the project directory. Moving the project to another drive or a directory containing spaces does not require changes to the source code.

## Select an analysis

Set `analysis` near the top of `configs/default.yaml`, then run `run.py`:

```yaml
analysis: historical
```

```bash
python run.py
```

| Analysis | Calculation steps |
|---|---|
| `historical` | Historical deterministic inventory |
| `historical_mc` | Historical inventory followed by historical uncertainty |
| `future` | Six deterministic future scenarios |
| `future_mc` | Six deterministic scenarios followed by paired future uncertainty |
| `attribution` | 2060 measure attribution using a completed paired future result |

An optional command-line argument overrides the selected analysis:

```bash
python run.py --analysis historical_mc
python run.py --analysis future
python run.py --analysis future_mc
python run.py --analysis attribution
```

Check inputs or inspect the planned steps without generating results:

```bash
python run.py --check
python run.py --analysis future_mc --dry-run
python run.py --list-scenarios
```

Each calculation writes to a new `run_001`, `run_002`, … directory in its output group. Previous results are retained. To reuse an existing deterministic future run or choose a particular paired run:

```bash
python run.py --analysis future_mc --deterministic-output outputs/future/run_001
python run.py --analysis attribution --source outputs/future_mc/run_001
```

Historical and future uncertainty each use 10,000 draws and seed 42.

## Project layout

| Directory | Contents |
|---|---|
| `configs/` | Analysis selection, scenario endpoints and execution settings |
| `parameters/` | Constants, numerical bounds and uncertainty multipliers |
| `data/historical/` | Historical activities, activity components, parameter values and carrier shares |
| `data/future/` | Prepared activities, energy pathways and shared water-service inputs |
| `data/manufacturing/` | Province–industry manufacturing baseline parameters |
| `data/schema/` | Process, province and region-set definitions |
| `src/wecam/` | Model calculations and the analysis controller |
| `src/wecam/data_io/` | CSV, compressed-CSV and result-file handling |
| `outputs/` | Results generated during execution |

Sources and data-processing methods are described in the manuscript and its Supplementary Information.

## Results

| Output group | Principal results |
|---|---|
| `historical/` | Annual, stage, process and provincial inventories |
| `historical_mc/` | Historical uncertainty summaries, draws, convergence and sensitivity |
| `future/` | `national_six.csv`, `comparison2060.csv`, provincial effects and the `shared/` water ledger |
| `future_mc/` | `uncertainty_summary.csv`, `sample_national.npz`, paired draws and sensitivity |

Result tables contain the numerical outputs and their process, location, time and unit fields.

## Citation and licence

Author: Mengjie Yang. Software citation information is in `CITATION.cff`. The software is distributed under the Apache License, Version 2.0. See `LICENSE` and `NOTICE`.
