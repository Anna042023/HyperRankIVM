# Sparse Joint Maintenance of Ranked Hypergraph Views and Dependent Aggregates

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-WAL-003B57?logo=sqlite&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Forecasting-EE4C2C?logo=pytorch&logoColor=white)
![Data](https://img.shields.io/badge/Data-Google%20Drive-34A853?logo=googledrive&logoColor=white)

HyperRankIVM maintains ranked hypergraph views and their dependent numerical aggregates as selected variable groups change. Rather than recompiling the entire view after each revision, it propagates signed group updates through pair-support counts, directed rankings, reciprocal neighborhoods and row factors. The downstream consumer evaluates a complete output using the current global neighborhood width.

## 🧩 Method Overview

The maintained query follows the operator order below:

```text
Selected groups → Signed pair counts → Top-b ranks → Reciprocal adjacency
                                                       ↓
Complete output ← Global-width evaluation ← Row factors and degrees
```

- **Exact maintenance semantics.** Integer co-membership counts preserve overlapping group contributions. Ranking uses descending support and ascending variable identifier, followed by symmetric closure and self membership.
- **Sparse reciprocal-frontier execution.** Signed changes identify rows requiring reranking. Changed directed choices identify the reciprocal edges to inspect and the numerical rows to refresh. Rebuilding remains available when revisions are dense.
- **Versioned factorized aggregation.** For each neighborhood, the distinct-neighbor sum, last-neighbor value and degree are retained. The padded mean can be evaluated at the new global width without reconstructing unchanged row factors. Feature revisions invalidate the corresponding numerical state.
- **Physical execution and request accounting.** SQLite count transactions, rank maintenance, consumer refresh and full output writes are measured separately. The file-backed experiment compares ordered and canonical support storage, dense state and direct sparse adjacency, with WAL checkpoint cost included.

For fixed projected values, the padded consumer evaluates

$$z_i(\kappa)=L_i+\frac{A_i-d_iL_i}{\kappa},\qquad \kappa=\max_i d_i.$$

Here $A_i$ is the sum of distinct neighbor values, $L_i$ is the value of the largest-identifier neighbor, and $d_i$ is the neighborhood degree. Changes in $\kappa$ can affect rows with unchanged adjacency. The factorized identity is exact in real arithmetic; floating-point checks use a tolerance.

## 📊 Datasets

The database experiments use six multivariate time-series datasets. The ETT datasets record electricity transformer measurements, Weather contains meteorological variables, and Electricity records hourly electricity consumption. The last column gives the number of candidate groups.

| Dataset | Frequency | Observations | Variables | Candidate groups |
|:--|:--|--:|--:|--:|
| ETTh1 | 1 hour | 17,420 | 7 | 56 |
| ETTh2 | 1 hour | 17,420 | 7 | 56 |
| ETTm1 | 15 minutes | 69,680 | 7 | 56 |
| ETTm2 | 15 minutes | 69,680 | 7 | 56 |
| Weather | 10 minutes | 52,696 | 21 | 1,540 |
| Electricity | 1 hour | 26,304 | 321 | 3,846 |

**Download:** [Google Drive](https://drive.google.com/file/d/1O_LcouRCdjqKRy3MD08057Hjka2k-9In/view?usp=drive_link).

Download the dataset archive and extract the CSV files into `datasets/`. The synthetic SQLite workloads do not require external datasets.

For chronological replay, the fitting prefix contains 8,640 observations for ETTh, 34,560 for ETTm, and 70% of the observations for Weather and Electricity. Four subsequent windows of 256 observations define group revisions. Candidate groups are constructed from pairs and triples on the smaller datasets and from bounded correlation neighborhoods on Electricity.

## 📂 Repository Structure

```text
📦 HyperRankIVM/
├── 📄 README.md
├── 📄 requirements.txt
├── 📄 .gitignore
├── 📁 datasets/
│   └── 📄 README.md
├── 📁 experiments/
│   ├── 📁 rank_maintenance/      # Support counts and ranked views
│   ├── 📁 policy_calibration/    # Execution policy calibration
│   │   ├── 🐍 run.py
│   │   ├── 🐍 analyze.py
│   │   ├── 📊 calibration_cases.csv
│   │   ├── 📊 calibration_timings.csv
│   │   └── 📄 model.json
│   ├── 📁 streaming_policy/       # Online policy selection
│   ├── 📁 frontier_replay/        # Structural update frontiers
│   ├── 📁 symmetric_storage/      # Canonical pair storage
│   └── 📁 sqlite_wal/             # File-backed SQLite execution
├── 📁 forecasting/
│   ├── 🐍 main.py
│   ├── 🐍 config.py
│   ├── 🐍 chronos_model.py        # Numerical consumer
│   ├── 🐍 hypergraph.py           # Hypergraph and mask construction
│   ├── 🐍 pairwise_causal.py
│   ├── 🐍 priors.py
│   ├── 🐍 variable_metadata.py
│   ├── 🐍 data_utils.py
│   ├── 🐍 train_eval.py
│   └── 📄 requirements.txt
└── 📁 tests/
    └── 🐍 test_neighbor_cache.py
```

Each experiment directory contains `run.py` and `analyze.py`. The policy calibration directory also stores the calibration inputs used by the streaming experiments.

## ⚙️ Installation

Run commands from the repository root. The SQLite experiments were configured for Python 3.13 and SQLite 3.46.1. A SQLite build with WAL and `dbstat` support is required for the file-backed experiment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\activate` instead of the `source` command. SQLite is provided by Python's `sqlite3` module.

## 🚀 Running the Database Experiments

### File-backed SQLite

```bash
python experiments/sqlite_wal/run.py
python experiments/sqlite_wal/analyze.py
```

The runner compares `full_dense`, `half_dense` and `half_direct` on four seeds, two repetitions and 50 updates per stream. It uses `synchronous=FULL`, WAL, 4096-byte pages and disabled automatic checkpointing. Every execution is checked against complete reconstruction. The analysis reports checkpoint-inclusive stream speedups and logical storage sizes; it does not measure device-level write traffic.

### Controlled rank maintenance and policy calibration

```bash
python experiments/rank_maintenance/run.py
python experiments/rank_maintenance/analyze.py

python experiments/policy_calibration/run.py
python experiments/policy_calibration/analyze.py
```

To reuse existing calibration parameters:

```bash
python experiments/policy_calibration/run.py --resume-calibrated
python experiments/policy_calibration/analyze.py
```

### Stateful policy and frontier comparisons

```bash
python experiments/streaming_policy/run.py
python experiments/streaming_policy/analyze.py

python experiments/frontier_replay/run.py
python experiments/frontier_replay/analyze.py
```

These drivers read the calibration files in `policy_calibration/`. The frontier comparison varies the distribution of revisions at matched churn, separating group-change density from affected neighborhood coverage.

### Symmetric support storage

The counterfactual phase measures both physical plans from the same prestate. Calibrate the selector before replaying held-out streams. The commands below use a POSIX shell.

```bash
# Remove previous outputs because this runner appends records.
rm -f experiments/symmetric_storage/counterfactual.csv experiments/symmetric_storage/streams.csv
for seed in 101 202 303 404; do
    python experiments/symmetric_storage/run.py cf "$seed"
done
python experiments/symmetric_storage/run.py cal
for seed in 303 404; do
    for layout in C D; do
        python experiments/symmetric_storage/run.py stream "$seed" "$layout"
    done
done
python experiments/symmetric_storage/analyze.py
```

The runners generate CSV/JSON records in their respective directories; the analysis scripts generate summary tables and plots. Run in a writable checkout. Repeated measurements depend on hardware, OS, SQLite version and storage.

## 🔮 Forecasting Application

The `forecasting/` directory implements group construction, semantic and ontological priors, and hypergraph-aware forecasting. The neighbor-index cache tracks tensor identity and mutation version.

Install the optional application dependencies separately:

```bash
python -m pip install -r forecasting/requirements.txt
python forecasting/main.py --help
```

Train the forecasting model on ETTh1:

```bash
python forecasting/main.py --data_root ./datasets --dataset ETTh1 \
    --lookback 96 --horizon 96 --device cpu --seed 11 \
    --save_dir ./outputs/ETTh1 --disable_bert --disable_gpt2
```

For pretrained semantic embeddings, omit the two disable flags and supply `--bert_local_path` and `--gpt2_local_path` to local model directories, or use `--disable_local_files_only` to permit model downloads. The application uses hashed fallback embeddings when encoders are disabled or unavailable. `--run_all_horizons` runs the configured forecasting horizons. The database experiments do not need PyTorch or pretrained language models.

The cache regression test requires PyTorch:

```bash
python -m unittest discover -s tests
```

## 📈 Experimental Results

| Evaluation | Result reported in the paper |
|:--|:--|
| Structural operator comparison | 400 matched timings |
| Serial SQLite-to-consumer requests | 144 requests across 12 conditions |
| Sparse-threshold vs. dense-state threshold | 1.168× geometric mean speedup of condition medians |
| Fixed-model CPU forecast agreement | 16,515,072 identical forecast values |

The included benchmark scripts cover controlled structural updates, policy selection, symmetric storage and file-backed SQLite execution. The six-dataset replay drivers, historical request traces and fixed-model checkpoints are not included; reproducing the corresponding paper results requires these additional artifacts. The forecasting entry point trains the application model separately. The database prototype supports serial execution.
