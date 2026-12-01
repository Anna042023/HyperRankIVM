# HyperRankIVM

**Sparse Joint Maintenance of Ranked Hypergraph Views and Dependent Aggregates**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-WAL-003B57?logo=sqlite&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Forecasting-EE4C2C?logo=pytorch&logoColor=white)
![Data](https://img.shields.io/badge/Data-Google%20Drive-34A853?logo=googledrive&logoColor=white)

Anna Wang, Chao Zhang, Wentao Li, and Deyu Li

HyperRankIVM maintains ranked hypergraph views and their dependent numerical aggregates as selected variable groups change. Rather than recompiling the entire view after each revision, it propagates signed group updates through pair-support counts, directed rankings, reciprocal neighborhoods and row factors. The downstream consumer evaluates a complete output using the current global neighborhood width.

## 🧩 Method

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

The database evaluation in the manuscript uses the following six sequential datasets (Table 3). Group counts refer to the candidate relations in that evaluation, not the number of selected groups.

| Dataset | Frequency | Observations | Variables | Candidate groups |
|:--|:--|--:|--:|--:|
| ETTh1 | 1 hour | 17,420 | 7 | 56 |
| ETTh2 | 1 hour | 17,420 | 7 | 56 |
| ETTm1 | 15 minutes | 69,680 | 7 | 56 |
| ETTm2 | 15 minutes | 69,680 | 7 | 56 |
| Weather | 10 minutes | 52,696 | 21 | 1,540 |
| Electricity | 1 hour | 26,304 | 321 | 3,846 |

**Download:** [Google Drive](https://drive.google.com/file/d/1O_LcouRCdjqKRy3MD08057Hjka2k-9In/view?usp=drive_link).

Download the dataset archive and extract the required CSV files into `datasets/`. The link is shared with the original forecasting application and may contain additional benchmarks. Traffic and M4 are not among the six database replay datasets above. The synthetic SQLite experiments generate their workloads internally and do not require these downloads.

In the paper's chronological replay, the training prefixes contain 8,640 hourly ETT rows, 34,560 minute ETT rows, or the first 70% of Weather/Electricity rows. Four subsequent windows of 256 observations define revisions. Small datasets enumerate pairs and triples; Electricity uses bounded candidates from training-prefix correlations. This is the database replay protocol, distinct from the source forecasting training split.

## 📂 Repository structure

```text
HyperRankIVM/
├── README.md
├── requirements.txt
├── .gitignore
├── datasets/
│   └── README.md
├── experiments/
│   ├── rank_maintenance/      # Count/rank reference and controlled replay
│   ├── policy_calibration/    # Calibrated execution policies and inputs
│   ├── streaming_policy/      # Stateful online policy comparison
│   ├── frontier_replay/       # Concentrated and dispersed revisions
│   ├── symmetric_storage/    # Canonical pairs and matched plan replay
│   └── sqlite_wal/           # File-backed SQLite and direct adjacency
├── forecasting/
│   ├── main.py               # Source forecasting application entry point
│   ├── config.py
│   ├── chronos_model.py      # Hypergraph-aware numerical consumer
│   ├── hypergraph.py         # Group selection and mask compilation
│   ├── pairwise_causal.py
│   ├── priors.py
│   ├── variable_metadata.py
│   ├── data_utils.py
│   ├── train_eval.py
│   └── requirements.txt
└── tests/
    └── test_neighbor_cache.py
```

Each experiment directory contains `run.py` and `analyze.py`. The calibration directory also contains the supplied calibration cases, timings and fitted model parameters required by the online policy drivers. These are inputs, not fresh evaluation results.

## ⚙️ Installation

Run commands from the repository root. The SQLite experiments use Python 3.13; the supplied numerical environment uses SQLite 3.46.1. A SQLite build with WAL and `dbstat` support is required for the file-backed experiment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\activate` instead of the `source` command. SQLite is provided by Python's `sqlite3` module.

## 🚀 Running the database experiments

### File-backed SQLite (Table 9 protocol)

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

To use the supplied calibration instead of fitting again:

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

## 🔮 Forecasting application

The `forecasting/` directory retains the source long-term forecasting application underlying the paper's group construction and numerical consumer. Its neighbor-index cache includes tensor identity and mutation version. It is not the historical fixed-model database integration harness.

Install the optional application dependencies separately:

```bash
python -m pip install -r forecasting/requirements.txt
python forecasting/main.py --help
```

Example source-model training (not a reproduction of the paper's fixed-checkpoint experiment):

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

## 📈 Results and reproducibility

The manuscript reports a 1.168× geometric mean of condition-median speedups across 144 matched Electricity-based serial requests and exact agreement of 16,515,072 forecast values under common CPU execution. Those are paper-reported results. The supplied archive does not contain the original six-dataset replay programs, all historical operator/request drivers, raw historical timings, fixed checkpoints or pointwise forecasts. Consequently, the historical results cannot be independently reproduced from this repository alone, even after downloading the datasets.

The included synthetic drivers are separate experiments. They cover count/rank maintenance, policy calibration, frontier-sensitive replay, symmetric storage and file-backed SQLite execution. The original WAL experiment reports 1.156× and 1.241× checkpoint-inclusive geometric-mean stream speedups for half/dense and half/direct relative to full/dense, respectively. Fresh runs may produce different latency ratios. The source forecasting code supports application-level training; it does not substitute for the missing historical integration harness. The prototype is serial and does not claim atomic publication across concurrent SQL and tensor readers.

## 📚 Citation

```bibtex
@article{wang2027hyperrankivm,
  title   = {Sparse Joint Maintenance of Ranked Hypergraph Views and Dependent Aggregates},
  author  = {Wang, Anna and Zhang, Chao and Li, Wentao and Li, Deyu},
  year    = {2027},
  note    = {Manuscript}
}
```
