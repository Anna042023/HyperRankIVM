# CHRONOS: Causal Hypergraph Reasoning with Ontological Networks and Overarching Semantic Priors for Time Series Forecasting

<img src="https://img.shields.io/badge/Dataset-Public-green" alt="Dataset">

This repository contains the official implementation of the paper **CHRONOS: Causal Hypergraph Reasoning with Ontological Networks and Overarching Semantic Priors for Time Series Forecasting**.

## 📝 Method Overview

CHRONOS is a mechanism‑level framework for time series forecasting that integrates causal hypergraph learning with domain semantic priors. It addresses three core challenges: distinguishing causal drivers from spurious correlations, capturing high‑order multivariate interactions, and exploiting metadata semantics for structural guidance. The framework consists of three synergistic core modules:  

- **Causal Hypergraph Construction:**  
   Formalises causal mechanism groups as minimal jointly sufficient variable sets and proves that hypergraphs uniquely encode such structures, which pairwise DAGs cannot. A proxy joint intervention principle estimates group effects via masked forecasting shifts, enabling causal hypergraph discovery from purely observational data.  

- **Ontological & Semantic Prior Integration:**  
   Incorporates domain‑specific ontological graphs and LLM‑derived semantic embeddings as structural priors. These priors prune the candidate hyperedge search space, improve interpretability, and inject domain knowledge into the causal learning process.  

- **Locality‑Preserving Counterfactual Forecasting:**  
   Implements a hypergraph‑aware masked attention mechanism that ensures intervention effects propagate only through relevant causal hyperedges. This allows counterfactual reasoning under hypothetical interventions while maintaining faithfulness to the learned causal structure.

![Method Overview](CHRONOS.png)

## 💾 Datasets

Statistical summary of experimental datasets.

| Dataset | Frequency | Dimension | Horizon |
|:-------:|:---------:|:---------:|:-------:|
| ETTh1 | 1 hour | 7 | {96, 192, 336, 720} |
| ETTh2 | 1 hour | 7 | {96, 192, 336, 720} |
| ETTm1 | 15 minutes | 7 | {96, 192, 336, 720} |
| ETTm2 | 15 minutes | 7 | {96, 192, 336, 720} |
| Weather | 10 minutes | 21 | {96, 192, 336, 720} |
| Electricity | 1 hour | 321 | {96, 192, 336, 720} |
| Traffic | 1 hour | 862 | {96, 192, 336, 720} |
| M4-Hourly | 1 hour | 1 | 48 |
| M4-Daily | 1 day | 1 | 14 |
| M4-Weekly | 1 week | 1 | 13 |
| M4-Monthly | 1 month | 1 | 18 |
| M4-Quarterly | 3 months | 1 | 8 |
| M4-Yearly | 1 year | 1 | 6 |

The above datasets are available on [Google Drive](https://drive.google.com/file/d/1O_LcouRCdjqKRy3MD08057Hjka2k-9In/view?usp=drive_link).


## 📈 Key Results

CHRONOS consistently achieves state‑of‑the‑art performance across a wide range of forecasting benchmarks:  

* **Long‑term forecasting:** Best MAE (0.255) and MSE (0.162) on Electricity; top results on ETTh1, ETTh2, ETTm2, Weather, and Traffic.
  
* **Short‑term forecasting (M4):** Lowest MASE (1.586) and OWA (0.799), outperforming strong LLM‑based and Transformer baselines.
  
* **Ultra‑long‑range forecasting:** Average MAE reduction of 2.6% and MSE reduction of 3.8% over the best baseline (PatchTST) on ETT datasets.
  
* **Few‑shot and zero‑shot scenarios:** Robustness under limited training data and cross‑domain transfer, demonstrating the advantage of causal over correlational learning.

## 🚀 Usage  

### Environment Setup  
The code is built with Python 3.8 and PyTorch. Use the following commands to set up the environment:  

```
conda create -n chronos python=3.8
conda activate chronos
pip install -r requirements.txt
```

### Running Experiments  
To reproduce the long‑term and ultra-long-range forecasting experiments, execute:  

```
python main.py --data_root /data/xxx/datasets
-dataset ETTh1 --device cuda:0
--run_all_horizons
```

To reproduce the short‑term forecasting experiments, execute:  

```
bash run_m4.sh
```

To reproduce the few-shot forecasting experiments, execute:  

```
bash run_few_shot.sh
```

To reproduce the zero-shot forecasting experiments, execute:  

```
bash run_zero_shot.sh
```

## 📁 Code Structure  
```                   
|
├── README.md                                     # Project description and running instructions
├── requirements.txt                              # Python environment dependencies
├── CHRONOS.png                                   # Method framework diagram
|
├── long/                                         # Long-term forecasting experiments
|   ├── chronos_model.py                          # CHRONOS forecasting model
|   ├── config.py                                 # Long-term experiment configuration
|   ├── data_utils.py                             # Dataset loading and preprocessing
|   ├── hypergraph.py                             # Causal hypergraph construction
|   ├── main.py                                   # Long-term experiment entry
|   ├── pairwise_causal.py                        # Pairwise causal graph learning
|   ├── priors.py                                 # Ontology and semantic prior construction
|   ├── train_eval.py                             # Training and evaluation pipeline
|   └── variable_metadata.py                      # Variable description and metadata
|
├── short/                                        # Short-term forecasting experiments on M4
|   ├── chronos_model.py                          # CHRONOS forecasting model
|   ├── config.py                                 # Short-term experiment configuration
|   ├── data_utils.py                             # M4 data loading and preprocessing
|   ├── hypergraph.py                             # Causal hypergraph construction
|   ├── main.py                                   # Short-term experiment entry
|   ├── metrics.py                                # M4 evaluation metrics
|   ├── pairwise_causal.py                        # Pairwise causal graph learning
|   ├── priors.py                                 # Ontology and semantic prior construction
|   ├── run_m4.sh                                 # Shell script for M4 experiments
|   ├── statistical.py                            # Statistical forecasting baselines / helpers
|   ├── train_eval.py                             # Training and evaluation pipeline
|   └── variable_metadata.py                      # Variable description and metadata
|
├── ultra/                                        # Ultra-long-range forecasting experiments
|   ├── chronos_model.py                          # CHRONOS forecasting model
|   ├── config.py                                 # Ultra experiment configuration
|   ├── data_utils.py                             # Dataset loading and preprocessing
|   ├── hypergraph.py                             # Causal hypergraph construction
|   ├── main.py                                   # Ultra experiment entry
|   ├── pairwise_causal.py                        # Pairwise causal graph learning
|   ├── priors.py                                 # Ontology and semantic prior construction
|   ├── train_eval.py                             # Training and evaluation pipeline
|   └── variable_metadata.py                      # Variable description and metadata
|
├── few_shot/                                     # Few-shot forecasting experiments
|   ├── chronos_model.py                          # CHRONOS forecasting model
|   ├── config.py                                 # Few-shot experiment configuration
|   ├── data_utils.py                             # Dataset loading and preprocessing
|   ├── hypergraph.py                             # Causal hypergraph construction
|   ├── main.py                                   # Few-shot experiment entry
|   ├── pairwise_causal.py                        # Pairwise causal graph learning
|   ├── priors.py                                 # Ontology and semantic prior construction
|   ├── run_few_shot.sh                           # Shell script for few-shot experiments
|   ├── train_eval.py                             # Training and evaluation pipeline
|   └── variable_metadata.py                      # Variable description and metadata
|
└── zero_shot/                                    # Zero-shot forecasting experiments
    ├── chronos_model.py                          # CHRONOS forecasting model
    ├── config.py                                 # Zero-shot experiment configuration
    ├── data_utils.py                             # Dataset loading and preprocessing
    ├── hypergraph.py                             # Causal hypergraph construction
    ├── main.py                                   # Zero-shot experiment entry
    ├── pairwise_causal.py                        # Pairwise causal graph learning
    ├── priors.py                                 # Ontology and semantic prior construction
    ├── run_zero_shot.sh                          # Shell script for zero-shot experiments
    ├── train_eval.py                             # Training and evaluation pipeline
    ├── variable_metadata.py                      # Variable description and metadata
    └── zero_shot_train_eval.py                   # Zero-shot-specific training and evaluation
```

## Main changes in this revision

| Main change | Concrete clarification and its significance |
| --- | --- |
| **Clarify the forecasting contribution** | Positions the implemented method as metadata-guided predictive grouping. Distinguishes minimal intervention sensitivity, structural-parent sets and functional interactions, and states the extra assumptions needed for a causal interpretation. [M; S; C] |
| **Specify construction rules** | Documents exhaustive small-N candidates, the long configuration's neighbor limit of **10**, window-mean masking, two normalization steps, edge-count selection and fixed-graph forecasting. Separates ETT metadata from training-derived Electricity/Traffic graphs. [C] |
| **Separate selection from propagation** | Explains why the channel-separable proxy gives an additive score under common batches and masks, and how selected groups become a symmetric forecasting adjacency. Identifies controls for interaction scoring and hyperedge-specific propagation. [C] |
| **Quantify where forecasting improves** | Retains all six result tables and horizon breakdowns. Few-shot reductions against CVC are **8.1869% MAE / 13.0513% MSE** by ratios of means. Removing grouping raises all eight ablation errors by **1.59%–5.06%**. [M; S] |
| **Check aggregate arithmetic** | Separates two averaging conventions. PatchTST/ETTm1 horizon MSEs average **0.50825**, versus the printed **0.535**. Shows how this conflict affects ultra-long summaries and identifies the unresolved basis of the supplement's **5.3%** statement. [M; S] |
| **Trace M4 sources and evaluation** | Verifies original Time-LLM OWA **0.859** versus the submitted **0.941**. Separately documents the **0.799/0.891** conflict, CVC source status, Naive2 construction and aggregation, with the records needed for reconciliation. [T; M4; M; C] |
| **Account for objectives and full costs** | Records default `beta_cf=0.0` and the fixed-score regularizer's absent forecast-parameter gradient. Accounts separately for prior extraction, graph construction, forecast training and inference, including retained state and peak memory. [C] |
| **Define follow-up evidence** | Provides nine controlled evaluation protocols, each with a target, comparison and required outputs, covering recovery, propagation, replacements, ontology, objectives, scorer fidelity, M4, uncertainty and efficiency. |

## Forecasting results and numerical interpretation

The six result tables below reproduce the submitted main paper [M]. MAE and MSE occupy separate metric positions within each cell. Every additional percentage is calculated from the displayed values. Positive reduction means a lower CHRONOS error: `100 × (baseline − CHRONOS) / baseline`. The ratio of mean errors and the mean of individual relative reductions are reported separately because they use different weights. Comparisons use the three-decimal precision in the source tables.

The detailed horizon analysis uses supplementary Tables 8–11 [S]. The dataset/task average is a summary of those horizons, while the ablation table has its own setting. Formula consistency and source-record questions are discussed at the relevant results rather than repeated after each row.

### Long-term forecasting

Source: [M], Table 1. Cells are **MAE / MSE**, averaged over horizons 96, 192, 336 and 720.

| Method | ETTh1 | ETTh2 | ETTm1 | ETTm2 | Weather | Electricity | Traffic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CHRONOS | 0.423 / 0.434 | 0.399 / 0.366 | 0.390 / 0.389 | 0.329 / 0.269 | 0.268 / 0.240 | 0.255 / 0.162 | 0.266 / 0.398 |
| CVC | 0.455 / 0.464 | 0.402 / 0.363 | 0.399 / 0.381 | 0.331 / 0.271 | 0.267 / 0.234 | 0.260 / 0.164 | 0.268 / 0.400 |
| S2IP-LLM | 0.465 / 0.472 | 0.411 / 0.367 | 0.412 / 0.374 | 0.348 / 0.278 | 0.270 / 0.232 | 0.266 / 0.168 | 0.300 / 0.418 |
| Time-LLM | 0.474 / 0.482 | 0.418 / 0.375 | 0.415 / 0.382 | 0.362 / 0.294 | 0.280 / 0.241 | 0.270 / 0.170 | 0.304 / 0.420 |
| OFA | 0.470 / 0.486 | 0.422 / 0.388 | 0.419 / 0.387 | 0.357 / 0.286 | 0.282 / 0.247 | 0.272 / 0.173 | 0.308 / 0.426 |
| Autoformer | 0.531 / 0.577 | 0.483 / 0.459 | 0.561 / 0.641 | 0.403 / 0.354 | 0.398 / 0.349 | 0.337 / 0.221 | 0.397 / 0.646 |
| FEDformer | 0.501 / 0.516 | 0.447 / 0.472 | 0.491 / 0.489 | 0.380 / 0.330 | 0.299 / 0.271 | 0.305 / 0.199 | 0.394 / 0.627 |
| iTransformer | 0.492 / 0.515 | 0.436 / 0.403 | 0.436 / 0.396 | 0.354 / 0.289 | 0.275 / 0.235 | 0.261 / 0.167 | 0.276 / 0.402 |
| PatchTST | 0.501 / 0.525 | 0.438 / 0.432 | 0.432 / 0.403 | 0.361 / 0.294 | 0.350 / 0.318 | 0.308 / 0.210 | 0.308 / 0.395 |
| DLinear | 0.485 / 0.506 | 0.541 / 0.438 | 0.417 / 0.392 | 0.372 / 0.336 | 0.306 / 0.252 | 0.279 / 0.175 | 0.326 / 0.452 |
| TimesNet | 0.496 / 0.543 | 0.492 / 0.493 | 0.456 / 0.431 | 0.362 / 0.316 | 0.299 / 0.271 | 0.305 / 0.199 | 0.351 / 0.638 |
| LightTS | 0.520 / 0.567 | 0.544 / 0.618 | 0.474 / 0.438 | 0.475 / 0.444 | 0.326 / 0.272 | 0.335 / 0.236 | 0.409 / 0.640 |

#### Dataset/task comparisons against CVC

| Dataset/task | CHRONOS MAE / MSE | CVC MAE / MSE | MAE reduction | MSE reduction |
| --- | --- | --- | --- | --- |
| ETTh1 | 0.423 / 0.434 | 0.455 / 0.464 | +7.03% | +6.47% |
| ETTh2 | 0.399 / 0.366 | 0.402 / 0.363 | +0.75% | -0.83% |
| ETTm1 | 0.390 / 0.389 | 0.399 / 0.381 | +2.26% | -2.10% |
| ETTm2 | 0.329 / 0.269 | 0.331 / 0.271 | +0.60% | +0.74% |
| Weather | 0.268 / 0.240 | 0.267 / 0.234 | -0.37% | -2.56% |
| Electricity | 0.255 / 0.162 | 0.260 / 0.164 | +1.92% | +1.22% |
| Traffic | 0.266 / 0.398 | 0.268 / 0.400 | +0.75% | +0.50% |

Across the 14 dataset-metric columns, CHRONOS has 9 strictly lowest printed values, 0 ties for the lowest value, and 5 columns favoring another listed method. This comparison uses the lowest listed baseline separately in each column, so the reference envelope is a descriptive benchmark profile.

The largest long-term MAE reduction against CVC is on ETTh1: 0.455 to 0.423, or **7.03%**. Electricity changes from 0.260 to 0.255, or **1.92%**. CHRONOS improves MAE over CVC on **6/7** datasets. Weather favors CVC in both metrics, and several MSE columns favor a different baseline. The differences motivate a setting-specific account of the grouping prior's value.

### M4 short-term forecasting

Source: [M], Table 2. Cells are **sMAPE / MASE / OWA**. Others combines Weekly, Daily and Hourly series. The original scores are retained here so that the metric-consistency analysis can be followed directly.

| Method | Yearly | Quarterly | Monthly | Others | Average |
| --- | --- | --- | --- | --- | --- |
| CHRONOS | 13.350 / 2.971 / 0.782 | 10.415 / 1.224 / 0.998 | 13.145 / 0.949 / 0.788 | 4.261 / 3.070 / 0.995 | 12.093 / 1.586 / 0.891 |
| CVC | 13.398 / 3.089 / 0.806 | 10.147 / 1.192 / 0.972 | 13.120 / 0.958 / 0.879 | 4.731 / 3.224 / 1.006 | 12.051 / 1.618 / 0.916 |
| S2IP-LLM | 13.452 / 3.118 / 0.812 | 10.384 / 1.247 / 0.931 | 13.182 / 0.984 / 0.918 | 4.829 / 3.271 / 1.026 | 12.155 / 1.652 / 0.902 |
| Time-LLM | 13.792 / 3.152 / 0.829 | 10.712 / 1.302 / 0.962 | 13.456 / 1.162 / 0.971 | 5.002 / 3.441 / 1.069 | 12.452 / 1.767 / 0.941 |
| OFA | 15.168 / 3.612 / 0.932 | 10.635 / 1.276 / 0.951 | 12.294 / 1.026 / 0.944 | 6.162 / 4.143 / 1.276 | 12.250 / 1.837 / 0.960 |
| Autoformer | 14.022 / 3.178 / 0.838 | 11.374 / 1.389 / 1.026 | 13.998 / 1.069 / 1.018 | 5.518 / 3.892 / 1.201 | 12.950 / 1.772 / 0.988 |
| FEDformer | 14.068 / 3.071 / 0.827 | 11.142 / 1.368 / 0.999 | 14.446 / 1.172 / 1.054 | 7.186 / 4.073 / 1.406 | 13.203 / 1.801 / 1.006 |
| iTransformer | 13.689 / 3.129 / 0.821 | 10.386 / 1.246 / 0.923 | 13.114 / 0.991 / 0.921 | 4.806 / 3.256 / 1.023 | 12.176 / 1.657 / 0.904 |
| PatchTST | 13.514 / 3.041 / 0.808 | 10.406 / 1.266 / 0.933 | 12.991 / 0.986 / 0.914 | 4.978 / 3.371 / 1.061 | 12.090 / 1.645 / 0.902 |
| DLinear | 17.012 / 4.318 / 1.036 | 12.184 / 1.338 / 1.121 | 13.548 / 1.053 / 0.971 | 6.736 / 4.981 / 1.504 | 13.677 / 2.069 / 1.049 |
| TimesNet | 15.428 / 3.592 / 0.987 | 10.496 / 1.253 / 0.934 | 13.547 / 1.054 / 0.972 | 6.722 / 4.538 / 1.454 | 12.906 / 1.860 / 0.990 |
| LightTS | 14.286 / 3.139 / 0.934 | 11.403 / 1.326 / 1.014 | 14.046 / 1.069 / 0.995 | 15.914 / 11.463 / 3.503 | 13.560 / 2.126 / 1.111 |

#### M4 consistency and source reconciliation

The contribution summary on main-paper page 2 gives **0.799**, while Table 2 and the results discussion give **0.891**. The abstract itself contains no OWA number. Correcting the summary requires a single result provenance and evaluator definition across the affected passages.

For Quarterly, CVC has sMAPE **10.147** and MASE **1.192**, compared with **10.384** and **1.247** for S2IP-LLM. Both component errors favor CVC, yet its OWA is **0.972**, above **0.931**. With common positive Naive2 denominators, OWA is an increasing weighted sum of these two component errors. That ordering cannot follow from the printed component values under the stated common protocol.

The Monthly best-sMAPE statement also needs correction. CHRONOS prints **13.145**, compared with OFA **12.294**, PatchTST **12.991**, iTransformer **13.114** and CVC **13.120**. The evaluation discussion should preserve these relative outcomes.

The Yearly/Quarterly/Monthly/Others series counts are 23,000/24,000/48,000/5,000. Their weights reproduce the printed Average sMAPE and MASE to the conservative 0.001 rounding tolerance. OWA needs an additional check because averaging groupwise ratios can differ from forming ratios after pooling the component errors. The implementation and original-baseline provenance therefore belong in the M4 reconciliation record.

### Ultra-long forecasting

Source: [M], Table 3. Cells are **MAE / MSE**, averaged over horizons 1080, 1440, 1800 and 2160.

| Method | ETTh1 | ETTh2 | ETTm1 | ETTm2 |
| --- | --- | --- | --- | --- |
| CHRONOS | 0.547 / 0.643 | 0.504 / 0.519 | 0.466 / 0.527 | 0.441 / 0.437 |
| Ada-MSHyper | 0.569 / 0.657 | 0.506 / 0.490 | 0.467 / 0.489 | 0.441 / 0.437 |
| MSHyper | 0.612 / 0.747 | 0.505 / 0.519 | 0.482 / 0.549 | 0.449 / 0.466 |
| iTransformer | 0.613 / 0.768 | 0.520 / 0.543 | 0.497 / 0.559 | 0.451 / 0.470 |
| TimeMixer | 0.633 / 0.842 | 0.525 / 0.565 | 0.485 / 0.528 | 0.451 / 0.467 |
| WITRAN | 0.835 / 0.736 | 0.539 / 0.549 | 0.478 / 0.537 | 0.441 / 0.448 |
| PatchTST | 0.590 / 0.701 | 0.505 / 0.510 | 0.465 / 0.535 | 0.450 / 0.464 |
| DLinear | 0.626 / 0.698 | 0.789 / 1.220 | 0.500 / 0.545 | 0.576 / 0.657 |
| Crossformer | 1.093 / 0.923 | 1.235 / 2.532 | 1.485 / 3.560 | 1.485 / 3.557 |
| FEDformer | 0.639 / 0.767 | 0.576 / 0.627 | 0.503 / 0.527 | 0.477 / 0.489 |
| Pyraformer | 0.833 / 1.085 | 1.511 / 3.265 | 0.813 / 1.098 | 1.747 / 4.568 |
| Autoformer | 0.687 / 0.815 | 0.656 / 0.724 | 0.558 / 0.649 | 0.496 / 0.511 |

#### Dataset/task comparisons against PatchTST

| Dataset/task | CHRONOS MAE / MSE | PatchTST MAE / MSE | MAE reduction | MSE reduction |
| --- | --- | --- | --- | --- |
| ETTh1 | 0.547 / 0.643 | 0.590 / 0.701 | +7.29% | +8.27% |
| ETTh2 | 0.504 / 0.519 | 0.505 / 0.510 | +0.20% | -1.76% |
| ETTm1 | 0.466 / 0.527 | 0.465 / 0.535 | -0.22% | +1.50% |
| ETTm2 | 0.441 / 0.437 | 0.450 / 0.464 | +2.00% | +5.82% |

Across the 8 dataset-metric columns, CHRONOS has 3 strictly lowest printed values, 2 ties for the lowest value, and 3 columns favoring another listed method. This comparison uses the lowest listed baseline separately in each column, so the reference envelope is a descriptive benchmark profile.

Using the printed main-table means, the ratio of mean MAEs gives a **2.5871%** reduction against PatchTST, which rounds to the reported **2.6%**. The mean of four dataset-specific MAE reductions is **2.3178%**. The MSE summary depends on the ETTm1/PatchTST average discussed below.

ETTh2 MSE favors Ada-MSHyper, and ETTm1 MAE favors PatchTST. ETTm1 MSE also favors Ada-MSHyper. These outcomes show why the aggregate ultra-long benefit should be accompanied by the dataset-level profile.

### Component ablations

Source: [M], Table 4. Cells are **MAE / MSE**. The full-model row equals the 96-step entries in supplementary Table 8. The original ablation caption should identify that horizon explicitly.

| Method | ETTh1 | ETTh2 | ETTm1 | ETTm2 |
| --- | --- | --- | --- | --- |
| CHRONOS (full) | 0.387 / 0.378 | 0.340 / 0.282 | 0.358 / 0.326 | 0.270 / 0.178 |
| w/o Causal Hypergraph | 0.396 / 0.384 | 0.347 / 0.291 | 0.371 / 0.332 | 0.279 / 0.187 |
| w/o Ontology Prior | 0.391 / 0.380 | 0.342 / 0.287 | 0.362 / 0.329 | 0.275 / 0.181 |
| w/o Semantic Prior | 0.394 / 0.383 | 0.346 / 0.288 | 0.367 / 0.330 | 0.277 / 0.184 |

#### Relative error increase after each removal

| Removed component | Dataset | Full MAE / MSE | Ablated MAE / MSE | MAE increase | MSE increase |
| --- | --- | --- | --- | --- | --- |
| w/o Causal Hypergraph | ETTh1 | 0.387 / 0.378 | 0.396 / 0.384 | 2.33% | 1.59% |
| w/o Causal Hypergraph | ETTh2 | 0.340 / 0.282 | 0.347 / 0.291 | 2.06% | 3.19% |
| w/o Causal Hypergraph | ETTm1 | 0.358 / 0.326 | 0.371 / 0.332 | 3.63% | 1.84% |
| w/o Causal Hypergraph | ETTm2 | 0.270 / 0.178 | 0.279 / 0.187 | 3.33% | 5.06% |
| w/o Ontology Prior | ETTh1 | 0.387 / 0.378 | 0.391 / 0.380 | 1.03% | 0.53% |
| w/o Ontology Prior | ETTh2 | 0.340 / 0.282 | 0.342 / 0.287 | 0.59% | 1.77% |
| w/o Ontology Prior | ETTm1 | 0.358 / 0.326 | 0.362 / 0.329 | 1.12% | 0.92% |
| w/o Ontology Prior | ETTm2 | 0.270 / 0.178 | 0.275 / 0.181 | 1.85% | 1.69% |
| w/o Semantic Prior | ETTh1 | 0.387 / 0.378 | 0.394 / 0.383 | 1.81% | 1.32% |
| w/o Semantic Prior | ETTh2 | 0.340 / 0.282 | 0.346 / 0.288 | 1.76% | 2.13% |
| w/o Semantic Prior | ETTm1 | 0.358 / 0.326 | 0.367 / 0.330 | 2.51% | 1.23% |
| w/o Semantic Prior | ETTm2 | 0.270 / 0.178 | 0.277 / 0.184 | 2.59% | 3.37% |

Every one of the **8** dataset-metric cells follows `full < w/o Ontology < w/o Semantic < w/o Hypergraph`. Removing grouping raises errors by **1.59%–5.06%**, removing ontology by **0.53%–1.85%**, and removing semantics by **1.23%–3.37%**. ETTm2 MSE changes from **0.178 to 0.187**, a **5.06%** increase. ETTm1 MAE changes from **0.358 to 0.371**, a **3.63%** increase.

These comparisons support the broad modules' predictive utility in the stated setting. Controls that keep the adjacency fixed, compare direct and surrogate scores, or activate individual losses answer more specific attribution questions. The experiment protocols identify those controlled comparisons.

### Few-shot forecasting

Source: [M], Table 5. Cells are **MAE / MSE** under the stated 10% training-data setting, averaged over four horizons.

| Method | ETTh1 | ETTh2 | ETTm1 | ETTm2 | Weather | Electricity | Traffic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CHRONOS | 0.455 / 0.471 | 0.410 / 0.390 | 0.406 / 0.411 | 0.334 / 0.283 | 0.269 / 0.245 | 0.285 / 0.195 | 0.297 / 0.430 |
| CVC | 0.563 / 0.680 | 0.441 / 0.415 | 0.474 / 0.532 | 0.344 / 0.302 | 0.272 / 0.242 | 0.282 / 0.188 | 0.299 / 0.430 |
| S2IP-LLM | 0.560 / 0.671 | 0.455 / 0.443 | 0.467 / 0.530 | 0.341 / 0.294 | 0.283 / 0.239 | 0.291 / 0.191 | 0.317 / 0.435 |
| Time-LLM | 0.600 / 0.876 | 0.458 / 0.449 | 0.495 / 0.568 | 0.353 / 0.263 | 0.286 / 0.243 | 0.294 / 0.193 | 0.316 / 0.437 |
| Autoformer | 0.635 / 0.779 | 0.508 / 0.499 | 0.672 / 0.921 | 0.954 / 1.015 | 0.354 / 0.308 | 0.513 / 0.469 | 0.460 / 0.761 |
| FEDformer | 0.598 / 0.716 | 0.476 / 0.480 | 0.654 / 0.823 | 0.500 / 0.480 | 0.336 / 0.291 | 0.458 / 0.376 | 0.438 / 0.674 |
| PatchTST | 0.579 / 0.712 | 0.455 / 0.458 | 0.500 / 0.589 | 0.351 / 0.306 | 0.313 / 0.286 | 0.421 / 0.351 | 0.552 / 0.968 |
| iTransformer | 0.692 / 1.031 | 0.500 / 0.515 | 0.606 / 0.838 | 0.383 / 0.347 | 0.351 / 0.315 | 0.315 / 0.213 | 0.372 / 0.503 |
| DLinear | 0.642 / 0.788 | 0.556 / 0.635 | 0.456 / 0.481 | 0.377 / 0.326 | 0.294 / 0.247 | 0.301 / 0.195 | 0.323 / 0.454 |
| TimesNet | 0.667 / 0.962 | 0.482 / 0.507 | 0.574 / 0.783 | 0.362 / 0.331 | 0.313 / 0.286 | 0.421 / 0.351 | 0.552 / 0.968 |
| LightTS | 0.943 / 1.534 | 1.199 / 2.775 | 0.754 / 1.118 | 0.771 / 1.003 | 0.335 / 0.296 | 0.525 / 0.480 | 0.705 / 1.268 |

#### Dataset/task comparisons against CVC

| Dataset/task | CHRONOS MAE / MSE | CVC MAE / MSE | MAE reduction | MSE reduction |
| --- | --- | --- | --- | --- |
| ETTh1 | 0.455 / 0.471 | 0.563 / 0.680 | +19.18% | +30.74% |
| ETTh2 | 0.410 / 0.390 | 0.441 / 0.415 | +7.03% | +6.02% |
| ETTm1 | 0.406 / 0.411 | 0.474 / 0.532 | +14.35% | +22.74% |
| ETTm2 | 0.334 / 0.283 | 0.344 / 0.302 | +2.91% | +6.29% |
| Weather | 0.269 / 0.245 | 0.272 / 0.242 | +1.10% | -1.24% |
| Electricity | 0.285 / 0.195 | 0.282 / 0.188 | -1.06% | -3.72% |
| Traffic | 0.297 / 0.430 | 0.299 / 0.430 | +0.67% | +0.00% |

Across the 14 dataset-metric columns, CHRONOS has 9 strictly lowest printed values, 1 tie for the lowest value, and 4 columns favoring another listed method. This comparison uses the lowest listed baseline separately in each column, so the reference envelope is a descriptive benchmark profile.

The ratios of mean errors against CVC give **8.1869% MAE** and **13.0513% MSE** reductions. The means of dataset-specific percentage reductions are **6.3105% MAE** and **8.6903% MSE**. The main text's **8.2%/13.1%** matches the first convention.

ETTh1 MAE improves from **0.563 to 0.455 (19.18%)**, and ETTm1 from **0.474 to 0.406 (14.35%)**. Electricity favors CVC in both average metrics. The horizon analysis below shows whether these average differences hold throughout the forecast range.

The supplement's CVC discussion on PDF page 6 separately states a **5.3%** average few-shot MSE reduction. For Table 5, the CVC and CHRONOS MSE sums are **2.789** and **2.425**, giving `100 × (2.789 − 2.425) / 2.789 = 13.0513%`. The alternative mean-of-percentages convention gives **8.6903%**. The 5.3% sentence therefore needs its comparator, subset and denominator specified or its source corrected.

### Zero-shot transfer

Source: [M], Table 6. Cells are **MAE / MSE**, averaged over four horizons. Transfer directions identify both the training source and evaluation target.

| Method | ETTh1 to ETTh2 | ETTh1 to ETTm2 | ETTh2 to ETTh1 | ETTh2 to ETTm2 |
| --- | --- | --- | --- | --- |
| CHRONOS | 0.406 / 0.372 | 0.367 / 0.305 | 0.468 / 0.493 | 0.372 / 0.310 |
| CVC | 0.411 / 0.380 | 0.378 / 0.333 | 0.513 / 0.540 | 0.360 / 0.301 |
| DLinear | 0.506 / 0.521 | 0.475 / 0.438 | 0.585 / 0.709 | 0.392 / 0.336 |
| TimesNet | 0.447 / 0.445 | 0.379 / 0.346 | 0.630 / 0.873 | 0.383 / 0.349 |
| Autoformer | 0.569 / 0.618 | 0.507 / 0.484 | 0.617 / 0.764 | 0.418 / 0.374 |
| PatchTST | 0.420 / 0.404 | 0.378 / 0.332 | 0.519 / 0.569 | 0.371 / 0.333 |
| GPT4TS | 0.438 / 0.431 | 0.382 / 0.344 | 0.586 / 0.764 | 0.377 / 0.343 |
| Time-LLM | 0.424 / 0.392 | 0.386 / 0.336 | 0.534 / 0.585 | 0.361 / 0.312 |

| Method | ETTm1 to ETTh2 | ETTm1 to ETTm2 | ETTm2 to ETTh2 | ETTm2 to ETTm1 |
| --- | --- | --- | --- | --- |
| CHRONOS | 0.437 / 0.419 | 0.342 / 0.287 | 0.435 / 0.413 | 0.450 / 0.477 |
| CVC | 0.417 / 0.390 | 0.335 / 0.290 | 0.434 / 0.413 | 0.487 / 0.537 |
| DLinear | 0.447 / 0.444 | 0.416 / 0.375 | 0.517 / 0.509 | 0.636 / 0.845 |
| TimesNet | 0.464 / 0.465 | 0.379 / 0.360 | 0.487 / 0.486 | 0.670 / 0.993 |
| Autoformer | 0.486 / 0.481 | 0.518 / 0.525 | 0.476 / 0.478 | 0.699 / 0.976 |
| PatchTST | 0.446 / 0.450 | 0.357 / 0.332 | 0.462 / 0.462 | 0.584 / 0.741 |
| GPT4TS | 0.447 / 0.444 | 0.416 / 0.375 | 0.455 / 0.457 | 0.521 / 0.605 |
| Time-LLM | 0.423 / 0.393 | 0.343 / 0.297 | 0.455 / 0.431 | 0.533 / 0.638 |

#### Dataset/task comparisons against CVC

| Dataset/task | CHRONOS MAE / MSE | CVC MAE / MSE | MAE reduction | MSE reduction |
| --- | --- | --- | --- | --- |
| ETTh1 to ETTh2 | 0.406 / 0.372 | 0.411 / 0.380 | +1.22% | +2.11% |
| ETTh1 to ETTm2 | 0.367 / 0.305 | 0.378 / 0.333 | +2.91% | +8.41% |
| ETTh2 to ETTh1 | 0.468 / 0.493 | 0.513 / 0.540 | +8.77% | +8.70% |
| ETTh2 to ETTm2 | 0.372 / 0.310 | 0.360 / 0.301 | -3.33% | -2.99% |
| ETTm1 to ETTh2 | 0.437 / 0.419 | 0.417 / 0.390 | -4.80% | -7.44% |
| ETTm1 to ETTm2 | 0.342 / 0.287 | 0.335 / 0.290 | -2.09% | +1.03% |
| ETTm2 to ETTh2 | 0.435 / 0.413 | 0.434 / 0.413 | -0.23% | +0.00% |
| ETTm2 to ETTm1 | 0.450 / 0.477 | 0.487 / 0.537 | +7.60% | +11.17% |

Across the 16 dataset-metric columns, CHRONOS has 9 strictly lowest printed values, 1 tie for the lowest value, and 6 columns favoring another listed method. This comparison uses the lowest listed baseline separately in each column, so the reference envelope is a descriptive benchmark profile.

The largest favorable MAE comparisons against CVC are ETTh2 to ETTh1 (**8.77%**) and ETTm2 to ETTm1 (**7.60%**). CVC has lower MAE on ETTh2 to ETTm2, ETTm1 to ETTh2, ETTm1 to ETTm2 and ETTm2 to ETTh2. A transfer claim should name its direction and preprocessing information budget. Forecast-error differences and invariance of a causal mechanism are separate endpoints.

### Aggregate comparisons with explicit weighting

| Setting | Baseline | Metric | Baseline error sum | CHRONOS error sum | Ratio of means | Mean of reductions |
| --- | --- | --- | --- | --- | --- | --- |
| Long-term forecasting | CVC | MAE | 2.382 | 2.330 | 2.1830% | 1.8477% |
| Long-term forecasting | CVC | MSE | 2.277 | 2.258 | 0.8344% | 0.4904% |
| Ultra-long forecasting | PatchTST | MAE | 2.010 | 1.958 | 2.5871% | 2.3178% |
| Ultra-long forecasting | PatchTST | MSE | 2.210 | 2.126 | 3.8009% | 3.4559% |
| Few-shot forecasting | CVC | MAE | 2.675 | 2.456 | 8.1869% | 6.3105% |
| Few-shot forecasting | CVC | MSE | 2.789 | 2.425 | 13.0513% | 8.6903% |
| Zero-shot transfer | CVC | MAE | 3.335 | 3.277 | 1.7391% | 1.2558% |
| Zero-shot transfer | CVC | MSE | 3.184 | 3.076 | 3.3920% | 2.6249% |

The ratio of means weights individual relative changes in proportion to their baseline errors. The mean of reductions gives equal weight to each dataset or task. The ultra-long MSE row above uses the submitted average values and is affected by the average-value conflict documented below.

### Horizon-level patterns from supplementary Tables 8–11

| Supplement table | Baseline | Metric cells | CHRONOS lower | Tie | CHRONOS higher |
| --- | --- | --- | --- | --- | --- |
| 8 | CVC | 56 | 36 | 2 | 18 |
| 9 | PatchTST | 32 | 22 | 0 | 10 |
| 10 | CVC | 56 | 38 | 1 | 17 |
| 11 | CVC | 64 | 31 | 5 | 28 |

In the following table each cell is **wins / ties / losses** across four horizons, using printed values. MAE and MSE are counted separately.

| Supplement table | Dataset/task | Baseline | MAE W/T/L | MSE W/T/L |
| --- | --- | --- | --- | --- |
| 8 | ETTh1 | CVC | 4 / 0 / 0 | 3 / 0 / 1 |
| 8 | ETTh2 | CVC | 3 / 0 / 1 | 2 / 0 / 2 |
| 8 | ETTm1 | CVC | 3 / 0 / 1 | 2 / 0 / 2 |
| 8 | ETTm2 | CVC | 2 / 0 / 2 | 1 / 1 / 2 |
| 8 | Weather | CVC | 2 / 1 / 1 | 0 / 0 / 4 |
| 8 | Electricity | CVC | 3 / 0 / 1 | 3 / 0 / 1 |
| 8 | Traffic | CVC | 4 / 0 / 0 | 4 / 0 / 0 |
| 9 | ETTh1 | PatchTST | 4 / 0 / 0 | 4 / 0 / 0 |
| 9 | ETTh2 | PatchTST | 2 / 0 / 2 | 1 / 0 / 3 |
| 9 | ETTm1 | PatchTST | 3 / 0 / 1 | 0 / 0 / 4 |
| 9 | ETTm2 | PatchTST | 4 / 0 / 0 | 4 / 0 / 0 |
| 10 | ETTh1 | CVC | 4 / 0 / 0 | 4 / 0 / 0 |
| 10 | ETTh2 | CVC | 3 / 0 / 1 | 3 / 0 / 1 |
| 10 | ETTm1 | CVC | 4 / 0 / 0 | 4 / 0 / 0 |
| 10 | ETTm2 | CVC | 2 / 1 / 1 | 3 / 0 / 1 |
| 10 | Weather | CVC | 3 / 0 / 1 | 2 / 0 / 2 |
| 10 | Electricity | CVC | 1 / 0 / 3 | 1 / 0 / 3 |
| 10 | Traffic | CVC | 2 / 0 / 2 | 2 / 0 / 2 |
| 11 | ETTh1 to ETTh2 | CVC | 1 / 0 / 3 | 1 / 2 / 1 |
| 11 | ETTh1 to ETTm2 | CVC | 3 / 0 / 1 | 4 / 0 / 0 |
| 11 | ETTh2 to ETTh1 | CVC | 4 / 0 / 0 | 3 / 0 / 1 |
| 11 | ETTh2 to ETTm2 | CVC | 0 / 1 / 3 | 1 / 0 / 3 |
| 11 | ETTm1 to ETTh2 | CVC | 0 / 0 / 4 | 0 / 0 / 4 |
| 11 | ETTm1 to ETTm2 | CVC | 1 / 0 / 3 | 2 / 0 / 2 |
| 11 | ETTm2 to ETTh2 | CVC | 2 / 0 / 2 | 2 / 1 / 1 |
| 11 | ETTm2 to ETTm1 | CVC | 3 / 1 / 0 | 4 / 0 / 0 |

Few-shot ETTh1 and ETTm1 improve both metrics against CVC at **all four horizons**. Few-shot Electricity is worse on both metrics at horizons **96, 192 and 336**, then improves at **720**. Long-term Traffic improves both metrics at all four horizons, although the average margins are small. Long-term Weather MSE is worse at every horizon. Zero-shot ETTm1 to ETTh2 is worse on both metrics at all four horizons. These patterns describe where the submitted predictive gains are consistent.

#### Relative reductions by horizon

| Supplement table | Horizon | Baseline | MAE ratio-of-means reduction | MSE ratio-of-means reduction |
| --- | --- | --- | --- | --- |
| 8 | 96 | CVC | 1.5093% | -0.4425% |
| 8 | 192 | CVC | 0.7509% | -2.0564% |
| 8 | 336 | CVC | 1.3923% | -0.8013% |
| 8 | 720 | CVC | 4.3809% | 5.0812% |
| 9 | 1080 | PatchTST | 3.0191% | 3.1697% |
| 9 | 1440 | PatchTST | 2.9146% | 2.4459% |
| 9 | 1800 | PatchTST | 1.6288% | 3.2258% |
| 9 | 2160 | PatchTST | 2.8571% | 1.7632% |
| 10 | 96 | CVC | 4.8780% | 5.8313% |
| 10 | 192 | CVC | 7.8363% | 10.1682% |
| 10 | 336 | CVC | 5.3398% | 6.7129% |
| 10 | 720 | CVC | 13.0476% | 23.5931% |
| 11 | 96 | CVC | 0.1376% | 3.1422% |
| 11 | 192 | CVC | 0.3751% | 0.9725% |
| 11 | 336 | CVC | 1.8412% | 2.8269% |
| 11 | 720 | CVC | 3.8636% | 6.0383% |

### Contribution of the two strongest few-shot datasets

| Metric | All-dataset net error reduction | ETTh1 + ETTm1 contribution | Share of net reduction | Other five datasets: ratio-of-means reduction |
| --- | --- | --- | --- | --- |
| MAE | 0.219 | 0.176 | 80.37% | 2.625% |
| MSE | 0.364 | 0.330 | 90.66% | 2.156% |

The shares are **80.37% MAE** and **90.66% MSE**. They describe a decomposition of the table's error differences. A share can exceed 100% in another setting when favorable datasets offset losses elsewhere. Component causation would require a separate controlled comparison.

### Algebraic consistency intervals for M4 OWA

For two methods A and B using common positive Naive2 component denominators,

$$\frac{\mathrm{OWA}_A}{\mathrm{OWA}_B}=w\frac{s_A}{s_B}+(1-w)\frac{m_A}{m_B},\qquad 0<w<1,$$

where s is sMAPE, m is MASE, and w is determined by B's normalized component errors. The OWA ratio must therefore lie between the two component ratios. This supplies a necessary consistency condition even when the actual Naive2 denominators are unavailable.

| Group | A relative to B | Necessary A-OWA interval | Conservative interval with ±0.0005 inputs | Printed A OWA |
| --- | --- | --- | --- | --- |
| Quarterly | CVC vs S2IP-LLM | [0.88994, 0.90975] | [0.88873006, 0.91032853] | 0.972 |
| Monthly | CHRONOS vs CVC | [0.87074, 0.88067] | [0.86933464, 0.88124298] | 0.788 |
| Average | CHRONOS vs CVC | [0.89788, 0.91919] | [0.89683364, 0.91977036] | 0.891 |

The intervals remain disjoint from the possible rounded A-score intervals **[0.9715, 0.9725]**, **[0.7875, 0.7885]**, and **[0.8905, 0.8915]**, respectively. They identify a conflict among the components, OWA values or evaluation protocols. Their endpoints are algebraic constraints, not substitute benchmark scores.

### Ultra-long average-value reconciliation

For ETTm1/PatchTST, supplementary Table 9 lists MSE **0.499, 0.513, 0.509 and 0.512**. Their mean is **0.50825**, while the Avg row and main Table 3 give **0.535**. The absolute difference is **0.02675**. Across all **546** supplementary Avg entries, this is the sole entry whose discrepancy exceeds the conservative **0.001** allowance for rounding in both the input rows and average.

The printed main-table means yield **3.8009%** aggregate MSE reduction against PatchTST. Replacing only the disputed mean by 0.50825 yields **2.6222%**. Recomputing the comparison from all sixteen horizon-level pairs yields **2.6240%**. The two latter values quantify the summary's dependence on the conflicting row. Resolving which source entries need correction requires the corresponding result record. On ETTm1 itself, all four printed horizon MSEs favor PatchTST, although the printed Avg row reverses that ordering.

## Baseline provenance and M4 evaluation

### Original Time-LLM result versus the submitted table

The original Time-LLM paper reports the following M4 values in Tables 2 and 12 [T]. Each cell is **sMAPE / MASE / OWA**.

| Subset | Original Time-LLM | Time-LLM row in CHRONOS Table 2 |
| --- | --- | --- |
| Yearly | 13.419 / 3.005 / 0.789 | 13.792 / 3.152 / 0.829 |
| Quarterly | 10.110 / 1.178 / 0.889 | 10.712 / 1.302 / 0.962 |
| Monthly | 12.980 / 0.963 / 0.903 | 13.456 / 1.162 / 0.971 |
| Others | 4.795 / 3.178 / 1.006 | 5.002 / 3.441 / 1.069 |
| Average | **11.983 / 1.595 / 0.859** | **12.452 / 1.767 / 0.941** |

The average differences, submitted minus original, are **+0.469 sMAPE, +0.172 MASE and +0.082 OWA**. This source comparison establishes a discrepancy. Its cause requires the origin record for the submitted row. Replacing a literature row alone does not establish a common-protocol comparison.

### CVC source alignment

CVC is identified by the original article *CVC: Further aligning LLMs via cross-view correction for time series forecasting*, Knowledge-Based Systems 326, 113957 (2025), DOI 10.1016/j.knosys.2025.113957. The publisher record and official implementation establish the paper and code identity. The original numerical table was unavailable in this audit, so the submitted CVC values retain an unresolved source-alignment status. [CVC]

The publisher's experimental overview includes short-term forecasting, and the official repository includes implementation files. Those observations describe the available material; the M4 comparison still needs the original table or corresponding prediction records.

### Reference forecasts and aggregation

The official M4 reference distinguishes seasonal naive forecasting from Naive2. Naive2 applies a seasonality test and uses seasonal adjustment where applicable. Its OWA calculation divides aggregate model errors by the corresponding aggregate Naive2 errors. [M4]

| Step | Official reference | Supplied short-term path |
| --- | --- | --- |
| Benchmark forecast | Naive2 with the specified seasonal-adjustment procedure | Repetition of the last seasonal cycle or last value |
| Stored benchmark labels | Errors of the Naive2 reference | Seasonal-repeat errors stored under Naive2 labels |
| Overall OWA | Ratio of aggregate component errors to aggregate reference errors | Series-count-weighted average of frequency-level OWAs |

These definitions give different quantities in general. The submitted table therefore needs matched series identities, component errors, reference forecasts and aggregation records. The contribution-summary value **0.799**, Table 2 value **0.891**, and cross-method OWA constraints described above are preserved as separate reconciliation items. A single corrected number cannot be selected from those conflicting entries alone. [M, Table 2 and contribution summary; C, `short/metrics.py`, `short/main.py`]

### Required row-level record

| Field | Content |
| --- | --- |
| Provenance | Published source table, or author-run output record |
| Data identity | Evaluated series IDs, split, frequency and horizon |
| Model identity | Method version, checkpoint and resolved configuration |
| Evaluation identity | Metric implementation and Naive2 forecast construction |
| Components | Per-series errors and subgroup/overall component aggregates |
| Repeated runs | Seed-level scores and predictions retained before averaging |

The disputed M4 ranking remains outside the comparative evidence until these records align. The other result sections retain their submitted point estimates and explicitly calculated comparisons.

## Method and implementation

CHRONOS uses metadata to score variable groups and uses the selected groups to constrain a forecasting branch. The supplied implementation separates this process into three phases. Prior extraction represents the variables and their relationships. Graph construction combines a lightweight masking predictor with a metadata scorer. Forecast training then uses the resulting fixed neighborhood structure. This organization makes the role of each component explicit and identifies the comparisons needed to assess its contribution. [M, Method; C, `long/train_eval.py`]

The descriptions below refer to the code archive supplied with submission 35705. Source references use [M] for the main paper, [S] for the technical supplement and [C] for the code archive. Numerical configuration values describe source-defined settings. Their correspondence to each historical result is determined by the run configuration associated with that result.

### 1. Inputs, stages and outputs

Let a history window contain L time positions and N variables, and let the forecast cover H future positions. The model receives numerical histories, one textual description per variable, and a relation graph. The method converts these inputs into candidate groups, metadata-conditioned group scores, a symmetric neighborhood mask, and an H-by-N forecast.

| Stage | Input | Operation | Output and role |
| --- | --- | --- | --- |
| Pairwise preprocessing | Training observations | Fit a penalized VAR or construct a lagged-correlation graph, according to variable count | Candidate-neighbor information |
| Prior extraction | Variable descriptions and relation graph | Text encoding, graph aggregation and feature fusion | One fixed prior vector per variable |
| Candidate generation | Variable identities and candidate neighbors | Enumerate small sets or construct neighborhood-based pairs and triples | A finite candidate pool |
| Direct scoring | Sampled candidates and training windows | Replace selected history positions and compare proxy forecasts | Predictive-sensitivity labels |
| Metadata scoring | Pooled candidate features and normalized direct labels | Fit an MLP and evaluate the full candidate pool | Scores for group ranking |
| Group selection | Normalized scorer outputs | Apply the configured threshold grid and edge-count rule | Selected variable groups |
| Neighborhood construction | Selected groups | Project group co-membership to a symmetric adjacency | Permitted connections for propagation |
| Forecast training | Histories, fixed priors and fixed neighborhoods | Optimize the numerical forecast objective | A forecasting model and validation-selected state |

These stages answer different questions. Candidate generation determines which groups are available. The scorer determines how those groups are ranked using metadata and numerical supervision. The forecast branch determines how the selected neighborhood affects prediction. Module-removal results measure their combined predictive effect. Finer comparisons can hold two stages fixed while changing the third. [C, `long/hypergraph.py`; `long/train_eval.py`]

### 2. Pairwise preprocessing

The multivariate training entry point calls pairwise preprocessing before constructing the ontology-like graph and hypergraph. For N<=64, it fits a one-lag linear VAR with a prediction loss, an L1 penalty and an acyclicity penalty. The returned adjacency is a fitted weighted matrix. For N>64, the implementation uses top-k lagged correlations over the available training array, with configured subsampling for large inputs. These are two distinct implementations under one interface. [C, `long/train_eval.py`, pairwise call; `long/pairwise_causal.py`, `train_pairwise_causal_graph`]

The current long configuration sets the transition at 64 variables, the large-N top-k value to 8, and the large-N sampling cap to 4096 time positions. The pairwise graph contributes to the larger candidate pool and to the training-derived relation graph. Algorithm 1 should state this call, its inputs and its branch condition so that its pseudocode matches the supplied execution sequence. [C, `long/config.py`]

The pairwise stage, candidate enumeration and forecast propagation have separate boundaries:

| Decision | Small-variable branch | Larger-variable branch |
| --- | --- | --- |
| Candidate generation | N<=32: exhaustive groups | N>32: neighborhood candidates |
| Pairwise preprocessing | N<=64: penalized VAR | N>64: lagged correlation |
| Direct-score sampling | N<=64: configured fraction | N>64: capped fraction rule |
| Forecast neighborhood propagation | N<=128: dense masked attention | N>128: chunked neighbor-mean mixing |

Keeping these boundaries separate prevents a single phrase such as “large datasets use sparse processing” from hiding different construction and forecasting behaviors.

### 3. Candidate groups

For N<=32, `_candidate_set` enumerates every subset of size two through the configured maximum. The supplied multivariate default is K=3, which gives all pairs and triples. Under that default,

$$C(N)=\binom{N}{2}+\binom{N}{3}.$$

| Input schema | N | Pairs | Triples | Total candidates |
| --- | ---: | ---: | ---: | ---: |
| ETT | 7 | 21 | 35 | 56 |
| Weather | 21 | 210 | 1330 | 1540 |

These totals are deterministic consequences of the enumeration rule and variable counts. They describe the pool before scoring and selection. This branch returns the pool before the global cap used by the larger-variable branch. Metadata therefore affects ranking in this branch, while candidate inclusion follows enumeration. [C, `long/hypergraph.py`, `_candidate_set`]

For N>32, the candidate rule combines positive pairwise neighbors with ontology neighbors for each center variable. A configured neighbor limit bounds the local list. Each center contributes pairs with those neighbors and triples formed from a small subset of them. A global cap bounds the final pool. If a center has an empty local list, nearby column indices provide a deterministic fallback. The present large-N implementation constructs pairs and, when K>=3, triples. Raising K beyond three does not add four-member groups to that branch. [C, `long/hypergraph.py`]

The supplied long defaults set `candidate_neighbor_limit=10` and `max_hypergraph_candidates=6000`. The final candidate count depends on adjacency, deduplication and the point at which the cap is reached. A resolved run record should save the candidate list and the graph that produced it. This provides a concrete definition of candidate plausibility: exhaustive inclusion for small N and specified neighborhood membership for larger N, followed by metadata-based ranking.

### 4. Text and ontology inputs

ETT variables have specific descriptions for high, middle and low useful/useless transformer loads and oil temperature. Other datasets receive a template containing the variable name and dataset name. These text sources should be described separately because a domain-specific measurement description and a generic column label contain different information. [C, `long/variable_metadata.py`]

The generic ontology constructor stores an `all` group, a target group, and named ETT groups where applicable. Expanding the `all` group into pairs makes its binary adjacency complete. The ontology GCN applies row-normalized neighbor averaging before a shared linear transformation. Consequently, every node receives the same ontology embedding after the first layer in this complete-graph branch. Subsequent shared transformations preserve that equality. The variable-specific information in the fused prior then comes from the text branches. This is an analytic property of the supplied graph construction and aggregation rule. [C, `long/variable_metadata.py`, `build_ontology_bundle`; `long/priors.py`, `SimpleGCNLayer`]

For high-dimensional Electricity and Traffic, the training path builds a relation graph by symmetrizing a training-derived pairwise graph. It combines that graph with generic text descriptions. This defines an executable fallback when a curated domain ontology is unavailable. The model's accuracy under incomplete, irrelevant or erroneous domain relations is a separate empirical question, addressed by the coverage protocol below. [C, `long/train_eval.py`, `build_scalable_ontology_bundle`]

| Dataset family | Text source | Relation-graph source | Role to describe |
| --- | --- | --- | --- |
| ETT | Variable-specific transformer descriptions | Generic group constructor, including `all` | Text-conditioned candidate ranking and complete-graph ontology features |
| Weather | Dataset/column template | Generic group constructor | Metadata features with exhaustive small-N candidates |
| Electricity | Dataset/column template | Training-derived pairwise relations | Data-derived neighborhood constraints and ranking features |
| Traffic | Dataset/column template | Training-derived pairwise relations | Data-derived neighborhood constraints and ranking features |

The prior builder creates graph and fusion parameters, freezes its registered parameters, evaluates once and returns detached features. The supplied path therefore uses fixed prior features. The BERT and GPT-2 branches use pretrained models when loading succeeds. When loading fails or a branch is disabled, the corresponding encoder routine returns deterministic hash-seeded random vectors. [C, `long/priors.py`; `long/train_eval.py`, `_build_prior`]

A reproducible record should save the actual model identifiers, load-success flags and feature-construction settings. The appropriate controls are pretrained text features, hash-random features, and explicit feature-branch removal. Those controls separate textual information from fixed random features and parameter-count changes. Selecting hidden-state outputs from particular GPT-2 layers affects feature aggregation, while the code still loads and calls the complete GPT-2 model.

### 5. Direct masking score

The direct scorer uses a lightweight predictor with one linear history-to-horizon map per variable. It trains that predictor on the training loader, samples time positions within each history window, and replaces the selected group's values at those positions by their own within-window means. It computes the mean squared difference between the full and edited predictions over examples, horizons and output variables. The resulting score is an unsigned magnitude of the proxy predictor's sensitivity to the specified input edit. [C, `long/hypergraph.py`, `SimpleProxyForecaster`, `train_proxy_forecaster`, `estimate_masking_scores`]

For a history x, variable group S and sampled time mask M, write the replacement operation as T(S,M,x). The raw target has the form

$$\phi_{\mathrm{raw}}(S)=\mathbb{E}_{x,M}\left[\frac{1}{HN}\sum_{h=1}^{H}\sum_{j=1}^{N}\left(f_{j,h}(x)-f_{j,h}(T(S,M,x))\right)^2\right].$$

The implementation's score compares two predictions. The observed future target trains the lightweight predictor, while the score itself is obtained from the squared difference of its outputs. The main-paper norm, the supplement's “forecast-error change” wording and the code quantity should be expressed using the same definition and aggregation convention. [M, Proxy Joint Intervention Principle; S, Implementation Details; C]

The long configuration sets `masking_fraction=0.18`. With L=96, `max(1, int(L*masking_fraction))` selects 17 time positions, giving a realized proportion of 17/96, or 17.71%. The supplement describes 20%. The revised configuration description should state which setting corresponds to each historical run. [C, `long/config.py`; S, page 3]

Because the proxy predictor is channel-separable, a common batch and common time mask give

$$\phi_{\mathrm{raw}}(S)=\frac{1}{N}\sum_{j\in S}\mathbb{E}\left[\frac{1}{H}\sum_{h=1}^{H}\Delta_{j,h}^{2}\right].$$

Thus the raw group score is additive across its channels under those common sampling conditions. Candidate-specific random masks and batches create sampling differences around this analytic structure. The nonlinear metadata MLP fits these labels. Evaluating cross-variable synergy therefore requires a target that distinguishes interaction effects and a scoring model capable of expressing them. This observation identifies a precise scope for the current score and a precise extension to test.

### 6. Metadata scorer and fixed graph

Candidate features concatenate the mean, maximum and minimum pooled prior vectors with a scalar group-size feature. If the per-variable prior dimension is d, the candidate input has dimension 3d+1. The sampled raw scores undergo min-max normalization before they become the MLP's training targets. The scorer fits detached candidate features using Smooth-L1 loss with beta=0.05. After fitting, its predictions for all candidates undergo a second min-max normalization. These two normalizations operate on different sets: sampled direct targets and full-pool predicted scores. [C, `long/hypergraph.py`, `_candidate_feature`, `train_proxy_scorer`, `build_hypergraph`]

With P candidates and configured fraction f, the source defines the direct-supervision sample count as:

```text
N <= 64: max(1, floor(P * f))
N > 64: min(max(128, floor(P * min(0.08, f))), 512, P)
```

For the long default f=0.30, ETT's 56 candidates give 16 directly scored candidates. Weather's 1540 give 462. The larger-variable rule includes both a budget cap and the pool-size cap, so its output can be below 128 when fewer candidates exist. The fraction of candidates receiving direct supervision and the fraction of time-series training examples in a few-shot task are separate settings.

The long threshold grid is 0.55, 0.60, 0.65, 0.70, 0.75, 0.80 and 0.85. The code selects the first threshold whose selected-edge count falls in the configured admissible range. If none qualifies, it uses a top-k fallback. For N<=64 the admissible edge-count range is 2 to 32. The larger-variable range depends on N and the configured caps. [C, `long/hypergraph.py`]

| Scorer element | Supplement description | Supplied implementation |
| --- | --- | --- |
| Direct-supervision fraction | 10% of candidates | 30% for the default small-variable branch, separate capped rule for N>64 |
| Scorer targets | Direct masking scores | Min-max normalized sampled masking scores |
| Fitting objective | MSE | Smooth-L1, beta=0.05 |
| Selection scale | Scorer output | Full-pool predictions after a second min-max normalization |
| Threshold grid | 0.10 to 0.50 | 0.55 to 0.85 in increments of 0.05 |
| Threshold criterion | Validation selection | Selected-edge-count range and top-k fallback |
| Forecast-stage graph | Iterative refinement described | Fixed graph built before forecasting optimization |

The forecasting optimizer is created after graph construction and receives the forecast model's parameters. The graph, detached prior vectors and fitted surrogate therefore occupy different roles from the forecasting parameters. The supplied training loop keeps the selected graph fixed. A common numeric threshold across datasets represents a relative score cut within each candidate pool, because min-max normalization depends on that pool's extrema. A common causal-effect scale would require a separate target and calibration procedure.

### 7. Neighborhood propagation

`hyperedge_neighbors` inserts all member pairs of each selected group into a symmetric adjacency and includes self-loops. Co-membership counts determine the order used when capping neighbors. The final adjacency is unweighted and symmetric. For a single three-member group and its corresponding three pairwise edges, the projected adjacency is the same when the capping rule leaves the comparison unchanged. [C, `long/hypergraph.py`]

The distinction between group selection and propagation is therefore central. Candidate features and scores act on explicit groups. Forecast propagation acts on their projected neighborhoods. The current mask preserves co-membership connectivity, while group identity and intervention orientation are absent from that mask. A comparison holding adjacency fixed can isolate whether a richer hyperedge-specific operator adds value beyond this neighborhood constraint.

For N<=128, the attention path creates dense query-key scores and applies the neighborhood mask before softmax. For N>128, a chunked neighbor-mean mixer gathers projected value vectors and averages the listed neighbors. The latter has a different computational structure from query-key attention. Both should appear in the method description with their branch conditions. [C, `long/chronos_model.py`, `HypergraphAwareAttention`]

The final forecasting branch also uses a global variable-context readout in its factual path. Its intervention path modifies the mask and readout together. Accordingly, the mask describes permitted local propagation inside that branch. A guarantee about complete output locality requires analysis of the readout and every other path, as well as assumptions about how physical effects travel through the underlying system.

### 8. Forecast model and training losses

The numerical backbone combines per-variable linear anchors, a decomposition branch for smaller variable sets, and a bounded neural residual when the configured residual branch is active. The residual consumes both history representations and fused priors, propagates information through the selected neighborhood, and enters the final prediction through a bounded gate. Validation-based blending can calibrate the final model output with a repeat-last forecast. These components belong in the reproduction description because they also affect forecast accuracy. [C, `long/chronos_model.py`, `ChronosForecastModel`; `long/train_eval.py`, `fit_validation_blend_calibrator`]

The supplied `stable_forecast_loss` combines Smooth-L1, clipped and unclipped squared error, absolute error, tail and final-position terms, temporal-difference error, and penalties for unusually large errors or predictions. Their coefficients come from the resolved configuration. The main-paper shorthand Lpred should therefore be expanded or qualified to match the actual forecast objective used in a run. [C, `long/train_eval.py`, `stable_forecast_loss`]

All five task configurations set `beta_cf=0.0`. The optional Lcf routine edits one variable toward its within-window mean, compares the resulting forecast with the detached factual forecast, penalizes changes outside the selected neighborhood, and regulates the magnitude and smoothness of changes inside it. Its reference is a model prediction under a different input. Its functional role is locality-oriented consistency under controlled edits. An active Lcf experiment needs a positive coefficient, a gradient check and a paired trained comparison. [C, task `config.py` files; `long/chronos_model.py`, `counterfactual_loss`]

The current `causal_regularization` creates a new tensor from fixed NumPy surrogate scores and computes a scalar penalty. Its value is independent of the forecasting parameters. It can change the logged composite objective without changing their gradients. A differentiable graph objective would be a distinct implementation whose parameter path and independent effect should be evaluated explicitly. [C, `long/hypergraph.py`, `causal_regularization`; `long/train_eval.py`]

### 9. Univariate M4 path

The supplied short-term path uses N=1 and an identity attention graph. It combines neural and statistical forecast components through calibration and blending. That variant evaluates univariate forecasting. The multivariate tasks provide the setting in which group selection can affect cross-variable neighborhoods. [C, `short/train_eval.py`]

The M4 evaluator and source-table questions are addressed in the result audit. The implementation uses seasonal-naive errors under a Naive2 label and forms a series-count-weighted average of subgroup OWAs. These choices should be reconciled with the intended benchmark protocol using matched series identities, baseline forecasts and component-error aggregation. The training-window and validation-tail indices also need separate checks because the supplied validation tail appears among the neural training windows. The appropriate correction is a held-out validation protocol followed by consistent model selection and metric evaluation.

## Formal interpretation

### 10. Definition 1 and the operational target

Definition 1 asks for a set whose intervention changes the target distribution while no proper subset has that property. This is a minimal intervention-sensitive set. Joint sufficiency, structural-parent membership and irreducible interaction describe different objects. For the additive system `Y = X1 + X2 + epsilon` with independent nondegenerate inputs, both X1 and X2 belong to the structural equation, yet an intervention on either alone can change the distribution of Y. Thus their pair need not satisfy Definition 1's minimality condition. [M, Definition 1]

The operational algorithm selects high-scoring candidate groups using thresholds and top-k rules. It does not evaluate every proper subset, and its normal candidate pool starts at size two. Its selected edges should consequently be described as predictive groups selected by a sensitivity score and metadata prior. A procedure targeting Definition 1 would require proper-subset comparisons, including singleton candidates, and a justified estimator of the relevant interventional distribution.

A nonlinear multi-parent DAG SCM can express interactions through its structural function. Explicit hyperedges instead make group membership an available object for candidate construction and regularization. This is the structural-prior interpretation already developed in the supplement. The title, abstract, proposition discussion and conclusion should use the same scope. Comparing representation costs also requires counting hyperedge memberships and graph edges under a common encoding convention. [M, Proposition 1; S, theoretical qualifications]

### 11. What a causal interpretation would require

For a specified target, horizon and pre-intervention context C, define the interventional mean response as `mu(C,s) = E[Y | do(S=s), C]`. A corresponding squared mean-response contrast is

$$\psi(S)=\mathbb{E}_{C,s}\left[\|\mu(C,s)-\mu(C,s_0(C))\|^2\right].$$

Interpreting a masking score in this way requires the predictor to represent the appropriate causal response, the replacement to implement the specified assignment, the context and time ordering to be valid for adjustment, and the edited histories to have adequate support. It also requires a specified rule for any variables affected by the intervention. These are assumptions about the response model and intervention, beyond a local approximation of the predictor. [M, Problem Setup and Proxy Joint Intervention Principle; S, qualifications]

Local linearity can approximate how a prediction changes around an input. It does not by itself identify the response under a physical intervention or remove confounding. In the supplied pipeline, the direct score is averaged across channels and masks, and the surrogate subsequently converts it to a relative ranking scale. The forecast-oriented interpretation follows those implemented quantities. A causal extension would specify its target, estimator and assumptions before reporting recovery or effect-estimation metrics.

An XOR example with independent fair binary inputs can illustrate joint intervention sensitivity within a DAG SCM, but it violates faithfulness to that DAG. It therefore belongs in an explicitly labeled stress case if the main theory assumes faithfulness. An additive example already suffices to explain why minimal sensitivity and structural-parent membership should be distinguished.

## Computational cost and reproducibility

### 12. Cost by phase

| Phase | Work to account for | Memory to account for | Record needed |
| --- | --- | --- | --- |
| Prior extraction | Text tokenization and encoder forward passes, GCN and fusion | Loaded encoder weights, hidden states, graph arrays and output embeddings | Actual encoder identities, loaded state, elapsed time and peak allocation |
| Pairwise construction | VAR fitting or lagged-correlation construction | Training arrays, fitted adjacency and optimization state | Branch, N, sample count and graph identity |
| Direct labels | Proxy fitting and full/edited forecast evaluations | Proxy parameters, windows, forecasts and score storage | Candidate identities, batches, masks and elapsed time |
| Surrogate fitting | Candidate pooling and MLP optimization | Feature matrix, scorer state and targets | Training candidates, target normalization and fitted scorer identity |
| Graph selection | Full-pool scoring, threshold scan and neighborhood construction | Scores, selected groups, adjacency and neighbor lists | Threshold, fallback status and realized graph degree |
| Forecast training | Numerical backbone and neighborhood branch | Parameters, optimizer state, activations and retained priors | Hardware, dtype, batch size, stage time and peak allocation |
| Inference | Forecast calls and configured calibration | Retained model, features and inference activations | Batch/latency convention and input dimensions |

The prior builder returns detached fused embeddings. Its model objects may leave scope after extraction, while the embeddings are retained for forecasting. A full memory account should distinguish extraction peak, construction peak, training peak and persistent state. Freezing parameters changes gradient and optimizer requirements. The weights themselves still require storage while loaded. [C, `long/train_eval.py`, `_build_prior`]

Dense small-N attention constructs N-by-N scores. Large-N mixing has a gathering cost proportional to batch size, history length, variable count, neighbor count and feature dimension, with chunking controlling temporary storage. Pairwise arrays and adjacency storage still contain N-by-N terms. Symmetrizing a row-capped adjacency can raise realized degree above the original row cap. These implementation details determine whether an end-to-end scaling claim follows from the measured regime.

The supplement's illustrative storage expression `1000*128 + 100*3 + 4*128^2` counts 193836 entries. Under an explicit four-byte-per-entry assumption, those terms occupy 775344 bytes, or 757.171875 KiB. This calculation concerns the listed terms only. Encoder weights, further parameters, optimizer state, activations and allocator behavior contribute additional storage. Measured phase peaks should be reported separately from such conditional counts. [S, complexity discussion]

### Static quantities from the supplied configuration

The following quantities follow from configuration values and counting rules in [C]. They describe the default source path and use explicit datatype or sampling assumptions where needed.

| Quantity | Calculation | Result | Scope |
| --- | --- | --- | --- |
| ETT candidates | C(7,2) + C(7,3) | 21 + 35 = 56 | K=3, exhaustive N<=32 candidate branch |
| Weather candidates | C(21,2) + C(21,3) | 210 + 1330 = 1540 | K=3, exhaustive N<=32 candidate branch |
| ETT direct-score samples | floor(56 × 0.30) | 16 (28.57% of candidates) | N<=64 scorer-sampling branch |
| Weather direct-score samples | floor(1540 × 0.30) | 462 (30.00%) | N<=64 scorer-sampling branch |
| Masked history positions | max(1, floor(96 × 0.18)) | 17 (17.71% of positions) | Default long-term history and masking fraction |
| Illustrative scalar entries | 1000×128 + 100×3 + 4×128² | 193,836 | Only the three terms in the supplement example |
| Conditional raw storage | 193,836 × 4 bytes | 775,344 bytes = 757.171875 KiB | Four bytes for every counted entry; excludes other allocations |

The supplement describes 10% candidate sampling, while the current small-N source configuration uses 30%. These are separate from the 10% training fraction in the few-shot benchmark. For N>64, the source instead uses `min(max(128, floor(P × min(0.08,f))), 512, P)`, where P is the candidate count and f is the configured fraction. The candidate-count cap can reduce the final sample count below 128.

The supplied threshold grid is **0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85**, and the surrogate loss is Smooth-L1 with **beta=0.05**. The supplement describes a **0.10–0.50** grid and MSE supervision. These settings should be recorded alongside the code version used for each result.

### 13. Records linking a table to a run

Each reported run should identify the dataset bytes, train/validation/test indices, fitted normalization statistics, forecast setting, code revision, resolved configuration, actual text-encoder state, seeds and hardware. Its outputs should include predictions with series identities, metric components, logs, checkpoint identity, candidate groups, direct and surrogate scores, selected hyperedges and the final neighborhood mask.

The supplement lists seeds 42, 123 and 456 and states that per-run records were not saved. Printed means support descriptive comparisons. Standard deviations depend on retained individual observations, and paired significance tests additionally depend on matched differences. A mean alone is compatible with many variances. A future rerun should retain those observations as a new result set with its own code and configuration identity. [S, statistical discussion]

Structural recovery and stability also require different records. Recovery compares inferred groups against a declared ground truth and matching rule. Stability compares inferred groups across seeds, perturbations or thresholds. Qualitative domain examples help interpret a group, while numerical recovery and repeatability require the corresponding saved edge sets.

## Follow-up evaluation protocols

The protocols in this section define experiments to execute after resolving their inputs and configurations. They specify the target, controlled comparison and required outputs. Their result fields remain open until execution produces those outputs.

### E1. Structure recovery with a declared target

Choose the object to recover before generating data: structural-parent sets, functional interaction sets or minimal intervention-sensitive groups. Construct separate additive, nonlinear interaction, redundant-predictor and confounding cases with known equations. Fix temporal lags, noise distributions, intervention assignments and data splits. Record whether each case satisfies the assumptions used by the interpretation.

Use the same candidate access and training information for all compared procedures. Retain the generating equations, true groups, predicted groups and matching rule. Report precision, recall, F1 and set agreement for the declared target, with prediction error as a separate endpoint. A score can help forecasting while recovering a different structural object. The interpretation should follow the target actually evaluated.

### E2. Group selection and propagation controls

Compare group-selected neighborhoods, pairwise-selected neighborhoods, degree-matched random neighborhoods and dense attention under matched numerical backbones and tuning budgets. To study propagation itself, construct two representations with identical projected adjacency and compare a clique-based operator against a hyperedge-specific operator. Retain the masks and incidence structures so that the equality of the controlled inputs can be checked.

Report candidate count, selected groups, realized neighbor degree, parameter count, forecast errors and stage cost. This separates an advantage from selecting a useful neighborhood from an advantage of a particular propagation operator.

### E3. Replacement sensitivity

Compare within-window means, normalized zero replacement, conditional replacement and known interventions in generated systems. Hold target windows, candidates and random masks fixed when comparing score definitions. Save the edited inputs, full predictions, edited predictions and target-specific contrasts. Rank correlation between scorers and target-recovery metrics answer different questions and should be reported separately.

Evaluate correlated and redundant variables as explicit cases. A stable predictive ranking can be valuable for forecasting, while agreement with an intervention target requires its corresponding assumptions and ground truth.

### E4. Ontology coverage and semantic information

Vary missing relations, incorrect relations and description quality independently. Compare variable-specific descriptions, generic templates, shuffled descriptions, hash-random features and branch removal. For the complete-graph constructor, include a named-group-only graph as a distinct configuration. Use training-only relation construction in every arm.

Save variable-to-text mappings, graph adjacency, load-success flags and fused features. Report candidate coverage, selected-neighborhood changes and paired forecast differences. These outputs show whether degradation arises during candidate inclusion, candidate ranking or forecasting.

### E5. Auxiliary objectives

Compare the supplied objective with active Lcf settings under matched seeds, optimizer budgets and data splits. Verify that each intended component has a nonzero coefficient and a gradient path to its intended parameters. For a graph regularizer, distinguish the existing constant score penalty from any newly implemented differentiable objective.

Retain per-component objective values, gradient diagnostics, factual and edited forecasts, and held-out errors. Component names alone do not establish independent benefit. The controlled prediction differences and trained outcomes provide that evidence.

### E6. Surrogate fidelity

Divide candidate groups into scorer-training and held-out candidate sets. Fit the scorer to normalized direct targets and evaluate its held-out error, rank agreement and top-group overlap using a declared normalization convention. Compare the selected neighborhoods with those obtained by directly scoring the full candidate pool where feasible.

Time direct-label collection, feature construction, surrogate fitting and full-pool scoring separately. This measures both approximation quality and construction cost. It also reveals whether two scorers with similar numerical fidelity produce different forecast neighborhoods.

### E7. M4 protocol reconciliation

Recover forecasts with series IDs, frequency groups, horizons, data identities and baseline provenance. Resolve the validation-tail overlap before fitting or selecting the forecast blend. Evaluate model and baseline forecasts on matching series with the intended Naive2 definition, retain the two component-error denominators, and derive subgroup and overall OWA through the agreed aggregation.

Literature-transcribed scores and local reruns should retain distinct provenance. For every discrepancy, identify the affected entry, its source table or run record, and the exact operation that explains the difference. A repaired evaluator and a new rerun receive separate code and result identities.

### E8. Repeated runs and uncertainty

Retain each seed's predictions and scores before aggregation. Report means, sample standard deviations and paired differences for matched settings. Name the statistical test, its assumptions and comparison unit. Confidence intervals require the underlying observations and a sampling interpretation appropriate to the experiment.

Report practical effect sizes beside uncertainty. A future run with more seeds forms a new experiment and should be labeled with its configuration and date, while the submitted three-seed statement remains linked to its historical source.

### E9. Full-pipeline efficiency

Measure prior extraction, pairwise construction, direct labels, surrogate fitting, graph selection, forecast training and inference separately on declared hardware. Report cold and cached prior paths, object residency, dtype, realized candidate count and realized graph degree. Use the same timing boundaries across baselines.

Record phase peaks and persistent state as distinct memory quantities. Include preprocessing arrays and text encoders in end-to-end measurements, then report the steady forecast-stage cost separately. Such measurements establish the regimes in which the structural prior's predictive gain justifies its construction and storage costs.

## Repository layout and command-line examples

The paths below are relative to the `CHRONOS_Code` directory in the supplied archive.

| Path | Purpose |
| --- | --- |
| `requirements.txt` | Declared Python dependencies |
| `long/` | Multivariate long-term entry point, model, configuration and graph construction |
| `ultra/` | Ultra-long forecasting entry point and task configuration |
| `short/` | M4 loading, statistical components, forecasting and metrics |
| `few_shot/` | Training-subset selection and few-shot experiments |
| `zero_shot/` | Source-to-target transfer experiments |
| `datasets/` | Bundled multivariate CSVs and M4 metadata |

Each task directory contains its own `main.py` and task-specific support modules. The multivariate archive contains ETTh1, ETTh2, ETTm1, ETTm2, Weather and Electricity CSVs. It also includes `M4-info.csv`. Traffic time series and M4 train/test series are supplied separately through the data-root argument. [C, archive member list]

The dependency file declares NumPy >=1.23.0, pandas >=1.5.0, scikit-learn >=1.1.0, PyTorch >=1.13.0 and Transformers >=4.30.0. These lower bounds are the archive's declarations. Retain the resolved package versions with each run.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The following examples use the actual argument names in the supplied entry points. Replace the encoder and data placeholders with installed local paths. Each command starts a new experiment whose resolved configuration and output records identify its result.

### Long-term forecasting

```bash
python long/main.py \
  --data_root ./datasets \
  --dataset ETTh1 \
  --lookback 96 \
  --run_all_horizons \
  --seed 42 \
  --device cuda:0 \
  --bert_local_path /path/to/bert \
  --gpt2_local_path /path/to/gpt2 \
  --save_dir ./outputs/long_ETTh1_seed42
```

### Ultra-long forecasting

```bash
python ultra/main.py \
  --data_root ./datasets \
  --dataset ETTh1 \
  --lookback 96 \
  --horizon 1080 \
  --seed 42 \
  --device cuda:0 \
  --bert_local_path /path/to/bert \
  --gpt2_local_path /path/to/gpt2 \
  --save_dir ./outputs/ultra_ETTh1_H1080_seed42
```

### Few-shot forecasting

```bash
python few_shot/main.py \
  --data_root ./datasets \
  --dataset ETTh1 \
  --few_shot_ratio 0.10 \
  --few_shot_method front \
  --few_shot_scaler_source full_train \
  --seed 42 \
  --device cuda:0 \
  --bert_local_path /path/to/bert \
  --gpt2_local_path /path/to/gpt2 \
  --save_dir ./outputs/few_ETTh1_seed42
```

The supplied few-shot entry point defaults to all four standard horizons. `--single_horizon` restricts execution to `--horizon`. Its default normalization setting fits the scaler on the full training split; `few_shot` is a separate available scaler-source setting. Record that choice alongside the training-window fraction because the two settings determine different aspects of data access. [C, `few_shot/main.py`]

### Zero-shot transfer

```bash
python zero_shot/main.py \
  --data_root ./datasets \
  --source_dataset ETTh1 \
  --target_dataset ETTh2 \
  --run_all_horizons \
  --seed 42 \
  --device cuda:0 \
  --bert_local_path /path/to/bert \
  --gpt2_local_path /path/to/gpt2 \
  --save_dir ./outputs/zero_ETTh1_ETTh2_seed42
```

### M4 entry point

```bash
python short/main.py \
  --data_root /path/to/M4 \
  --subset Yearly \
  --seed 42 \
  --device cuda:0 \
  --bert_local_path /path/to/bert \
  --gpt2_local_path /path/to/gpt2 \
  --save_dir ./outputs/M4_Yearly_seed42
```

The M4 sections above specify the reference-forecast and aggregation differences that require resolution before using a new run for benchmark comparison. The documentation update preserves the supplied program files. [C; M4]

The encoder load state also belongs in the run record. The supplied code can fall back to deterministic hash-seeded features when model loading fails or a branch is disabled. Consequently, the resolved feature source is part of the experiment identity, alongside the command line and seed.

## Sources and documentation revision

| Key | Source |
| --- | --- |
| [M] | Submission 35705 main paper, supplied PDF, 9 pages; Tables 1–6 and Method section |
| [S] | Submission 35705 technical supplement, supplied PDF, 10 pages; especially Tables 8–11 and implementation/statistical discussion |
| [C] | Supplied `CHRONOS_Code` archive, original SHA-256 `39fab02a837e686245b0daaa2be87698914d1c45a79edf9b6b1af1cfd3db89db` |
| [T] | Jin et al., *Time-LLM: Time Series Forecasting by Reprogramming Large Language Models*, ICLR 2024, Tables 2 and 12, [arXiv:2310.01728](https://arxiv.org/pdf/2310.01728) |
| [M4] | M4 Competition, [Benchmarks and Evaluation.R](https://github.com/Mcompetitions/M4-methods/blob/master/Benchmarks%20and%20Evaluation.R) |
| [CVC] | Li et al., *CVC: Further aligning LLMs via cross-view correction for time series forecasting*, Knowledge-Based Systems 326 (2025), 113957; [publisher record](https://www.sciencedirect.com/science/article/pii/S0950705125010020), [official implementation](https://github.com/dsglff/CVC) |

This documentation revision, dated 25 October 2026, records a source-code and document audit, the six submitted main tables, calculations over the supplementary horizon tables, and concrete follow-up protocols. The numerical reconstruction executed **540** source, structure, configuration and arithmetic assertions. A separate Markdown readback matched all **758** main-table value strings, and an independent pass recalculated **128** percentage cells and **56** horizon-summary fields. These checks validate transcription and arithmetic. The forecasting tables remain linked to their submitted sources.

The revision package replaces this README in a copy of the supplied archive. All other archive members retain their original bytes. The package documents an actual local repository-documentation update; remote repository publication is a separate operation.
