# CHRONOS: Causal Hypergraph Reasoning with Ontological Networks and Overarching Semantic Priors for Time Series Forecasting

<img src="https://img.shields.io/badge/Paper-NeurIPS-blue" alt="Paper">  <img src="https://img.shields.io/badge/Dataset-Public-green" alt="Dataset">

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
