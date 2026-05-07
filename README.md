# CHRONOS: Causal Hypergraph Reasoning with Ontological Networks and Overarching Semantic Priors for Time Series Forecasting

This repository contains the official implementation of the paper **CHRONOS: Causal Hypergraph Reasoning with Ontological Networks and Overarching Semantic Priors for Time Series Forecasting**.

## 🔍 Method Overview

CHRONOS is a mechanism‑level framework for time series forecasting that integrates causal hypergraph learning with domain semantic priors. It addresses three core challenges: distinguishing causal drivers from spurious correlations, capturing high‑order multivariate interactions, and exploiting metadata semantics for structural guidance. The framework consists of three synergistic core modules:  

- **Causal Hypergraph Construction:**  
   Formalises causal mechanism groups as minimal jointly sufficient variable sets and proves that hypergraphs uniquely encode such structures, which pairwise DAGs cannot. A proxy joint intervention principle estimates group effects via masked forecasting shifts, enabling causal hypergraph discovery from purely observational data.  

- **Ontological & Semantic Prior Integration:**  
   Incorporates domain‑specific ontological graphs and LLM‑derived semantic embeddings as structural priors. These priors prune the candidate hyperedge search space, improve interpretability, and inject domain knowledge into the causal learning process.  

- **Locality‑Preserving Counterfactual Forecasting:**  
   Implements a hypergraph‑aware masked attention mechanism that ensures intervention effects propagate only through relevant causal hyperedges. This allows counterfactual reasoning under hypothetical interventions while maintaining faithfulness to the learned causal structure.

![Method Overview](CHRONOS.png)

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
│
├── datasets/                         # Dataset directory
│   ├── ETTh1.csv                    # ETTh1
│   ├── ETTh2.csv                    # ETTh2
│   ├── ETTm1.csv                    # ETTm1
│   ├── ETTm2.csv                    # ETTm2
│   ├── weather.csv                  # Weather
│   ├── electricity.csv              # Electricity
│   ├── traffic.csv                  # Traffic
│   ├── m4/                          # M4 competition data
│   └── ...
│
├── long/                         # long-term forecasting code
│   ├── config.py         
│   ├── data_utils.py         
│   ├── chronos-model.py        
│   └── priors.py
│   └── ...
│
├── short/                         # short-term forecasting code
│   ├── config.py         
│   ├── data_utils.py         
│   ├── chronos-model.py        
│   └── priors.py
│   └── ...
│
├── ultra/                         # ultra-long-term forecasting code
│   ├── config.py         
│   ├── data_utils.py         
│   ├── chronos-model.py        
│   └── priors.py
│   └── ...
│
├── few_shot/                         # few_shot forecasting code
│   ├── config.py         
│   ├── data_utils.py         
│   ├── chronos-model.py        
│   └── priors.py
│   └── ...
│
├── zero/                         # zero_shot forecasting code
│   ├── config.py         
│   ├── data_utils.py         
│   ├── chronos-model.py        
│   └── priors.py
│   └── ...
│
├── README.md                        # This document
└── requirements.txt                 # Python dependencies
```
