# cMeth

## Introduction

cMeth is a deep learning framework for robust DNA methylation site prediction from local DNA sequences. It employs cross-region modeling and cross-sample feature fusion to mitigate shortcut learning and improve robustness to label noise.

This repository provides the cMeth implementation, eight benchmark datasets, trained model weights, and scripts for reproducing the benchmark results.

## Directory Overview

| File or directory | Description |
| --- | --- |
| `datasets/` | Training and test datasets used in this study. |
| `checkpoints/` | Trained model weights, reference sequence pools, and configurations for each dataset. |
| `model.py` | Implementation of the cMeth architecture. |
| `utils.py` | Data preprocessing, inference, and performance evaluation. |
| `train.py` | Model training and evaluation script. |
| `predict.py` | Prediction and evaluation script using trained models. |
| `environment.yml` | Conda environment and software dependencies. |
| `requirements.txt` | Python package dependencies for manual installation. |
| `SHA256SUMS.txt` | Checksums for verifying the integrity of the released files. |

## Getting Started

### Installation

1. **Download the repository:**

   ```bash
   git clone https://github.com/meigum1n/cMeth.git
   cd cMeth
   ```

   Alternatively, download the ZIP archive from GitHub, extract it, and enter the `cMeth-main/` directory.

2. **Create the Conda environment:**

   ```bash
   conda env create -f environment.yml
   ```

3. **Activate the environment:**

   ```bash
   conda activate cMeth
   ```

   The environment name follows the provided `environment.yml`. A CUDA-compatible GPU is recommended for training. All commands below should be run from the repository root with the environment activated.

### Reproducing the benchmark results using trained models

The trained model weights and corresponding reference sequence pools are provided in `checkpoints/`. To reproduce the prediction results on all eight benchmark datasets, run:

```bash
python predict.py --dataset all --device cuda:0
```

To evaluate a specific dataset, for example, the human 5mC dataset, run:

```bash
python predict.py --dataset human_5mC --device cuda:0
```

The prediction results and evaluation metrics will be automatically saved in `results/`.

### Reproducing the benchmark results through retraining

To train cMeth from scratch and evaluate it on all eight benchmark datasets, run:

```bash
python train.py --dataset all --device cuda:0
```

To train and evaluate cMeth on a specific dataset, run:

```bash
python train.py --dataset human_5mC --device cuda:0
```

The training script uses the supplied reference sequence pools and dataset-specific configurations without loading the released model weights. Newly trained model weights are saved in `runs/<dataset>/`, and the prediction results are saved in `runs/predictions/`.

To evaluate the newly trained models again without retraining, run:

```bash
python predict.py --dataset all --device cuda:0 --checkpoint-root runs --output-dir results_trained
```

### Command-line arguments

| Argument | Description | Default |
| --- | --- | --- |
| `--dataset` | Dataset identifier, or `all` for all eight datasets. | `all` |
| `--device` | Computation device (`cuda:0`, `cuda:1`, `cpu`, or `auto`). | `auto` |
| `--checkpoint-root` | Directory containing trained models (`predict.py`). | `checkpoints` |
| `--output-dir` | Directory for prediction results (`predict.py`). | `results` |
| `--output-root` | Directory for newly trained models and evaluation results (`train.py`). | `runs` |

## Benchmark Datasets

The following dataset identifiers can be used with the `--dataset` argument:

| Dataset identifier | Methylation type | Species |
| --- | --- | --- |
| `human_5mC` | 5mC | *Homo sapiens* |
| `5hmC_H.sapiens` | 5hmC | *Homo sapiens* |
| `4mC_C.equisetifolia` | 4mC | *C. equisetifolia* |
| `4mC_S.cerevisiae` | 4mC | *S. cerevisiae* |
| `6mA_C.equisetifolia` | 6mA | *C. equisetifolia* |
| `6mA_R.chinensis` | 6mA | *R. chinensis* |
| `6mA_S.cerevisiae` | 6mA | *S. cerevisiae* |
| `6mA_Tolypocladium` | 6mA | *Tolypocladium* |

Each dataset is stored in `datasets/<dataset>/` and contains a `train.tsv` and a `test.tsv` file. Both files contain the following required columns:

```tsv
text	label
TGCCTCACCCTGAACCTCCTCGTAGATGCCTGCTCATGGCT	1
```

- `text`: a 41-nucleotide DNA sequence centered on the candidate methylation site, containing only A, T, C, and G.
- `label`: 1 for methylated sites and 0 for unmethylated sites.

Each dataset has a corresponding directory in `checkpoints/` containing `best_model.pth`, `reference_pool.tsv`, and `config.json`. The reference pool contains 20 sequences (10 methylated and 10 unmethylated), and the configuration specifies the training and inference settings.

## Output Files

The following files are generated during benchmark evaluation:

- `benchmark_metrics.csv`: performance metrics for all evaluated datasets, including ACC, MCC, F1, Precision, Recall, Specificity, AUROC, and AUPRC.
- `<dataset>/predictions.csv`: true labels, predicted methylation probabilities, and predicted labels for individual test sequences.
- `<dataset>/metrics.json`: performance metrics for the corresponding dataset.

These files are saved in `results/` when using the released models and in `runs/predictions/` when training from scratch.

**Note:** The scripts reproduce the original benchmark protocol, including test-set-based checkpoint and threshold selection where applicable, and test-performance-based seed selection for `6mA_R.chinensis`. For independent evaluation on new data, use a separate validation set for model, threshold, and hyperparameter selection. Minor numerical differences may arise across hardware and software environments.
