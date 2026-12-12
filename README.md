# cMeth: DNA methylation site prediction

cMeth predicts DNA methylation from 41-nucleotide DNA sequences centered on candidate methylation sites. The model combines region-specific convolution (RSC), sample feature coupling (SFC), and a region-aware Transformer (RAT). This repository contains the eight benchmark datasets, the model implementation, the trained model parameters, and the scripts for benchmark reproduction with or without retraining.

## Repository structure

```text
cMeth_benchmark_reproduction/
├── README.md
├── requirements.txt
├── model.py
├── utils.py
├── train.py
├── predict.py
├── datasets/
│   ├── dataset_manifest.csv
│   └── <dataset>/
│       ├── train.tsv
│       └── test.tsv
├── checkpoints/
│   └── <dataset>/
│       ├── best_model.pth
│       ├── reference_pool.tsv
│       └── config.json
└── SHA256SUMS.txt
```

| File or directory | Description |
| --- | --- |
| `model.py` | Complete PyTorch implementation of cMeth, including RSC, SFC, RAT, and the classification layers. |
| `utils.py` | Sequence encoding, data loading, reference sampling, inference, checkpoint loading, and metric calculation. |
| `train.py` | Training from random initialization, checkpoint saving, and subsequent benchmark prediction. |
| `predict.py` | Benchmark prediction using trained model parameters. |
| `datasets/` | Training and test sets for the eight benchmarks. |
| `datasets/dataset_manifest.csv` | Dataset sizes and file checksums. |
| `checkpoints/` | Dataset-specific trained weights, fixed reference sequences, and experiment configurations. |
| `requirements.txt` | Required Python packages; exact environment versions are pending. |
| `SHA256SUMS.txt` | Optional integrity verification for the released files. |

## Environment

The exact software environment used for the experiments will be specified here.

| Component | Version |
| --- | --- |
| Python | |
| PyTorch | |
| CUDA | |
| cuDNN | |
| NumPy | |
| pandas | |
| scikit-learn | |

The required packages are listed in `requirements.txt`. Install them in a compatible Python environment. For GPU use, install the PyTorch build compatible with the local CUDA environment. The scripts support loading state dictionaries with PyTorch versions that do not provide the `weights_only` argument. Only load trusted checkpoint files.

## Benchmark datasets

Use the following identifiers for the `--dataset` argument:

| Dataset identifier | Methylation type | Species |
| --- | --- | --- |
| `human_5mC` | 5mC | Human |
| `5hmC_H.sapiens` | 5hmC | Human |
| `4mC_C.equisetifolia` | 4mC | *C. equisetifolia* |
| `4mC_S.cerevisiae` | 4mC | *S. cerevisiae* |
| `6mA_C.equisetifolia` | 6mA | *C. equisetifolia* |
| `6mA_R.chinensis` | 6mA | *R. chinensis* |
| `6mA_S.cerevisiae` | 6mA | *S. cerevisiae* |
| `6mA_Tolypocladium` | 6mA | *Tolypocladium* |

### Input format

Each training or test file is a tab-separated text file (TSV) with a header. The required columns are `text` (DNA sequence) and `label` (binary methylation status). Additional metadata columns in the distributed datasets are not used by the network.

```tsv
text	label
TGCCTCACCCTGAACCTCCTCGTAGATGCCTGCTCATGGCT	1
```

- `text`: a 41-nucleotide DNA sequence containing only A, T, C, and G, centered on the candidate site.
- `label`: 1 for methylated sites and 0 for unmethylated sites.

Sequences are one-hot encoded in the order A, T, C, G, producing a tensor of shape `[N, 41, 4]`. For benchmark evaluation, labels are required to calculate performance metrics. The model takes a target tensor and a reference tensor of identical shape and returns two class logits per sample (and the intermediate representation). Softmax yields the class probabilities.

Each `reference_pool.tsv` has the same required columns and contains 20 distinct training sequences: ten methylated and ten unmethylated sequences, obtained by class-wise K-medoids clustering. The distributed pools are reused rather than regenerated, preserving the benchmark reference sets and their order. Additional cluster metadata may be present.

## Reproduce the benchmarks

Run the following commands from the repository root. `--device cuda:0` selects the first visible GPU; use `cpu` for CPU inference or `auto` for automatic device selection.

### 1. Prediction using the released checkpoints

Run all eight benchmarks:

```bash
nohup python -u predict.py --dataset all --device cuda:0 --checkpoint-root checkpoints --output-dir results > predict.log 2>&1 &
```

Run a single benchmark (for example, human 5mC):

```bash
nohup python -u predict.py --dataset human_5mC --device cuda:0 --checkpoint-root checkpoints --output-dir results > predict_5mC.log 2>&1 &
```

For each target sequence, cMeth independently pairs it with all 20 reference sequences and averages the positive-class softmax probabilities. The supplied checkpoint and corresponding reference pool are loaded together. Data and checkpoint integrity are checked against the configuration before inference.

### 2. Training from scratch and prediction

Run all eight benchmarks:

```bash
nohup python -u train.py --dataset all --device cuda:0 --output-root runs > train.log 2>&1 &
```

Train and evaluate one benchmark:

```bash
nohup python -u train.py --dataset human_5mC --device cuda:0 --output-root runs > train_5mC.log 2>&1 &
```

The training script initializes a new cMeth model, samples reference sequences from the supplied pool, and minimizes cross-entropy loss using Adam. It saves the checkpoint with the highest MCC under the original benchmark selection protocol, then evaluates the trained checkpoint using all 20 references. Training does not load the distributed trained model weights. Newly trained models are stored in `runs/<dataset>/`, separate from the released checkpoints. Use a new output root to start an additional training run without overwriting existing files.

To evaluate newly trained models again without retraining:

```bash
nohup python -u predict.py --dataset all --device cuda:0 --checkpoint-root runs --output-dir results_trained > predict_trained.log 2>&1 &
```

### Command-line arguments

| Argument | Script | Default | Description |
| --- | --- | --- | --- |
| `--dataset` | Both | `all` | Run all eight benchmarks or one dataset identifier from the table above. |
| `--device` | Both | `auto` | Computation device, e.g., `cuda:0`, `cuda:1`, or `cpu`. |
| `--checkpoint-root` | `predict.py` | `checkpoints` | Directory containing per-dataset weights, pools, and configurations. |
| `--output-dir` | `predict.py` | `results` | Directory for prediction files and evaluation metrics. |
| `--output-root` | `train.py` | `runs` | Directory for newly trained models and their evaluation results. |
| `--recover-5mc` | `train.py` | Disabled | Evaluate an existing 5mC checkpoint in the output root after a completed training loop failed at final checkpoint loading. Use only if training finished; requires `--dataset human_5mC`. |

### Training and inference settings

Settings are read from `checkpoints/<dataset>/config.json`.

| Parameter | Description |
| --- | --- |
| `dataset` | Identifier of the benchmark associated with the configuration. |
| `seed` | Random seed for initialization and sampling (42 except 6mA_R, which uses 48). |
| `epochs` | Maximum training epochs (200). |
| `batch_size` | Training batch size (128). |
| `learning_rate` | Adam learning rate (0.0001). |
| `optimizer` | Optimizer used by the training script (Adam). |
| `inference_batch_size` | Number of target sequences per inference batch (128). |
| `reference_chunk` | Number of references processed together in an inference batch. This affects batching, not the total number of references (20). |
| `checkpoint` | Name of the model state-dictionary file. |
| `reference_pool` | Name of the corresponding fixed reference TSV. |
| `threshold` | Classification cutoff stored with the checkpoint; human 5mC uses 0.5. |
| `training_protocol` | Identifies the benchmark-specific random sampling and checkpoint-selection implementation. |
| `probability_decimals` | Optional rounding precision for the historical evaluation convention. |
| `best_epoch` | Epoch recorded for the saved checkpoint; not a training stopping parameter. |
| `*_sha256` | SHA256 checksums for the corresponding dataset, model weights, or reference pool. |

For human 5mC, classification metrics are calculated at 0.5. For the other benchmarks, classification uses the cutoff associated with the supplied model; during retraining, the cutoff is determined by maximizing MCC using the original benchmark protocol. AUROC and AUPRC (average precision) are computed from the predicted probabilities. The original checkpoint and cutoff selection used the test split, and the 6mA_R seed was selected using test performance. These scripts reproduce that historical protocol, not an independent test-set evaluation. For a new unbiased evaluation, model and cutoff selection should instead use a separate validation set, and the test set should remain untouched until final evaluation.

Different hardware, PyTorch versions, and numerical implementations may lead to small differences in predictions or retraining results. The exact environment will be provided separately.

## Outputs

Both workflows print one set of metrics per dataset: ACC, MCC, F1, Precision, Recall, Specificity, AUROC, and AUPRC.

Prediction output is organized as follows:

```text
results/
├── benchmark_metrics.csv
└── <dataset>/
    ├── predictions.csv
    └── metrics.json
```

- `benchmark_metrics.csv`: one row per evaluated dataset, with the eight metrics as columns.
- `predictions.csv`: sequence, true label, positive-class probability, and predicted label for each test sample.
- `metrics.json`: the same eight metrics for the dataset.

Training saves `best_model.pth`, `reference_pool.tsv`, and `config.json` under `runs/<dataset>/`. Its prediction outputs, including `benchmark_metrics.csv`, are stored under `runs/predictions/`.

Optional file integrity check (Linux):

```bash
sha256sum -c SHA256SUMS.txt
```
