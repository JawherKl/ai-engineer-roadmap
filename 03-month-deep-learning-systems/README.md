# Month 3 — Deep Learning Systems

> **Goal:** Move from hand-crafted features and classical ML to learned representations. Implement a small neural network and backpropagation from first principles, become fluent with PyTorch tensors/autograd/modules/DataLoaders/training loops, and build working CNN and RNN/LSTM models.

This month continues the repository's business narrative:

- **Month 1:** identify a churn problem and quantify a rule-based retention opportunity.
- **Month 2:** train regression/tree/forest models and evaluate them on the same churn problem.
- **Month 3:** benchmark PyTorch neural models against the Month 2 Random Forest on an identical train/validation/test split and business-value formula.

The folder also contains an independent image-classification exercise using the real handwritten-digits dataset packaged with scikit-learn, plus a sequence-classification exercise using generated temporal data.

## What you will implement

| Area | Engineering topics | Deliverables |
|---|---|---|
| `01-neural-networks-backprop/` | Perceptron, MLP, forward pass, ReLU/GELU/Sigmoid/Tanh, BCE-with-logits, chain rule, manual gradients, He/Xavier initialization, finite-difference gradient check | NumPy MLP that trains and verifies its gradients |
| `02-pytorch-fundamentals/` | Tensor shapes/dtypes/devices, broadcasting, autograd, `nn.Module`, `Dataset`, `DataLoader`, optimizers, training/evaluation loops, checkpoints, early stopping, GPU selection | Reusable PyTorch trainer and MLP classifier |
| `03-cnns-vision/` | Convolution, channels, kernels, padding, stride, pooling, BatchNorm, Dropout, image batches, inference | CNN for handwritten digit images, metrics and learning curves |
| `04-rnns-sequences/` | Time/batch/feature dimensions, hidden state, recurrent computation, vanishing gradients, LSTM gates, padded sequence support | RNN and LSTM classifiers with a runnable sequence task |
| `implementations/` | Shared reproducibility, device selection, models, training engine, plotting helpers | Small reusable deep-learning toolkit |
| `mini-project/pytorch_churn_pipeline/` | Same Month 2 features and churn labels, leakage-safe splits/scaling, MLP/LSTM, RF benchmark, business-value threshold tuning, saved inference artifact | End-to-end Month 3 churn comparison and inference script |

## Repository structure

```text
03-month-deep-learning-systems/
├── README.md
├── .gitignore
├── requirements.txt
├── 01-neural-networks-backprop/
│   ├── notes.md
│   └── mlp_from_scratch.py
├── 02-pytorch-fundamentals/
│   ├── notes.md
│   └── tensors_autograd.py
├── 03-cnns-vision/
│   ├── notes.md
│   ├── cnn.py
│   └── train_digits_cnn.py
├── 04-rnns-sequences/
│   ├── notes.md
│   ├── sequence_models.py
│   └── train_sequence_classifier.py
├── implementations/
│   ├── README.md
│   ├── __init__.py
│   ├── common.py
│   ├── models.py
│   ├── sequence_models.py
│   └── trainer.py
├── mini-project/
│   ├── README.md
│   ├── image_classifier_pytorch/
│   │   ├── README.md
│   │   └── run.py
│   ├── run_pipeline.py
│   ├── predict.py
│   └── pytorch_churn_pipeline/
│       ├── __init__.py
│       ├── data.py
│       ├── features.py
│       ├── splits.py
│       ├── models.py
│       ├── evaluate.py
│       └── pipeline.py
└── tests/
    ├── conftest.py
    ├── test_manual_backprop.py
    ├── test_architectures.py
    ├── test_trainer.py
    ├── test_churn_components.py
    └── test_churn_pipeline.py
```

## Environment setup

Use Python **3.11 or later**. Install PyTorch using the official selector for your operating system and compute platform; CUDA/ROCm wheels must match the machine's drivers. The CPU build is sufficient for every exercise in this month, although the CNN/LSTM experiments may run more slowly.

```bash
cd 03-month-deep-learning-systems
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Official install selector: <https://pytorch.org/get-started/locally/>.

Verify the runtime and device:

```bash
python -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('MPS:', hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())"
```

The training utilities select CUDA, then Apple MPS, then CPU automatically. You can explicitly request CPU by passing `--device cpu` to a training script.

## Run the exercises

```bash
# 1. Manual NumPy implementation and gradient check
python 01-neural-networks-backprop/mlp_from_scratch.py

# 2. Tensor / autograd / DataLoader concepts
python 02-pytorch-fundamentals/tensors_autograd.py

# 3. Image classification on sklearn's local digits dataset (no download)
python mini-project/image_classifier_pytorch/run.py --epochs 12
# (direct lesson entrypoint: python 03-cnns-vision/train_digits_cnn.py --epochs 12)

# 4. RNN/LSTM sequence-classification example
python 04-rnns-sequences/train_sequence_classifier.py --epochs 12

# 5. Run the test suite
pytest -q
```

## Run the business mini-project

The pipeline expects the Month 1 cleaned dataset at:

`01-month-core-foundations/mini-project/outputs/clean_churn_data.csv`

When that CSV is absent, it attempts to regenerate the same dataset using Month 1's `data_generator.py` and `eda_analysis.py`. Run it from the Month 3 directory:

```bash
python mini-project/run_pipeline.py --epochs 15 --batch-size 64
```

Outputs are written to `mini-project/outputs/`:

- `month3_value_report.json` — dataset/split metadata, model metrics, thresholds, business value, and benchmark provenance.
- `model_comparison.csv` — compact model comparison.
- `training_curves.png` — train/validation loss for the neural models.
- `churn_mlp_best.pt` and `churn_lstm_best.pt` — model checkpoints.
- `churn_mlp_inference.pt` — MLP weights plus the exact scaler, feature order, and selected threshold required for inference.

To score a new CSV containing the raw churn columns:

```bash
python mini-project/predict.py --input-csv path/to/new_customers.csv
```

Required raw columns are documented in `mini-project/pytorch_churn_pipeline/features.py` and checked at runtime.

## Four-week pacing

| Week | Focus | Exit criterion |
|---|---|---|
| 1 | Neural-network mathematics and manual backpropagation | NumPy gradients pass finite-difference checks; MLP learns a nonlinear toy problem |
| 2 | PyTorch tensors, autograd, `nn.Module`, DataLoader and training loops | Reusable trainer completes train/validation epochs, clips gradients, early-stops and saves best weights |
| 3 | CNNs and RNN/LSTMs | CNN trains on digit images; sequence model accepts `[batch, time, features]` and supports sequence lengths |
| 4 | Churn mini-project and engineering review | MLP/LSTM/RF are evaluated on one untouched test set; value report, plots and inference artifact are generated |

## Acceptance criteria

- [ ] `mlp_from_scratch.py` trains without PyTorch and its manual gradients pass the numerical gradient check.
- [ ] ReLU, GELU, sigmoid and tanh hidden activations are implemented and documented; output uses logits with a numerically stable binary cross-entropy loss.
- [ ] PyTorch training code uses `model.train()` / `model.eval()`, `torch.no_grad()` for evaluation, `zero_grad(set_to_none=True)`, and device-aware batches.
- [ ] The trainer returns epoch-level train/validation loss and accuracy, supports gradient clipping and early stopping, and restores the best validation checkpoint.
- [ ] CNN and LSTM/RNN forward passes return correctly shaped logits; tests cover image and sequence tensor shapes.
- [ ] All scalers are fitted on the training partition only. The validation partition chooses the intervention threshold. The test set is used once for final reporting.
- [ ] The churn report compares the Month 1 rule, the Month 2 Random Forest family, the PyTorch MLP and the LSTM using the same split and net-annual-benefit formula.
- [ ] No claim that a neural network must beat the Random Forest is hard-coded. The report records the measured outcome.

## Important modelling caveats

1. **A neural network is not automatically better than a tree ensemble on small structured/tabular data.** The benchmark must decide. A neural model that loses on this dataset is still a useful engineering result if the evaluation is leakage-safe and reproducible.
2. The LSTM churn sequence in this pack is **simulated from the aggregate Month 2 customer signals**. It is not a real longitudinal event log. It demonstrates sequence tensorization and an LSTM training path, but it is not evidence that temporal modelling improves business outcomes. For a production claim, replace it with timestamped customer activity collected strictly before the prediction cutoff.
3. The image exercise uses scikit-learn's bundled handwritten-digits images (8×8 grayscale) so it runs without downloading data. It is a compact learning benchmark, not a substitute for evaluating a production vision dataset.
4. Metrics and business value are reported on a holdout set. Threshold optimization happens on validation only. Do not tune on test results.

## Learning resources

- [Stanford CS230 — Deep Learning](https://cs230.stanford.edu/): neural networks, CNNs, RNNs/LSTMs, optimizers, regularization and project methodology.
- [Deep Learning](https://www.deeplearningbook.org/) — Goodfellow, Bengio and Courville: foundational chapters on feed-forward networks, optimization, convolutional networks and sequence modelling.
- [PyTorch — Get Started Locally](https://pytorch.org/get-started/locally/): install the correct build for your hardware.
- [PyTorch — Neural Networks tutorial](https://docs.pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html): modules and the standard training loop.
- [PyTorch — Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html): computation graphs and gradient tracking.
- [PyTorch — Data loading](https://docs.pytorch.org/docs/stable/data.html): `Dataset` and `DataLoader` APIs.

