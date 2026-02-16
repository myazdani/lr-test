# Subtask 02: Data, Model, Train/Eval Core

Purpose
- Implement MNIST pipeline, small MLP model, optimizer builders, training loop, and robust evaluation.

Scope
- Dataset:
  - `torchvision.datasets.MNIST` under `data/MNIST`.
  - transforms: `ToTensor`, `Normalize((0.1307,), (0.3081,))`.
- Model:
  - `Flatten -> Linear(784,128) -> ReLU -> Dropout(p) -> Linear(128,10)`.
  - Dropout `p` configurable per trial.
- Training:
  - `CrossEntropyLoss`.
  - Epoch-level mean train loss logging.
  - Time each trial.
- Evaluation:
  - Final test accuracy.
  - Handle NaN/inf loss as failed trial.
- Optimizers (with same fixed LR):
  - SGD: momentum, nesterov, weight_decay.
  - Adam: betas, eps, weight_decay, amsgrad.
- Reproducibility:
  - Reseed before model init per trial.
  - Optional seeded dataloader generator.

Acceptance
- A single SGD trial and a single Adam trial run end-to-end.
- Accuracy is non-null for healthy configs.
- Failed configs are marked `status="failed"` and do not crash the run.

Verification
- Run one quick trial per optimizer via Protocol A:
  - `conda run -n ml python -u scripts/mnist_nonlr_brittleness.py --protocols A --epochs 1 --trials 1`
- Confirm logs show:
  - epoch mean loss
  - final accuracy
  - per-trial wall time
- Force a known-bad setting (if available) and confirm failure handling:
  - e.g., extreme `--wd-max` with random search, then confirm `status=failed` rows can appear without stopping whole script.

Completion
- Task is complete when core train/eval loop is stable and failure handling works.
