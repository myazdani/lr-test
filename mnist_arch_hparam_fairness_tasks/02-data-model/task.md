# Subtask 02: Data, Models, Training

Purpose
- Implement MNIST loading, model definitions, training loop, and evaluation.

Scope
- Dataset/preprocessing:
  - Use `torchvision.datasets.MNIST` with `ToTensor()` and `Normalize(0.1307, 0.3081)`.
  - Store MNIST under `data/` via the dataset `root` argument.
- Models:
  - Standard MLP: Flatten -> Linear(784,width) -> ReLU -> (Dropout) x3 hidden layers -> Linear(width,10).
  - Residual MLP: Linear(784,width) + ReLU, then 2 residual blocks:
    - Block: h = h + f(h); f(h) = Linear(width,width) -> ReLU -> (Dropout) -> Linear(width,width).
    - Output head: Linear(width,10).
  - Dropout applied consistently for both architectures.
- Training:
  - Loss: CrossEntropyLoss
  - Optimizer fixed to Adam (betas=(0.9,0.999), eps=1e-8) unless overridden by CLI (should remain fixed in experiment).
  - Log mean train loss per epoch (optional but recommended).
- Evaluation:
  - Compute test accuracy after training.
  - Detect divergence: if loss is NaN/inf, mark trial failed with acc=None.

Acceptance
- Train/eval works on CPU and (if available) MPS.
- Test accuracy reported and non-zero for reasonable configs.

Verification
- Run a single trial: `conda run -n ML python scripts/mnist_arch_hparam_fairness.py --stage 1 --lr-grid 1e-3 --epochs 1`.
- Confirm console shows mean train loss and a non-zero test accuracy.
- (If on Apple Silicon) set `--device mps` and confirm it runs on MPS without errors.

Completion
- Task completed when a single trial runs end-to-end without errors and reports loss + accuracy.

Notes
- Re-seed before each trial/model init for comparability.
