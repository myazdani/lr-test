# Subtask 02: Data, Model, Training

Purpose
- Implement MNIST loading, model definition, training loop, and evaluation.

Scope
- Dataset and preprocessing:
  - `torchvision.datasets.MNIST` with `ToTensor()` and `Normalize(0.1307, 0.3081)`.
  - Store MNIST under `data/` via the dataset `root` argument.
- Model:
  - Flatten -> Linear(784,128) -> ReLU -> Linear(128,10).
- Training:
  - CrossEntropyLoss
  - Batch size default 128
  - Epochs default 3
  - Log mean train loss per epoch
- Evaluation:
  - Compute test accuracy after training
  - Test loader batch size default 512

Acceptance
- Training runs on CPU and MPS.
- Test accuracy is reported and reasonable.
- No external frameworks (PyTorch + torchvision only).

Completion
- Task completed successfully when a full train/eval cycle runs without errors and reports epoch loss plus test accuracy.

Notes
- For reproducibility, re-seed before constructing each model for sweeps.
