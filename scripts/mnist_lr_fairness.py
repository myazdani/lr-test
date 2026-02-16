"""
MNIST LR fairness demo: same learning rate can be misleading.

Why this exists
- Protocol A uses the same LR for Adam and SGD, which can make one optimizer
  look artificially better.
- Protocol B gives each optimizer an equal tuning budget (a small LR sweep),
  which often reduces that artifact and can even flip the winner.

Setup (venv example)
- python -m venv .venv
- source .venv/bin/activate
- pip install torch torchvision

Run examples
- python scripts/mnist_lr_fairness.py
- python scripts/mnist_lr_fairness.py --same-lr 1e-3 --epochs 5
- python scripts/mnist_lr_fairness.py --adam-lrs 1e-4,3e-4,1e-3 --sgd-lrs 1e-2,1e-1
- python scripts/mnist_lr_fairness.py --dataset fashion_mnist

Outputs
- JSON: results/mnist_lr_fairness/<dataset>/results.json
- Reports: reports/mnist_lr_fairness/<dataset>/

Expected qualitative outcome
- With the same LR, Adam often looks stronger.
- With equal tuning budget, SGD can catch up or win depending on the sweep.
"""

import argparse
import csv
import datetime as dt
import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

# Avoid OpenMP shared memory issues on some macOS setups.
os.environ.setdefault("KMP_SHM", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms


DEFAULT_ADAM_LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
DEFAULT_SGD_LRS = [1e-2, 3e-2, 1e-1, 3e-1, 1.0]
DEFAULT_SAME_LR = 1e-3


def parse_lr_list(arg: str) -> List[float]:
    if not arg:
        return []
    return [float(x.strip()) for x in arg.split(",") if x.strip()]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model() -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def get_data_loaders(
    batch_size: int,
    test_batch_size: int,
    dataset_name: str,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    if dataset_name == "mnist":
        mean, std = (0.1307,), (0.3081,)
        dataset_cls = torchvision.datasets.MNIST
        data_root = "data/MNIST"
    elif dataset_name == "fashion_mnist":
        mean, std = (0.2860,), (0.3530,)
        dataset_cls = torchvision.datasets.FashionMNIST
        data_root = "data/FashionMNIST"
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    train_set = dataset_cls(
        root=data_root,
        train=True,
        download=True,
        transform=transform,
    )
    test_set = dataset_cls(
        root=data_root,
        train=False,
        download=True,
        transform=transform,
    )
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, test_loader


def train_one(
    model: nn.Module,
    optimizer: optim.Optimizer,
    train_loader: torch.utils.data.DataLoader,
    device: torch.device,
    epochs: int,
) -> Tuple[float, bool]:
    criterion = nn.CrossEntropyLoss()
    model.train()
    total_loss = 0.0
    steps = 0
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        epoch_steps = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            if not torch.isfinite(loss):
                return float("nan"), False
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            epoch_steps += 1
        mean_epoch_loss = epoch_loss / max(1, epoch_steps)
        print(f"  epoch {epoch}: mean train loss {mean_epoch_loss:.4f}")
        total_loss += epoch_loss
        steps += epoch_steps
    mean_loss = total_loss / max(1, steps)
    return mean_loss, True


def evaluate(model: nn.Module, test_loader: torch.utils.data.DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            preds = output.argmax(dim=1)
            # MPS can be finicky with boolean reductions; compare on CPU.
            correct += (preds.cpu() == target.cpu()).sum().item()
            total += target.size(0)
    return correct / max(1, total)


def run_single(
    optimizer_name: str,
    lr: float,
    seed: int,
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    epochs: int,
    trial: int,
) -> Dict:
    seed_everything(seed)
    model = build_model().to(device)
    if optimizer_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    start = time.time()
    _, ok = train_one(model, optimizer, train_loader, device, epochs)
    elapsed = time.time() - start

    if not ok:
        return {
            "optimizer": optimizer_name,
            "lr": lr,
            "acc": None,
            "time_s": elapsed,
            "status": "failed",
            "trial": trial,
        }

    # Evaluate on CPU for stability across backends.
    eval_device = torch.device("cpu")
    model_cpu = model.to(eval_device)
    acc = evaluate(model_cpu, test_loader, eval_device)
    return {
        "optimizer": optimizer_name,
        "lr": lr,
        "acc": acc,
        "time_s": elapsed,
        "status": "ok",
        "trial": trial,
    }


def best_run(runs: List[Dict]) -> Optional[Dict]:
    ok_runs = [r for r in runs if r["status"] == "ok" and r["acc"] is not None]
    if not ok_runs:
        return None
    return max(ok_runs, key=lambda r: r["acc"])


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def resolve_out_path(out_arg: Optional[str], dataset: str, base_dir: str) -> str:
    if out_arg is None:
        return os.path.join(base_dir, dataset, "results.json")
    if out_arg.endswith(os.sep) or os.path.isdir(out_arg):
        return os.path.join(out_arg, dataset, "results.json")
    root, ext = os.path.splitext(out_arg)
    if ext.lower() != ".json":
        return os.path.join(out_arg, dataset, "results.json")
    return out_arg


def write_results_json(path: str, payload: Dict) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_results_csv(path: str, runs: List[Dict]) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["optimizer", "lr", "acc", "time_s", "status", "trial"])
        for r in runs:
            writer.writerow([r["optimizer"], r["lr"], r["acc"], r["time_s"], r["status"], r.get("trial", 1)])


def write_results_table_md(path: str, runs: List[Dict]) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    headers = ["optimizer", "lr", "acc", "time_s", "status", "trial"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in runs:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["optimizer"]),
                    str(r["lr"]),
                    str(r["acc"]),
                    f"{r['time_s']:.2f}",
                    str(r["status"]),
                    str(r.get("trial", 1)),
                ]
            )
            + " |"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def maybe_plot_figures(reports_dir: str, runs: List[Dict]) -> Dict[str, Optional[str]]:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not available; skipping figures")
        return {"acc_fig": None, "time_fig": None}

    ok_runs = [r for r in runs if r["status"] == "ok" and r["acc"] is not None]
    if not ok_runs:
        return {"acc_fig": None, "time_fig": None}

    acc_path = os.path.join(reports_dir, "fig_accuracy_vs_lr.png")
    time_path = os.path.join(reports_dir, "fig_time_vs_lr.png")

    for metric, y_key, out_path, ylabel in [
        ("acc", "acc", acc_path, "Accuracy"),
        ("time", "time_s", time_path, "Time (s)"),
    ]:
        plt.figure()
        for opt in sorted({r["optimizer"] for r in ok_runs}):
            xs = [r["lr"] for r in ok_runs if r["optimizer"] == opt]
            ys = [r[y_key] for r in ok_runs if r["optimizer"] == opt]
            plt.plot(xs, ys, marker="o", label=opt)
        plt.xscale("log")
        plt.xlabel("Learning rate (log scale)")
        plt.ylabel(ylabel)
        plt.title(f"{ylabel} vs Learning Rate")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()
        if metric == "acc":
            acc_path = out_path
        else:
            time_path = out_path

    return {"acc_fig": acc_path, "time_fig": time_path}


def write_report(
    reports_dir: str,
    table_md_name: str,
    acc_fig: Optional[str],
    time_fig: Optional[str],
    protocol_a: Dict,
    best_adam: Optional[Dict],
    best_sgd: Optional[Dict],
) -> None:
    ensure_dir(reports_dir)
    report_path = os.path.join(reports_dir, "report.md")
    lines = []
    lines.append("# MNIST LR Fairness: Adam vs SGD")
    lines.append("")
    lines.append("This is a quick, casual write-up of a small MNIST experiment about learning rates and fairness.")
    lines.append("")
    lines.append("## Setup")
    lines.append("- Dataset: MNIST")
    lines.append("- Model: 784 -> 128 -> 10 MLP")
    lines.append("- Loss: CrossEntropy")
    lines.append("")
    lines.append("## What I tested")
    lines.append("- Protocol A: same learning rate for Adam and SGD")
    lines.append("- Protocol B: small LR sweep for each optimizer (equal tuning budget)")
    lines.append("")
    lines.append("## Results")
    lines.append(f"- Protocol A (same LR={protocol_a['same_lr']}): SGD acc={protocol_a['sgd_acc']}, Adam acc={protocol_a['adam_acc']}")
    lines.append(f"- Protocol B best Adam: lr={best_adam['lr'] if best_adam else None}, acc={best_adam['acc'] if best_adam else None}")
    lines.append(f"- Protocol B best SGD: lr={best_sgd['lr'] if best_sgd else None}, acc={best_sgd['acc'] if best_sgd else None}")
    lines.append("")
    lines.append("### Table")
    lines.append(f"- {table_md_name}")
    lines.append("")
    lines.append("### Figures")
    if acc_fig:
        lines.append(f"- {os.path.basename(acc_fig)}")
    else:
        lines.append("- Accuracy figure not generated")
    if time_fig:
        lines.append(f"- {os.path.basename(time_fig)}")
    else:
        lines.append("- Time figure not generated")
    lines.append("")
    lines.append("## Takeaways")
    lines.append("Same-LR comparisons can flatter one optimizer. The equal-budget sweep is usually the more honest read.")
    lines.append("Depending on the sweep, the winner can even flip.")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST LR fairness: same LR vs equal-budget sweep")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "fashion_mnist"])
    parser.add_argument("--same-lr", type=float, default=DEFAULT_SAME_LR)
    parser.add_argument(
        "--adam-lrs",
        type=str,
        default=",".join(str(x) for x in DEFAULT_ADAM_LRS),
    )
    parser.add_argument(
        "--sgd-lrs",
        type=str,
        default=",".join(str(x) for x in DEFAULT_SGD_LRS),
    )
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--reports-dir", type=str, default=None)
    parser.add_argument("--trials-per-lr", type=int, default=1)

    args = parser.parse_args()

    # Reduce thread usage to avoid OpenMP shared memory errors on some systems.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    adam_lrs = parse_lr_list(args.adam_lrs)
    sgd_lrs = parse_lr_list(args.sgd_lrs)

    print("Parsed Adam LRs:", adam_lrs)
    print("Parsed SGD LRs:", sgd_lrs)

    device = get_device()
    print("Device:", device)

    seed_everything(args.seed)
    args.out = resolve_out_path(
        args.out,
        dataset=args.dataset,
        base_dir="results/mnist_lr_fairness",
    )
    if args.reports_dir is None:
        args.reports_dir = f"reports/mnist_lr_fairness/{args.dataset}"

    train_loader, test_loader = get_data_loaders(args.batch_size, 512, args.dataset)

    results = {
        "protocol_A": {},
        "protocol_B": {"adam": [], "sgd": [], "best": {"adam": None, "sgd": None}},
    }

    print("\n=== Protocol A: Same LR ===")
    seed_everything(args.seed)
    sgd_run = run_single(
        "sgd",
        args.same_lr,
        args.seed,
        train_loader,
        test_loader,
        device,
        args.epochs,
        trial=1,
    )
    seed_everything(args.seed)
    adam_run = run_single(
        "adam",
        args.same_lr,
        args.seed,
        train_loader,
        test_loader,
        device,
        args.epochs,
        trial=1,
    )

    results["protocol_A"] = {
        "same_lr": args.same_lr,
        "sgd_acc": sgd_run["acc"],
        "adam_acc": adam_run["acc"],
    }
    print(f"Protocol A results: SGD acc={sgd_run['acc']}, Adam acc={adam_run['acc']}")

    print("\n=== Protocol B: Equal Tuning Budget ===")
    for optimizer_name, lrs in [("adam", adam_lrs), ("sgd", sgd_lrs)]:
        for lr in lrs:
            for trial in range(1, max(1, args.trials_per_lr) + 1):
                run = run_single(
                    optimizer_name,
                    lr,
                    args.seed,
                    train_loader,
                    test_loader,
                    device,
                    args.epochs,
                    trial=trial,
                )
                results["protocol_B"][optimizer_name].append(run)
                print(
                    f"  {optimizer_name:4s} | lr={lr:<8g} | acc={run['acc']} | time_s={run['time_s']:.2f} | status={run['status']} | trial={trial}"
                )

    best_adam = best_run(results["protocol_B"]["adam"])
    best_sgd = best_run(results["protocol_B"]["sgd"])
    results["protocol_B"]["best"]["adam"] = {"lr": best_adam["lr"], "acc": best_adam["acc"]} if best_adam else None
    results["protocol_B"]["best"]["sgd"] = {"lr": best_sgd["lr"], "acc": best_sgd["acc"]} if best_sgd else None

    print("\nBest-of-sweep summary:")
    print("  Adam:", results["protocol_B"]["best"]["adam"])
    print("  SGD:", results["protocol_B"]["best"]["sgd"])

    metadata = {
        "seed": args.seed,
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "dataset": args.dataset,
        "timestamp": dt.datetime.now().isoformat(),
        "pytorch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
    }

    results_payload = {"metadata": metadata, **results}
    write_results_json(args.out, results_payload)

    all_runs = results["protocol_B"]["adam"] + results["protocol_B"]["sgd"]
    reports_dir = args.reports_dir
    ensure_dir(reports_dir)
    csv_path = os.path.join(reports_dir, "results_table.csv")
    md_path = os.path.join(reports_dir, "results_table.md")
    write_results_csv(csv_path, all_runs)
    write_results_table_md(md_path, all_runs)
    figs = maybe_plot_figures(reports_dir, all_runs)

    write_report(
        reports_dir,
        os.path.basename(md_path),
        figs.get("acc_fig"),
        figs.get("time_fig"),
        results["protocol_A"],
        best_adam,
        best_sgd,
    )

    print(f"\nWrote results JSON to {args.out}")
    print(f"Wrote report artifacts to {reports_dir}")


if __name__ == "__main__":
    main()
