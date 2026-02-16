"""
MNIST architecture + hyperparameter fairness demo.

What this demonstrates
- Light LR tuning can make a Residual MLP look better than a Standard MLP.
- But extra tuning of non-LR hyperparameters for only one model can flip the result.
- A final equal-budget non-LR sweep restores fairness.

How to run
- conda activate ML
- python scripts/mnist_arch_hparam_fairness.py --stage all
- python scripts/mnist_arch_hparam_fairness.py --dataset fashion_mnist

Outputs
- JSON: results/mnist_arch_hparam_fairness/<dataset>/results.json
- Reports: reports/mnist_arch_hparam_fairness/<dataset>/
"""

import argparse
import datetime as dt
import json
import os
import random
import time
from itertools import product
from typing import Dict, Iterable, List, Optional, Tuple

# Avoid OpenMP shared memory issues on some macOS setups.
os.environ.setdefault("KMP_SHM", "0")
os.environ.setdefault("KMP_DISABLE_SHM", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms


DEFAULT_LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
DEFAULT_BATCH_SIZES = [64, 128, 256]
DEFAULT_WEIGHT_DECAYS = [0.0, 1e-4, 1e-3]
DEFAULT_DROPOUTS = [0.0, 0.1, 0.2]
DEFAULT_WIDTH = 2024


def parse_float_list(arg: str) -> List[float]:
    if not arg:
        return []
    return [float(x.strip()) for x in arg.split(",") if x.strip()]


def parse_int_list(arg: str) -> List[int]:
    if not arg:
        return []
    return [int(x.strip()) for x in arg.split(",") if x.strip()]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def get_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("MPS requested but not available")
    # auto
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class StandardMLP(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        layers: List[nn.Module] = []
        in_dim = 28 * 28
        for _ in range(3):
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = width
        layers.append(nn.Linear(width, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.fc2 = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self.relu(h)
        if self.dropout is not None:
            h = self.dropout(h)
        h = self.fc2(h)
        x = x + h
        return self.relu(x)


class ResidualMLP(nn.Module):
    def __init__(self, width: int, dropout: float, blocks: int = 2) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.in_proj = nn.Linear(28 * 28, width)
        self.relu = nn.ReLU()
        self.blocks = nn.Sequential(*[ResidualBlock(width, dropout) for _ in range(blocks)])
        self.out = nn.Linear(width, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.relu(self.in_proj(x))
        x = self.blocks(x)
        return self.out(x)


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


def build_model(arch: str, width: int, dropout: float) -> nn.Module:
    if arch == "standard":
        return StandardMLP(width=width, dropout=dropout)
    if arch == "residual":
        return ResidualMLP(width=width, dropout=dropout, blocks=2)
    raise ValueError(f"Unknown arch: {arch}")


def make_optimizer(name: str, params, lr: float, weight_decay: float) -> optim.Optimizer:
    if name != "adam":
        raise ValueError("Only Adam is supported for this experiment")
    return optim.Adam(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)


def train_one_epoch(
    model: nn.Module,
    optimizer: optim.Optimizer,
    train_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[float, bool]:
    criterion = nn.CrossEntropyLoss()
    model.train()
    total_loss = 0.0
    steps = 0
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        if not torch.isfinite(loss):
            return float("nan"), False
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        steps += 1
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
            correct += (preds.cpu() == target.cpu()).sum().item()
            total += target.size(0)
    return correct / max(1, total)


def run_trial(
    stage: str,
    arch: str,
    lr: float,
    batch_size: int,
    weight_decay: float,
    dropout: float,
    width: int,
    epochs: int,
    seed: int,
    device: torch.device,
    optimizer_name: str,
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
) -> Dict:
    seed_everything(seed)
    model = build_model(arch, width=width, dropout=dropout).to(device)
    optimizer = make_optimizer(optimizer_name, model.parameters(), lr=lr, weight_decay=weight_decay)

    start = time.time()
    ok = True
    for epoch in range(1, epochs + 1):
        mean_loss, ok = train_one_epoch(model, optimizer, train_loader, device)
        print(f"  epoch {epoch}: mean train loss {mean_loss:.4f}")
        if not ok:
            break
    elapsed = time.time() - start

    if not ok:
        return {
            "stage": stage,
            "arch": arch,
            "lr": lr,
            "batch_size": batch_size,
            "weight_decay": weight_decay,
            "dropout": dropout,
            "acc": None,
            "time_s": elapsed,
            "status": "failed",
        }

    # Evaluate on CPU for stability across backends (MPS can be finicky).
    eval_device = torch.device("cpu")
    model_cpu = model.to(eval_device)
    acc = evaluate(model_cpu, test_loader, eval_device)
    return {
        "stage": stage,
        "arch": arch,
        "lr": lr,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "acc": acc,
        "time_s": elapsed,
        "status": "ok",
    }


def best_by_acc(trials: List[Dict]) -> Optional[Dict]:
    ok_trials = [t for t in trials if t["status"] == "ok" and t["acc"] is not None]
    if not ok_trials:
        return None
    return max(ok_trials, key=lambda t: t["acc"])


def format_row(trial: Dict) -> str:
    return (
        f"  {trial['arch']:<8} | lr={trial['lr']:<8g} | bs={trial['batch_size']:<4} "
        f"| wd={trial['weight_decay']:<6g} | do={trial['dropout']:<4g} "
        f"| acc={trial['acc']} | time_s={trial['time_s']:.2f} | status={trial['status']}"
    )


def grid_or_random_search(
    batch_sizes: List[int],
    weight_decays: List[float],
    dropouts: List[float],
    mode: str,
    max_trials: int,
    seed: int,
) -> List[Tuple[int, float, float]]:
    combos = list(product(batch_sizes, weight_decays, dropouts))
    if mode == "grid":
        return combos
    if mode == "random":
        rng = random.Random(seed)
        rng.shuffle(combos)
        return combos[: min(max_trials, len(combos))]
    raise ValueError(f"Unknown nonlr-search mode: {mode}")


def ensure_out_dir(path: str) -> None:
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)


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


def write_results_csv(path: str, rows: List[Dict]) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    import csv

    headers = [
        "stage",
        "arch",
        "lr",
        "batch_size",
        "weight_decay",
        "dropout",
        "acc",
        "time_s",
        "status",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in rows:
            writer.writerow({h: r.get(h) for h in headers})


def write_results_table_md(path: str, rows: List[Dict]) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    headers = [
        "stage",
        "arch",
        "lr",
        "batch_size",
        "weight_decay",
        "dropout",
        "acc",
        "time_s",
        "status",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(h)) for h in headers) + " |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def maybe_plot_figures(reports_dir: str, data: Dict) -> Dict[str, Optional[str]]:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not available; skipping figures")
        return {"stage1": None, "stage2": None, "stage3": None}

    ensure_dir(reports_dir)
    fig_paths: Dict[str, Optional[str]] = {"stage1": None, "stage2": None, "stage3": None}

    # Stage 1: acc vs lr for each arch
    s1 = data.get("stage1", {})
    plt.figure()
    for arch in ["standard", "residual"]:
        trials = s1.get(arch, [])
        lrs = [t["lr"] for t in trials]
        accs = [t["acc"] for t in trials]
        if lrs:
            plt.plot(lrs, accs, marker="o", label=arch)
    plt.xscale("log")
    plt.xlabel("Learning rate (log scale)")
    plt.ylabel("Accuracy")
    plt.title("Stage 1: Accuracy vs LR")
    plt.legend()
    plt.tight_layout()
    fig1 = os.path.join(reports_dir, "arch_fig_stage1_acc_vs_lr.png")
    plt.savefig(fig1)
    plt.close()
    fig_paths["stage1"] = fig1

    # Stage 2: Standard sweep acc by trial index
    s2_trials = data.get("stage2", {}).get("standard_sweep", [])
    if s2_trials:
        plt.figure()
        accs = [t["acc"] for t in s2_trials]
        xs = list(range(1, len(accs) + 1))
        plt.plot(xs, accs, marker="o")
        plt.xlabel("Trial index")
        plt.ylabel("Accuracy")
        plt.title("Stage 2: Standard MLP non-LR sweep")
        plt.tight_layout()
        fig2 = os.path.join(reports_dir, "arch_fig_stage2_standard_acc.png")
        plt.savefig(fig2)
        plt.close()
        fig_paths["stage2"] = fig2

    # Stage 3: Residual sweep acc by trial index
    s3_trials = data.get("stage3", {}).get("residual_sweep", [])
    if s3_trials:
        plt.figure()
        accs = [t["acc"] for t in s3_trials]
        xs = list(range(1, len(accs) + 1))
        plt.plot(xs, accs, marker="o")
        plt.xlabel("Trial index")
        plt.ylabel("Accuracy")
        plt.title("Stage 3: Residual MLP non-LR sweep")
        plt.tight_layout()
        fig3 = os.path.join(reports_dir, "arch_fig_stage3_residual_acc.png")
        plt.savefig(fig3)
        plt.close()
        fig_paths["stage3"] = fig3

    return fig_paths


def write_report(reports_dir: str, data: Dict, fig_paths: Dict[str, Optional[str]]) -> None:
    ensure_dir(reports_dir)
    report_path = os.path.join(reports_dir, "arch_report.md")
    s1_best = data.get("stage1", {}).get("best", {})
    s2_best = data.get("stage2", {}).get("best_standard")
    s2_res = data.get("stage2", {}).get("residual_single")
    s3_best = data.get("stage3", {}).get("best_residual")

    lines = []
    lines.append("# MNIST Architecture Hyperparameter Fairness")
    lines.append("")
    lines.append("This is a short, casual write-up of an MNIST experiment about tuning fairness across model architectures.")
    lines.append("")
    lines.append("## Setup")
    lines.append("- Dataset: MNIST")
    lines.append("- Models: Standard MLP vs Residual MLP")
    lines.append("- Optimizer: Adam")
    lines.append("")
    lines.append("## What we tested")
    lines.append("- Stage 1: light LR tuning for both models")
    lines.append("- Stage 2: extra non-LR tuning only for Standard MLP")
    lines.append("- Stage 3: same non-LR tuning budget for Residual MLP")
    lines.append("")
    lines.append("## Results")
    lines.append(f"- Stage 1 best Standard: {s1_best.get('standard')}")
    lines.append(f"- Stage 1 best Residual: {s1_best.get('residual')}")
    lines.append(f"- Stage 2 best Standard: {s2_best}")
    lines.append(f"- Stage 2 Residual single-run: {s2_res}")
    lines.append(f"- Stage 3 best Residual: {s3_best}")
    lines.append("")
    lines.append("### Table")
    lines.append("- arch_results_table.md")
    lines.append("")
    lines.append("### Figures")
    if fig_paths.get("stage1"):
        lines.append("- arch_fig_stage1_acc_vs_lr.png")
        lines.append("![Stage 1 Accuracy vs LR](arch_fig_stage1_acc_vs_lr.png)")
    if fig_paths.get("stage2"):
        lines.append("- arch_fig_stage2_standard_acc.png")
        lines.append("![Stage 2 Standard Sweep](arch_fig_stage2_standard_acc.png)")
    if fig_paths.get("stage3"):
        lines.append("- arch_fig_stage3_residual_acc.png")
        lines.append("![Stage 3 Residual Sweep](arch_fig_stage3_residual_acc.png)")
    lines.append("")
    lines.append("## Takeaways")
    lines.append("Light LR tuning can make one model look better, but the story changes when you tune other knobs.")
    lines.append("Once both architectures get the same non-LR tuning budget, the comparison is fairer and more stable.")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MNIST architecture + hyperparameter fairness demo"
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps"])
    parser.add_argument("--optimizer", type=str, default="adam")
    parser.add_argument("--stage", type=str, default="all", choices=["1", "2", "3", "all"])
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "fashion_mnist"])
    parser.add_argument(
        "--lr-grid",
        type=str,
        default=",".join(str(x) for x in DEFAULT_LR_GRID),
    )
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default=",".join(str(x) for x in DEFAULT_BATCH_SIZES),
    )
    parser.add_argument(
        "--weight-decays",
        type=str,
        default=",".join(str(x) for x in DEFAULT_WEIGHT_DECAYS),
    )
    parser.add_argument(
        "--dropouts",
        type=str,
        default=",".join(str(x) for x in DEFAULT_DROPOUTS),
    )
    parser.add_argument("--nonlr-search", type=str, default="grid", choices=["grid", "random"])
    parser.add_argument("--nonlr-trials", type=int, default=12)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--reports-dir", type=str, default=None)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)

    args = parser.parse_args()

    if args.optimizer != "adam":
        raise ValueError("Only Adam optimizer is supported in this experiment")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    lr_grid = parse_float_list(args.lr_grid)
    batch_sizes = parse_int_list(args.batch_sizes)
    weight_decays = parse_float_list(args.weight_decays)
    dropouts = parse_float_list(args.dropouts)

    print("Parsed LR grid:", lr_grid)
    print("Parsed batch sizes:", batch_sizes)
    print("Parsed weight decays:", weight_decays)
    print("Parsed dropouts:", dropouts)

    device = get_device(args.device)
    print("Device:", device)

    seed_everything(args.seed)

    args.out = resolve_out_path(
        args.out,
        dataset=args.dataset,
        base_dir="results/mnist_arch_hparam_fairness",
    )
    if args.reports_dir is None:
        args.reports_dir = f"reports/mnist_arch_hparam_fairness/{args.dataset}"

    metadata = {
        "timestamp": dt.datetime.now().isoformat(),
        "device": str(device),
        "seed": args.seed,
        "epochs": args.epochs,
        "dataset": args.dataset,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
    }

    results: Dict[str, Dict] = {
        "metadata": metadata,
        "stage1": {"standard": [], "residual": [], "best": {}},
        "stage2": {},
        "stage3": {},
    }

    def run_stage1() -> Dict[str, Dict]:
        print("\n=== Stage 1: Light LR Tuning ===")
        best = {}
        for arch in ["standard", "residual"]:
            trials = []
            for lr in lr_grid:
                train_loader, test_loader = get_data_loaders(batch_size=128, test_batch_size=512, dataset_name=args.dataset)
                trial = run_trial(
                    stage="1",
                    arch=arch,
                    lr=lr,
                    batch_size=128,
                    weight_decay=0.0,
                    dropout=0.0,
                    width=args.width,
                    epochs=args.epochs,
                    seed=args.seed,
                    device=device,
                    optimizer_name=args.optimizer,
                    train_loader=train_loader,
                    test_loader=test_loader,
                )
                trials.append(trial)
                print(format_row(trial))
            results["stage1"][arch] = trials
            best_trial = best_by_acc(trials)
            best[arch] = {"lr": best_trial["lr"], "acc": best_trial["acc"]} if best_trial else None
            print(f"Best {arch}: {best[arch]}")
        results["stage1"]["best"] = best
        return best

    def ensure_stage1_best() -> Dict[str, Dict]:
        if results["stage1"].get("best"):
            return results["stage1"]["best"]
        return run_stage1()

    def run_stage2(stage1_best: Dict[str, Dict]) -> None:
        print("\n=== Stage 2: Asymmetric Non-LR Tuning ===")
        standard_lr = stage1_best["standard"]["lr"] if stage1_best.get("standard") else None
        residual_lr = stage1_best["residual"]["lr"] if stage1_best.get("residual") else None
        if standard_lr is None or residual_lr is None:
            raise RuntimeError("Stage 1 best LRs are required for Stage 2")

        search_space = grid_or_random_search(
            batch_sizes, weight_decays, dropouts, args.nonlr_search, args.nonlr_trials, args.seed
        )

        standard_trials = []
        for bs, wd, do in search_space:
            train_loader, test_loader = get_data_loaders(batch_size=bs, test_batch_size=512, dataset_name=args.dataset)
            trial = run_trial(
                stage="2",
                arch="standard",
                lr=standard_lr,
                batch_size=bs,
                weight_decay=wd,
                dropout=do,
                width=args.width,
                epochs=args.epochs,
                seed=args.seed,
                device=device,
                optimizer_name=args.optimizer,
                train_loader=train_loader,
                test_loader=test_loader,
            )
            standard_trials.append(trial)
            print(format_row(trial))

        best_standard = best_by_acc(standard_trials)
        print("Best standard after non-LR tuning:", best_standard)

        train_loader, test_loader = get_data_loaders(batch_size=128, test_batch_size=512, dataset_name=args.dataset)
        residual_single = run_trial(
            stage="2",
            arch="residual",
            lr=residual_lr,
            batch_size=128,
            weight_decay=0.0,
            dropout=0.0,
            width=args.width,
            epochs=args.epochs,
            seed=args.seed,
            device=device,
            optimizer_name=args.optimizer,
            train_loader=train_loader,
            test_loader=test_loader,
        )
        print("Residual single-run:", residual_single)

        comparison = {
            "standard_best_acc": best_standard["acc"] if best_standard else None,
            "residual_acc": residual_single["acc"],
        }
        print("Stage 2 comparison:", comparison)

        results["stage2"] = {
            "standard_sweep": standard_trials,
            "best_standard": best_standard,
            "residual_single": residual_single,
            "comparison": comparison,
        }

    def run_stage3(stage1_best: Dict[str, Dict]) -> None:
        print("\n=== Stage 3: Equal-Budget Non-LR Tuning ===")
        residual_lr = stage1_best["residual"]["lr"] if stage1_best.get("residual") else None
        if residual_lr is None:
            raise RuntimeError("Stage 1 best LR for residual is required for Stage 3")

        search_space = grid_or_random_search(
            batch_sizes, weight_decays, dropouts, args.nonlr_search, args.nonlr_trials, args.seed
        )

        residual_trials = []
        for bs, wd, do in search_space:
            train_loader, test_loader = get_data_loaders(batch_size=bs, test_batch_size=512, dataset_name=args.dataset)
            trial = run_trial(
                stage="3",
                arch="residual",
                lr=residual_lr,
                batch_size=bs,
                weight_decay=wd,
                dropout=do,
                width=args.width,
                epochs=args.epochs,
                seed=args.seed,
                device=device,
                optimizer_name=args.optimizer,
                train_loader=train_loader,
                test_loader=test_loader,
            )
            residual_trials.append(trial)
            print(format_row(trial))

        best_residual = best_by_acc(residual_trials)
        print("Best residual after equal-budget tuning:", best_residual)

        best_standard = results.get("stage2", {}).get("best_standard")
        final_comparison = {
            "standard_best_acc": best_standard["acc"] if best_standard else None,
            "residual_best_acc": best_residual["acc"] if best_residual else None,
        }
        print("Final fair comparison:", final_comparison)

        results["stage3"] = {
            "residual_sweep": residual_trials,
            "best_residual": best_residual,
            "final_comparison": final_comparison,
        }

    stage = args.stage
    if stage in ("1", "all"):
        stage1_best = run_stage1()
    else:
        print("Stage 1 not requested; running it to obtain best LRs.")
        stage1_best = run_stage1()

    if stage in ("2", "all"):
        run_stage2(stage1_best)

    if stage in ("3", "all"):
        run_stage3(stage1_best)

    ensure_out_dir(args.out)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Reports
    all_rows: List[Dict] = []
    all_rows.extend(results["stage1"].get("standard", []))
    all_rows.extend(results["stage1"].get("residual", []))
    all_rows.extend(results.get("stage2", {}).get("standard_sweep", []))
    res_single = results.get("stage2", {}).get("residual_single")
    if res_single:
        all_rows.append(res_single)
    all_rows.extend(results.get("stage3", {}).get("residual_sweep", []))

    reports_dir = args.reports_dir
    ensure_dir(reports_dir)
    csv_path = os.path.join(reports_dir, "arch_results_table.csv")
    md_path = os.path.join(reports_dir, "arch_results_table.md")
    write_results_csv(csv_path, all_rows)
    write_results_table_md(md_path, all_rows)
    fig_paths = maybe_plot_figures(reports_dir, results)
    write_report(reports_dir, results, fig_paths)

    print(f"\nWrote results to {args.out}")
    print(f"Wrote report artifacts to {reports_dir}")


if __name__ == "__main__":
    main()
