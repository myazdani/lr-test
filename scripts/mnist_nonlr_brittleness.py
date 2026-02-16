"""
MNIST non-LR hyperparameter brittleness demo.

What this demonstrates
- Even when learning rate is fixed and identical, non-LR hyperparameters can
  materially shift optimizer outcomes.
- Same-LR comparisons can still be misleading if tuning budgets differ.

How to run
- conda activate ml
- python -u scripts/mnist_nonlr_brittleness.py --protocols A,B --epochs 3 --trials 30
- python -u scripts/mnist_nonlr_brittleness.py --protocols A,B,C --epochs 3 --trials 30
"""

import argparse
import datetime as dt
import json
import math
import os
import random
import time
from itertools import product
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_SHM", "0")
os.environ.setdefault("KMP_DISABLE_SHM", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms


DEFAULT_BATCH_SIZES = [32, 64, 128, 256]
DEFAULT_DROPOUTS = [0.0, 0.1, 0.2, 0.3, 0.5]
DEFAULT_SGD_MOMENTUMS = [0.0, 0.5, 0.9, 0.95]
DEFAULT_ADAM_BETA1 = [0.8, 0.9, 0.95]
DEFAULT_ADAM_BETA2 = [0.98, 0.99, 0.999]
DEFAULT_ADAM_EPS = [1e-8, 1e-7, 1e-6]


def parse_float_list(value: str) -> List[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def parse_int_list(value: str) -> List[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def parse_protocols(value: str) -> List[str]:
    protocols = [x.strip().upper() for x in value.split(",") if x.strip()]
    valid = {"A", "B", "C"}
    if not protocols or any(p not in valid for p in protocols):
        raise ValueError("Invalid protocols. Use comma list from: A,B,C")
    return protocols


def str2bool(value: str) -> bool:
    v = value.strip().lower()
    if v in {"1", "true", "t", "yes", "y"}:
        return True
    if v in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid bool value: {value}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("MPS requested but not available")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def resolve_out_path(out_arg: Optional[str]) -> str:
    default_out = "results/mnist_nonlr_brittleness/results.json"
    if out_arg is None:
        return default_out
    if out_arg.endswith(os.sep) or os.path.isdir(out_arg):
        return os.path.join(out_arg, "results.json")
    root, ext = os.path.splitext(out_arg)
    if ext.lower() != ".json":
        return os.path.join(out_arg, "results.json")
    return out_arg


def build_model(dropout: float) -> nn.Module:
    layers: List[nn.Module] = [
        nn.Flatten(),
        nn.Linear(28 * 28, 128),
        nn.ReLU(),
    ]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(128, 10))
    return nn.Sequential(*layers)


def get_data_loaders(
    batch_size: int,
    seed: int,
    test_batch_size: int = 512,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    train_ds = torchvision.datasets.MNIST(
        root="data/MNIST",
        train=True,
        download=True,
        transform=transform,
    )
    test_ds = torchvision.datasets.MNIST(
        root="data/MNIST",
        train=False,
        download=True,
        transform=transform,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, test_loader


def make_optimizer(
    optimizer_name: str,
    model: nn.Module,
    lr: float,
    weight_decay: float,
    momentum: Optional[float] = None,
    nesterov: Optional[bool] = None,
    beta1: Optional[float] = None,
    beta2: Optional[float] = None,
    eps: Optional[float] = None,
    amsgrad: Optional[bool] = None,
) -> optim.Optimizer:
    if optimizer_name == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum if momentum is not None else 0.9,
            nesterov=bool(nesterov) if nesterov is not None else False,
            weight_decay=weight_decay,
            dampening=0.0,
        )
    if optimizer_name == "adam":
        b1 = beta1 if beta1 is not None else 0.9
        b2 = beta2 if beta2 is not None else 0.999
        return optim.Adam(
            model.parameters(),
            lr=lr,
            betas=(b1, b2),
            eps=eps if eps is not None else 1e-8,
            weight_decay=weight_decay,
            amsgrad=bool(amsgrad) if amsgrad is not None else False,
        )
    raise ValueError(f"Unknown optimizer: {optimizer_name}")


def train_and_eval(
    *,
    optimizer_name: str,
    trial_id: int,
    lr: float,
    batch_size: int,
    dropout: float,
    weight_decay: float,
    epochs: int,
    seed: int,
    device: torch.device,
    momentum: Optional[float] = None,
    nesterov: Optional[bool] = None,
    beta1: Optional[float] = None,
    beta2: Optional[float] = None,
    eps: Optional[float] = None,
    amsgrad: Optional[bool] = None,
    protocol: str,
) -> Dict:
    # Trial-level reseed for comparable init distribution.
    seed_everything(seed)
    model = build_model(dropout).to(device)
    train_loader, test_loader = get_data_loaders(batch_size=batch_size, seed=seed)
    optimizer = make_optimizer(
        optimizer_name=optimizer_name,
        model=model,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        nesterov=nesterov,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        amsgrad=amsgrad,
    )
    criterion = nn.CrossEntropyLoss()

    start = time.time()
    status = "ok"
    epoch_losses: List[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                status = "failed"
                break
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1
        mean_loss = total_loss / max(1, steps)
        epoch_losses.append(mean_loss)
        print(f"    epoch {epoch}: mean train loss {mean_loss:.4f}")
        if status == "failed":
            break

    acc: Optional[float] = None
    if status == "ok":
        model = model.to(torch.device("cpu"))
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in test_loader:
                logits = model(x)
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        acc = correct / max(1, total)

    elapsed = time.time() - start
    result = {
        "protocol": protocol,
        "optimizer": optimizer_name,
        "trial_id": trial_id,
        "lr": lr,
        "batch_size": batch_size,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "momentum": momentum,
        "nesterov": nesterov,
        "beta1": beta1,
        "beta2": beta2,
        "eps": eps,
        "amsgrad": amsgrad,
        "epochs": epochs,
        "update_steps": len(train_loader) * epochs,
        "epoch_losses": epoch_losses,
        "acc": acc,
        "time_s": elapsed,
        "status": status,
    }
    return result


def best_trial(trials: List[Dict]) -> Optional[Dict]:
    good = [t for t in trials if t["status"] == "ok" and t["acc"] is not None]
    if not good:
        return None
    return max(good, key=lambda t: t["acc"])


def sample_weight_decay(rng: random.Random, wd_min: float, wd_max: float, zero_prob: float = 0.2) -> float:
    if wd_min < 0 or wd_max < 0 or wd_max < wd_min:
        raise ValueError("Invalid weight decay bounds")
    if wd_max == 0:
        return 0.0
    if wd_min == 0 and rng.random() < zero_prob:
        return 0.0
    lower = max(wd_min, 1e-12)
    log_value = rng.uniform(math.log10(lower), math.log10(wd_max))
    return float(10 ** log_value)


def random_configs(
    *,
    optimizer_name: str,
    trials: int,
    rng: random.Random,
    batch_sizes: Sequence[int],
    dropouts: Sequence[float],
    wd_min: float,
    wd_max: float,
    sgd_momentums: Sequence[float],
    adam_beta1: Sequence[float],
    adam_beta2: Sequence[float],
    adam_eps: Sequence[float],
    enable_amsgrad: bool,
) -> List[Dict]:
    cfgs: List[Dict] = []
    for _ in range(trials):
        cfg: Dict = {
            "batch_size": rng.choice(list(batch_sizes)),
            "dropout": rng.choice(list(dropouts)),
            "weight_decay": sample_weight_decay(rng, wd_min=wd_min, wd_max=wd_max),
        }
        if optimizer_name == "sgd":
            momentum = rng.choice(list(sgd_momentums))
            nesterov = rng.choice([False, True]) if momentum > 0 else False
            cfg.update({"momentum": momentum, "nesterov": nesterov})
        else:
            cfg.update(
                {
                    "beta1": rng.choice(list(adam_beta1)),
                    "beta2": rng.choice(list(adam_beta2)),
                    "eps": rng.choice(list(adam_eps)),
                    "amsgrad": rng.choice([False, True]) if enable_amsgrad else False,
                }
            )
        cfgs.append(cfg)
    return cfgs


def grid_configs(
    *,
    optimizer_name: str,
    trials: int,
    rng: random.Random,
    batch_sizes: Sequence[int],
    dropouts: Sequence[float],
    wd_min: float,
    wd_max: float,
    sgd_momentums: Sequence[float],
    adam_beta1: Sequence[float],
    adam_beta2: Sequence[float],
    adam_eps: Sequence[float],
    enable_amsgrad: bool,
) -> List[Dict]:
    wd_values: List[float] = [0.0]
    if wd_max > 0:
        lo = max(wd_min, 1e-8)
        wd_values.extend([lo, min(1e-4, wd_max), min(1e-3, wd_max), wd_max])
        wd_values = sorted(set(round(x, 12) for x in wd_values if wd_min <= x <= wd_max or x == 0.0))

    common = list(product(batch_sizes, wd_values, dropouts))
    cfgs: List[Dict] = []
    if optimizer_name == "sgd":
        for b, wd, do in common:
            for mom in sgd_momentums:
                nesterov_values = [False, True] if mom > 0 else [False]
                for n in nesterov_values:
                    cfgs.append(
                        {
                            "batch_size": b,
                            "weight_decay": wd,
                            "dropout": do,
                            "momentum": mom,
                            "nesterov": n,
                        }
                    )
    else:
        amsgrad_values = [False, True] if enable_amsgrad else [False]
        for b, wd, do in common:
            for b1 in adam_beta1:
                for b2 in adam_beta2:
                    for eps in adam_eps:
                        for amsgrad in amsgrad_values:
                            cfgs.append(
                                {
                                    "batch_size": b,
                                    "weight_decay": wd,
                                    "dropout": do,
                                    "beta1": b1,
                                    "beta2": b2,
                                    "eps": eps,
                                    "amsgrad": amsgrad,
                                }
                            )
    rng.shuffle(cfgs)
    return cfgs[:trials]


def print_trial_row(trial: Dict) -> None:
    print(
        f"  {trial['optimizer']:4s} | id={trial['trial_id']:02d} | "
        f"bs={trial['batch_size']:<3} | wd={trial['weight_decay']:<9.2e} | do={trial['dropout']:<3} | "
        f"mom={trial['momentum']} | nest={trial['nesterov']} | "
        f"b1={trial['beta1']} | b2={trial['beta2']} | eps={trial['eps']} | ams={trial['amsgrad']} | "
        f"acc={trial['acc']} | t={trial['time_s']:.2f}s | status={trial['status']}"
    )


def write_results_table_md(path: str, rows: List[Dict]) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    headers = [
        "protocol",
        "optimizer",
        "trial_id",
        "lr",
        "batch_size",
        "weight_decay",
        "dropout",
        "momentum",
        "nesterov",
        "beta1",
        "beta2",
        "eps",
        "amsgrad",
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


def maybe_plot(reports_dir: str, rows: List[Dict]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not available; skipping plots")
        return

    ensure_dir(reports_dir)
    good = [r for r in rows if r.get("status") == "ok" and r.get("acc") is not None]
    if not good:
        return

    fig1 = os.path.join(reports_dir, "fig_accuracy_vs_trial.png")
    plt.figure()
    for opt in ["sgd", "adam"]:
        pts = [r for r in good if r["optimizer"] == opt and r["protocol"] in {"B", "C"}]
        if not pts:
            continue
        xs = [r["trial_id"] for r in pts]
        ys = [r["acc"] for r in pts]
        plt.plot(xs, ys, marker="o", linestyle="none", label=opt)
    plt.xlabel("Trial ID")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Trial")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig1)
    plt.close()

    fig2 = os.path.join(reports_dir, "fig_accuracy_distributions.png")
    plt.figure()
    sgd_acc = [r["acc"] for r in good if r["optimizer"] == "sgd"]
    adam_acc = [r["acc"] for r in good if r["optimizer"] == "adam"]
    plt.hist([sgd_acc, adam_acc], bins=10, label=["sgd", "adam"], alpha=0.7)
    plt.xlabel("Accuracy")
    plt.ylabel("Count")
    plt.title("Accuracy Distributions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig2)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST non-LR hyperparameter brittleness experiment")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps"])
    parser.add_argument("--protocols", type=str, default="A,B")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--search", type=str, default="random", choices=["random", "grid"])
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--batch-sizes", type=str, default="32,64,128,256")
    parser.add_argument("--dropouts", type=str, default="0,0.1,0.2,0.3,0.5")
    parser.add_argument("--wd-min", type=float, default=0.0)
    parser.add_argument("--wd-max", type=float, default=1e-2)
    parser.add_argument("--sgd-momentums", type=str, default="0,0.5,0.9,0.95")
    parser.add_argument("--adam-beta1", type=str, default="0.8,0.9,0.95")
    parser.add_argument("--adam-beta2", type=str, default="0.98,0.99,0.999")
    parser.add_argument("--adam-eps", type=str, default="1e-8,1e-7,1e-6")
    parser.add_argument("--enable-amsgrad", type=str2bool, default=True)
    parser.add_argument("--plot", type=str2bool, default=False)
    parser.add_argument("--reports-dir", type=str, default="reports/mnist_nonlr_brittleness")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    protocols = parse_protocols(args.protocols)
    out_path = resolve_out_path(args.out)
    batch_sizes = parse_int_list(args.batch_sizes)
    dropouts = parse_float_list(args.dropouts)
    sgd_momentums = parse_float_list(args.sgd_momentums)
    adam_beta1 = parse_float_list(args.adam_beta1)
    adam_beta2 = parse_float_list(args.adam_beta2)
    adam_eps = parse_float_list(args.adam_eps)
    device = resolve_device(args.device)
    seed_everything(args.seed)
    rng = random.Random(args.seed)

    print(f"Fixed LR (never swept): {args.lr}")
    print(f"Device: {device}")
    print(f"Protocols: {protocols}")
    print(f"Batch sizes: {batch_sizes}")
    print(f"Dropouts: {dropouts}")

    metadata = {
        "timestamp": dt.datetime.now().isoformat(),
        "device": str(device),
        "seed": args.seed,
        "epochs": args.epochs,
        "lr_fixed": args.lr,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "search": args.search,
        "trials_per_optimizer": args.trials,
    }
    results: Dict = {"metadata": metadata}
    all_rows: List[Dict] = []

    if "A" in protocols:
        print("\n=== Protocol A: Same LR + Default non-LR ===")
        sgd_a = train_and_eval(
            optimizer_name="sgd",
            trial_id=1,
            lr=args.lr,
            batch_size=128,
            dropout=0.0,
            weight_decay=0.0,
            momentum=0.9,
            nesterov=False,
            epochs=args.epochs,
            seed=args.seed,
            device=device,
            protocol="A",
        )
        print_trial_row(sgd_a)
        adam_a = train_and_eval(
            optimizer_name="adam",
            trial_id=1,
            lr=args.lr,
            batch_size=128,
            dropout=0.0,
            weight_decay=0.0,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            amsgrad=False,
            epochs=args.epochs,
            seed=args.seed,
            device=device,
            protocol="A",
        )
        print_trial_row(adam_a)
        delta_a = None
        if sgd_a["acc"] is not None and adam_a["acc"] is not None:
            delta_a = adam_a["acc"] - sgd_a["acc"]
        print(f"Protocol A summary: best SGD={sgd_a['acc']}, best Adam={adam_a['acc']}, delta(adam-sgd)={delta_a}")
        results["protocol_A"] = {"sgd": sgd_a, "adam": adam_a, "delta_adam_minus_sgd": delta_a}
        all_rows.extend([sgd_a, adam_a])

    if "B" in protocols:
        print("\n=== Protocol B: Same LR + Equal-Budget non-LR sweep ===")
        get_cfgs = random_configs if args.search == "random" else grid_configs
        sgd_cfgs = get_cfgs(
            optimizer_name="sgd",
            trials=args.trials,
            rng=rng,
            batch_sizes=batch_sizes,
            dropouts=dropouts,
            wd_min=args.wd_min,
            wd_max=args.wd_max,
            sgd_momentums=sgd_momentums,
            adam_beta1=adam_beta1,
            adam_beta2=adam_beta2,
            adam_eps=adam_eps,
            enable_amsgrad=args.enable_amsgrad,
        )
        adam_cfgs = get_cfgs(
            optimizer_name="adam",
            trials=args.trials,
            rng=rng,
            batch_sizes=batch_sizes,
            dropouts=dropouts,
            wd_min=args.wd_min,
            wd_max=args.wd_max,
            sgd_momentums=sgd_momentums,
            adam_beta1=adam_beta1,
            adam_beta2=adam_beta2,
            adam_eps=adam_eps,
            enable_amsgrad=args.enable_amsgrad,
        )

        sgd_trials: List[Dict] = []
        adam_trials: List[Dict] = []
        for i, cfg in enumerate(sgd_cfgs, start=1):
            trial = train_and_eval(
                optimizer_name="sgd",
                trial_id=i,
                lr=args.lr,
                batch_size=cfg["batch_size"],
                dropout=cfg["dropout"],
                weight_decay=cfg["weight_decay"],
                momentum=cfg["momentum"],
                nesterov=cfg["nesterov"],
                epochs=args.epochs,
                seed=args.seed,
                device=device,
                protocol="B",
            )
            print_trial_row(trial)
            sgd_trials.append(trial)
        for i, cfg in enumerate(adam_cfgs, start=1):
            trial = train_and_eval(
                optimizer_name="adam",
                trial_id=i,
                lr=args.lr,
                batch_size=cfg["batch_size"],
                dropout=cfg["dropout"],
                weight_decay=cfg["weight_decay"],
                beta1=cfg["beta1"],
                beta2=cfg["beta2"],
                eps=cfg["eps"],
                amsgrad=cfg["amsgrad"],
                epochs=args.epochs,
                seed=args.seed,
                device=device,
                protocol="B",
            )
            print_trial_row(trial)
            adam_trials.append(trial)

        best_sgd = best_trial(sgd_trials)
        best_adam = best_trial(adam_trials)
        delta_b = None
        if best_sgd and best_adam:
            delta_b = best_adam["acc"] - best_sgd["acc"]
        print(f"Protocol B summary: best SGD={best_sgd}, best Adam={best_adam}, delta(adam-sgd)={delta_b}")
        results["protocol_B"] = {
            "equal_budget": True,
            "lr_fixed": args.lr,
            "sgd_trials": sgd_trials,
            "adam_trials": adam_trials,
            "best": {"sgd": best_sgd, "adam": best_adam, "delta_adam_minus_sgd": delta_b},
        }
        all_rows.extend(sgd_trials)
        all_rows.extend(adam_trials)

    if "C" in protocols:
        print("\n=== Protocol C: Same LR + Asymmetric non-LR sweep (NOT FAIR) ===")
        get_cfgs = random_configs if args.search == "random" else grid_configs

        adam_cfgs = get_cfgs(
            optimizer_name="adam",
            trials=args.trials,
            rng=rng,
            batch_sizes=batch_sizes,
            dropouts=dropouts,
            wd_min=args.wd_min,
            wd_max=args.wd_max,
            sgd_momentums=sgd_momentums,
            adam_beta1=adam_beta1,
            adam_beta2=adam_beta2,
            adam_eps=adam_eps,
            enable_amsgrad=args.enable_amsgrad,
        )
        adam_tuned_trials = []
        for i, cfg in enumerate(adam_cfgs, start=1):
            trial = train_and_eval(
                optimizer_name="adam",
                trial_id=i,
                lr=args.lr,
                batch_size=cfg["batch_size"],
                dropout=cfg["dropout"],
                weight_decay=cfg["weight_decay"],
                beta1=cfg["beta1"],
                beta2=cfg["beta2"],
                eps=cfg["eps"],
                amsgrad=cfg["amsgrad"],
                epochs=args.epochs,
                seed=args.seed,
                device=device,
                protocol="C",
            )
            print_trial_row(trial)
            adam_tuned_trials.append(trial)
        sgd_default = train_and_eval(
            optimizer_name="sgd",
            trial_id=1,
            lr=args.lr,
            batch_size=128,
            dropout=0.0,
            weight_decay=0.0,
            momentum=0.9,
            nesterov=False,
            epochs=args.epochs,
            seed=args.seed,
            device=device,
            protocol="C",
        )
        print_trial_row(sgd_default)

        sgd_cfgs = get_cfgs(
            optimizer_name="sgd",
            trials=args.trials,
            rng=rng,
            batch_sizes=batch_sizes,
            dropouts=dropouts,
            wd_min=args.wd_min,
            wd_max=args.wd_max,
            sgd_momentums=sgd_momentums,
            adam_beta1=adam_beta1,
            adam_beta2=adam_beta2,
            adam_eps=adam_eps,
            enable_amsgrad=args.enable_amsgrad,
        )
        sgd_tuned_trials = []
        for i, cfg in enumerate(sgd_cfgs, start=1):
            trial = train_and_eval(
                optimizer_name="sgd",
                trial_id=i,
                lr=args.lr,
                batch_size=cfg["batch_size"],
                dropout=cfg["dropout"],
                weight_decay=cfg["weight_decay"],
                momentum=cfg["momentum"],
                nesterov=cfg["nesterov"],
                epochs=args.epochs,
                seed=args.seed,
                device=device,
                protocol="C",
            )
            print_trial_row(trial)
            sgd_tuned_trials.append(trial)
        adam_default = train_and_eval(
            optimizer_name="adam",
            trial_id=1,
            lr=args.lr,
            batch_size=128,
            dropout=0.0,
            weight_decay=0.0,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            amsgrad=False,
            epochs=args.epochs,
            seed=args.seed,
            device=device,
            protocol="C",
        )
        print_trial_row(adam_default)

        best_adam_tuned = best_trial(adam_tuned_trials)
        best_sgd_tuned = best_trial(sgd_tuned_trials)
        print(
            "Protocol C summary (asymmetric): "
            f"best Adam tuned={best_adam_tuned}, SGD default={sgd_default['acc']}; "
            f"best SGD tuned={best_sgd_tuned}, Adam default={adam_default['acc']}"
        )
        results["protocol_C"] = {
            "asymmetric": True,
            "lr_fixed": args.lr,
            "pass_1": {"adam_tuned_trials": adam_tuned_trials, "sgd_default": sgd_default},
            "pass_2": {"sgd_tuned_trials": sgd_tuned_trials, "adam_default": adam_default},
            "best": {"adam_tuned": best_adam_tuned, "sgd_tuned": best_sgd_tuned},
        }
        all_rows.extend(adam_tuned_trials)
        all_rows.extend([sgd_default])
        all_rows.extend(sgd_tuned_trials)
        all_rows.extend([adam_default])

    # LR invariant safety check.
    for row in all_rows:
        if row["lr"] != args.lr:
            raise RuntimeError(f"LR invariant violated: found {row['lr']} != fixed {args.lr}")

    ensure_dir(os.path.dirname(out_path) or ".")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    ensure_dir(args.reports_dir)
    table_path = os.path.join(args.reports_dir, "results_table.md")
    write_results_table_md(table_path, all_rows)
    if args.plot:
        maybe_plot(args.reports_dir, all_rows)

    print(f"\nWrote results JSON to {out_path}")
    print(f"Wrote table to {table_path}")
    if args.plot:
        print(f"Wrote plots to {args.reports_dir}")


if __name__ == "__main__":
    main()
