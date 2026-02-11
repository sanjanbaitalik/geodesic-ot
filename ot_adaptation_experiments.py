import os
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm
import matplotlib.pyplot as plt

import ot  # from POT


# ----------------------------
# 0. Reproducibility utilities
# ----------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------
# 1. Config dataclass
# ----------------------------

@dataclass
class ExperimentConfig:
    data_root: str = "./data"
    features_dir: str = "./features"
    results_dir: str = "./results"

    batch_size: int = 128
    num_workers: int = 4

    max_train_samples: int = 20000
    max_test_samples: int = 5000
    max_ot_samples: int = 4000

    # Probe training
    num_epochs_source: int = 25
    num_epochs_adapt: int = 25
    lr: float = 0.1
    weight_decay: float = 1e-4
    alpha_target: float = 0.95  # T_alpha threshold (95% of target acc)

    # OT
    ot_reg: float = 0.05  # entropic regularization epsilon

    seed: int = 42


# ----------------------------
# 2. Dataset & transforms
# ----------------------------

def get_transform() -> transforms.Compose:
    """Common transform to 224x224 RGB + ImageNet normalization."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_dataset(domain_name: str, root: str, train: bool) -> torch.utils.data.Dataset:
    """
    Currently supports:
      - 'cifar10'
      - 'stl10'
    Extend here if you add more domains (Office-Home, etc.).
    """
    transform = get_transform()

    if domain_name.lower() == "cifar10":
        ds = datasets.CIFAR10(root=root, train=train, download=True, transform=transform)
    elif domain_name.lower() == "stl10":
        split = "train" if train else "test"
        ds = datasets.STL10(root=root, split=split, download=True, transform=transform)
    else:
        raise ValueError(f"Unknown domain_name: {domain_name}")

    return ds


# ----------------------------
# 3. Feature extractor (ResNet-18)
# ----------------------------

class ResNetFeatureExtractor(nn.Module):
    """
    Wrap torchvision ResNet-18 to output penultimate features (512-dim).
    """
    def __init__(self):
        super().__init__()
        # Try new weights API first, fallback to pretrained=True
        try:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            base = models.resnet18(weights=weights)
        except AttributeError:
            base = models.resnet18(pretrained=True)

        # Remove final FC layer
        self.features = nn.Sequential(*list(base.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 3, 224, 224)
        feats = self.features(x)  # (N, 512, 1, 1)
        feats = feats.view(feats.size(0), -1)  # (N, 512)
        return feats


def extract_features_from_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    feats_list = []
    labels_list = []

    n_seen = 0
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Extracting features", leave=False):
            x = x.to(device, non_blocking=True)
            feats = model(x)  # (B, d)
            feats_list.append(feats.cpu().numpy())
            labels_list.append(y.numpy())
            n_seen += x.size(0)
            if max_samples is not None and n_seen >= max_samples:
                break

    X = np.concatenate(feats_list, axis=0)
    y = np.concatenate(labels_list, axis=0)
    if max_samples is not None and X.shape[0] > max_samples:
        X = X[:max_samples]
        y = y[:max_samples]
    return X, y


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def load_or_compute_features(
    domain_name: str,
    split: str,  # 'train' or 'test'
    config: ExperimentConfig,
    model: nn.Module,
    device: torch.device,
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cache features as .npz for reuse. If file exists, load; otherwise compute and save.
    """
    ensure_dir(config.features_dir)
    fname = os.path.join(config.features_dir, f"{domain_name}_{split}.npz")

    if os.path.exists(fname):
        data = np.load(fname)
        X, y = data["X"], data["y"]
        print(f"[{domain_name}/{split}] Loaded cached features: {X.shape}")
    else:
        ds = get_dataset(domain_name, config.data_root, train=(split == "train"))
        loader = DataLoader(
            ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=True,
        )
        X, y = extract_features_from_loader(model, loader, device, max_samples=None)
        np.savez_compressed(fname, X=X, y=y)
        print(f"[{domain_name}/{split}] Computed and saved features: {X.shape}")

    # Optionally sub-sample after loading
    if max_samples is not None and X.shape[0] > max_samples:
        idx = np.random.choice(X.shape[0], size=max_samples, replace=False)
        X = X[idx]
        y = y[idx]

    return X, y


# ----------------------------
# 4. OT computation (entropic W2)
# ----------------------------

def compute_entropic_w2(
    XA: np.ndarray,
    XB: np.ndarray,
    reg: float = 0.05,        # kept in signature but unused now
    max_samples: int = 4000,
    seed: int = 42,
    n_projections: int = 64,
) -> float:
    """
    Approximate the Wasserstein-2 distance between empirical feature
    distributions using Sliced W2:

    - Randomly sample directions v in R^d.
    - Project both distributions onto v.
    - In 1D, W2^2 is the mean squared difference between sorted projections.
    - Average over directions and take sqrt.

    This avoids any POT/ot issues and is robust across environments.
    """
    np.random.seed(seed)

    nA, d = XA.shape
    nB, d2 = XB.shape
    assert d == d2, "Source and target features must have same dimension."

    n = min(max_samples, nA, nB)
    if n == 0:
        return 0.0

    idxA = np.random.choice(nA, size=n, replace=False)
    idxB = np.random.choice(nB, size=n, replace=False)

    XA_sub = XA[idxA].astype(np.float64)
    XB_sub = XB[idxB].astype(np.float64)

    W2_sq_acc = 0.0

    for _ in range(n_projections):
        # Random unit direction in R^d
        v = np.random.randn(d)
        v /= (np.linalg.norm(v) + 1e-8)

        s = XA_sub @ v    # projections for A
        t = XB_sub @ v    # projections for B

        s_sorted = np.sort(s)
        t_sorted = np.sort(t)

        # 1D W2^2 between sorted samples
        W2_sq_acc += np.mean((s_sorted - t_sorted) ** 2)

    W2_sq = W2_sq_acc / n_projections
    W2 = float(np.sqrt(max(W2_sq, 0.0)))

    print(f"[Sliced W2] n={n}, directions={n_projections}, "
          f"W2^2={W2_sq:.6f}, W2={W2:.6f}")
    return W2

# ----------------------------
# 5. Linear probe model & training
# ----------------------------

class LinearProbe(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def make_feature_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    X_t = torch.from_numpy(X).float()
    y_t = torch.from_numpy(y).long()
    ds = torch.utils.data.TensorDataset(X_t, y_t)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
    )
    return loader


def evaluate_probe(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[float, float]:
    model.eval()
    loader = make_feature_dataloader(X, y, batch_size=batch_size, shuffle=False)
    total = 0
    correct = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)

    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc


def train_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    in_dim: int,
    num_classes: int,
    device: torch.device,
    num_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    init_state_dict: Optional[Dict] = None,
    verbose_prefix: str = "",
) -> Tuple[nn.Module, List[Dict]]:
    """
    Train a linear probe using SGD on precomputed features.
    Returns model and history list with (epoch, global_step, val_loss, val_acc).
    """
    model = LinearProbe(in_dim, num_classes).to(device)

    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9
    )
    criterion = nn.CrossEntropyLoss()

    train_loader = make_feature_dataloader(X_train, y_train, batch_size=batch_size, shuffle=True)

    history = []
    global_step = 0

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        n_train = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)
            n_train += xb.size(0)
            global_step += 1

        train_loss = running_loss / n_train
        val_loss, val_acc = evaluate_probe(model, X_val, y_val, device)

        history.append({
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

        print(
            f"{verbose_prefix}Epoch {epoch:03d} | step {global_step:05d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
        )

    return model, history


# ----------------------------
# 6. Adaptation metrics (T_alpha)
# ----------------------------

def compute_T_alpha(
    history: List[Dict],
    alpha: float,
    target_acc: float,
) -> Optional[int]:
    """
    Given a history of {global_step, val_acc}, return the earliest global_step
    where val_acc >= alpha * target_acc. If never reached, return None.
    """
    threshold = alpha * target_acc
    for record in history:
        if record["val_acc"] >= threshold:
            return int(record["global_step"])
    return None


# ----------------------------
# 7. Single A->B experiment
# ----------------------------

def run_single_experiment(
    source_domain: str,
    target_domain: str,
    config: ExperimentConfig,
    device: torch.device,
) -> Dict:
    print("=" * 80)
    print(f"Running experiment: {source_domain} -> {target_domain}")
    print("=" * 80)

    # 1. Build feature extractor
    feat_model = ResNetFeatureExtractor().to(device)
    feat_model.eval()

    # 2. Load / compute features for source and target
    X_A_train, y_A_train = load_or_compute_features(
        source_domain, "train", config, feat_model, device,
        max_samples=config.max_train_samples,
    )
    X_A_test, y_A_test = load_or_compute_features(
        source_domain, "test", config, feat_model, device,
        max_samples=config.max_test_samples,
    )

    X_B_train, y_B_train = load_or_compute_features(
        target_domain, "train", config, feat_model, device,
        max_samples=config.max_train_samples,
    )
    X_B_test, y_B_test = load_or_compute_features(
        target_domain, "test", config, feat_model, device,
        max_samples=config.max_test_samples,
    )

    in_dim = X_A_train.shape[1]
    num_classes = len(np.unique(y_A_train))
    print(f"Feature dim: {in_dim}, num_classes (from source): {num_classes}")

    # 3. Compute W2 between feature marginals (train features)
    W2 = compute_entropic_w2(
        X_A_train,
        X_B_train,
        reg=config.ot_reg,
        max_samples=config.max_ot_samples,
        seed=config.seed,
    )
    print(f"W2 distance between {source_domain} and {target_domain}: {W2:.4f}")

    # 4. Train linear probe on source domain A
    print("\nTraining source probe on domain A...")
    probe_A, hist_A = train_linear_probe(
        X_A_train,
        y_A_train,
        X_A_test,
        y_A_test,
        in_dim=in_dim,
        num_classes=num_classes,
        device=device,
        num_epochs=config.num_epochs_source,
        batch_size=config.batch_size,
        lr=config.lr,
        weight_decay=config.weight_decay,
        init_state_dict=None,
        verbose_prefix="[A] ",
    )
    source_state = probe_A.state_dict()

    # Evaluate zero-shot performance of A-probe on B-test
    _, zero_shot_acc = evaluate_probe(probe_A, X_B_test, y_B_test, device)
    print(f"Zero-shot accuracy of A-probe on B-test: {zero_shot_acc:.4f}")

    # 5. Adaptation on B: from random init (scratch)
    print("\nAdapting on B from random init...")
    probe_B_scratch, hist_B_scratch = train_linear_probe(
        X_B_train,
        y_B_train,
        X_B_test,
        y_B_test,
        in_dim=in_dim,
        num_classes=num_classes,
        device=device,
        num_epochs=config.num_epochs_adapt,
        batch_size=config.batch_size,
        lr=config.lr,
        weight_decay=config.weight_decay,
        init_state_dict=None,
        verbose_prefix="[B_scratch] ",
    )

    # 6. Adaptation on B: initialized from A-probe (fine-tuning)
    print("\nAdapting on B from A-probe init...")
    probe_B_initA, hist_B_initA = train_linear_probe(
        X_B_train,
        y_B_train,
        X_B_test,
        y_B_test,
        in_dim=in_dim,
        num_classes=num_classes,
        device=device,
        num_epochs=config.num_epochs_adapt,
        batch_size=config.batch_size,
        lr=config.lr,
        weight_decay=config.weight_decay,
        init_state_dict=source_state,
        verbose_prefix="[B_initA] ",
    )

    # 7. Compute adaptation metrics
    # Target accuracy = best val_acc from scratch run (approximate optimum)
    best_acc_B_scratch = max(h["val_acc"] for h in hist_B_scratch)
    best_acc_B_initA = max(h["val_acc"] for h in hist_B_initA)

    target_acc = max(best_acc_B_scratch, best_acc_B_initA)
    print(f"\nBest B-test acc (scratch): {best_acc_B_scratch:.4f}")
    print(f"Best B-test acc (initA):   {best_acc_B_initA:.4f}")
    print(f"Target accuracy for T_alpha: {target_acc:.4f}")

    T_alpha_scratch = compute_T_alpha(hist_B_scratch, config.alpha_target, target_acc)
    T_alpha_initA = compute_T_alpha(hist_B_initA, config.alpha_target, target_acc)

    print(f"T_alpha (scratch): {T_alpha_scratch}")
    print(f"T_alpha (initA):   {T_alpha_initA}")

    # 8. Package result
    result = {
        "source_domain": source_domain,
        "target_domain": target_domain,
        "W2": W2,
        "zero_shot_acc": zero_shot_acc,
        "best_B_acc_scratch": best_acc_B_scratch,
        "best_B_acc_initA": best_acc_B_initA,
        "T_alpha_scratch": T_alpha_scratch,
        "T_alpha_initA": T_alpha_initA,
        "alpha_target": config.alpha_target,
    }

    # For optional later use, you might want to save histories to disk as well
    histories = {
        "hist_A": hist_A,
        "hist_B_scratch": hist_B_scratch,
        "hist_B_initA": hist_B_initA,
    }

    return result, histories


# ----------------------------
# 8. Plotting helpers
# ----------------------------

def plot_results_scatter(results: List[Dict], out_dir: str):
    ensure_dir(out_dir)

    # W2 vs T_alpha_initA
    xs = []
    ys = []
    labels = []

    for r in results:
        if r["T_alpha_initA"] is None:
            continue
        xs.append(r["W2"])
        ys.append(r["T_alpha_initA"])
        labels.append(f"{r['source_domain']}->{r['target_domain']}")

    if len(xs) > 0:
        plt.figure()
        plt.scatter(xs, ys)
        for x, y, lab in zip(xs, ys, labels):
            plt.text(x, y, lab, fontsize=8)
        plt.xlabel("W2 (feature space)")
        plt.ylabel(f"T_alpha_initA (steps to {results[0]['alpha_target']*100:.0f}% target acc)")
        plt.title("W2 vs Adaptation Speed (init from A)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "W2_vs_Talpha_initA.png"), dpi=200)
        plt.close()

    # W2 vs zero-shot accuracy
    xs = [r["W2"] for r in results]
    ys = [r["zero_shot_acc"] for r in results]
    labels = [f"{r['source_domain']}->{r['target_domain']}" for r in results]

    plt.figure()
    plt.scatter(xs, ys)
    for x, y, lab in zip(xs, ys, labels):
        plt.text(x, y, lab, fontsize=8)
    plt.xlabel("W2 (feature space)")
    plt.ylabel("Zero-shot accuracy on B-test")
    plt.title("W2 vs Zero-shot Accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "W2_vs_zero_shot.png"), dpi=200)
    plt.close()


# ----------------------------
# 9. Main entry point
# ----------------------------

def main():
    config = ExperimentConfig()
    set_seed(config.seed)
    device = get_device()
    print(f"Using device: {device}")

    ensure_dir(config.results_dir)

    # Define the domain pairs you want to test
    # You can add more pairs later (e.g., other vision or text domains)
    experiment_pairs = [
        ("cifar10", "stl10"),
        ("stl10", "cifar10"),
    ]

    all_results: List[Dict] = []
    all_histories: Dict[str, Dict] = {}

    for (src, tgt) in experiment_pairs:
        result, histories = run_single_experiment(src, tgt, config, device)
        all_results.append(result)
        key = f"{src}->{tgt}"
        all_histories[key] = histories

    # Save results to CSV
    df = pd.DataFrame(all_results)
    csv_path = os.path.join(config.results_dir, "ot_adaptation_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved summary results to {csv_path}")

    # Plot basic correlations
    plot_results_scatter(all_results, config.results_dir)
    print(f"Saved plots to {config.results_dir}")

    # Optionally: save histories as a numpy or pickle file
    # (Uncomment if you want this)
    # import pickle
    # hist_path = os.path.join(config.results_dir, "all_histories.pkl")
    # with open(hist_path, "wb") as f:
    #     pickle.dump(all_histories, f)
    # print(f"Saved training histories to {hist_path}")


if __name__ == "__main__":
    main()
