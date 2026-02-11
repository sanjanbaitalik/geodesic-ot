# ot_adaptation_extended.py

import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm
import matplotlib.pyplot as plt


# ============================
# 0. Utilities & configuration
# ============================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


@dataclass
class ExperimentConfig:
    # Data roots
    data_root: str = "./data"                    # for CIFAR / STL
    office_home_root: str = "./data/OfficeHome"  # change if needed

    # Output dirs
    features_dir: str = "./features_extended"
    results_dir: str = "./results_extended"

    # Loader
    batch_size: int = 128
    num_workers: int = 4

    # Per-domain sampling / split
    max_total_samples_per_domain: int = 20000
    train_fraction: float = 0.8
    max_train_samples: int = 10000
    max_test_samples: int = 5000

    # Target B regimes
    target_full_train_samples: int = 10000   # "full" regime
    target_fewshot_train_samples: int = 1000 # "fewshot" regime

    # Probe training
    num_epochs_source: int = 25
    num_epochs_adapt: int = 25
    lr: float = 0.1
    weight_decay: float = 1e-4
    alpha_target: float = 0.95

    # Sliced W2
    ot_max_samples: int = 4000
    ot_n_projections: int = 64

    # Probe type
    probe_type: str = "linear"  # "linear" or "mlp"
    probe_hidden_dim: int = 256

    # General
    seed: int = 42


# ============================
# 1. Datasets & transforms
# ============================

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


def get_full_dataset(domain_name: str, config: ExperimentConfig):
    """
    Return a dataset object containing *all* images for this domain.
    We'll do our own train/test split in feature space.

    Supported:
      - "cifar10"
      - "stl10"
      - "officehome_art", "officehome_clipart",
        "officehome_product", "officehome_real"
    """
    transform = get_transform()
    name = domain_name.lower()

    if name == "cifar10":
        ds = datasets.CIFAR10(
            root=config.data_root,
            train=True,
            download=True,
            transform=transform,
        )
        return ds

    if name == "stl10":
        ds = datasets.STL10(
            root=config.data_root,
            split="train",   # use training split as "full"
            download=True,
            transform=transform,
        )
        return ds

    if name.startswith("officehome_"):
        dom = name.split("_", 1)[1]  # e.g. "art"
        dom = dom.lower()
        folder_map = {
            "art": "Art",
            "clipart": "Clipart",
            "product": "Product",
            "real": "Real World",
            "realworld": "Real World",
            "real_world": "Real World",
        }
        if dom not in folder_map:
            raise ValueError(f"Unknown Office-Home subdomain '{dom}' in {domain_name}")

        subdir = folder_map[dom]
        root = os.path.join(config.office_home_root, subdir)
        if not os.path.isdir(root):
            raise FileNotFoundError(
                f"Office-Home subdir not found at {root}. "
                f"Set config.office_home_root correctly."
            )

        ds = datasets.ImageFolder(root=root, transform=transform)
        return ds

    raise ValueError(f"Unknown domain_name: {domain_name}")


# ============================
# 2. ResNet feature extractor
# ============================

class ResNetFeatureExtractor(nn.Module):
    """
    Wrap torchvision ResNet-18 to output penultimate features (512-dim).
    """
    def __init__(self):
        super().__init__()
        try:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            base = models.resnet18(weights=weights)
        except AttributeError:
            base = models.resnet18(pretrained=True)

        self.features = nn.Sequential(*list(base.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)  # (N, 512, 1, 1)
        feats = feats.view(feats.size(0), -1)
        return feats


def extract_features_full_dataset(
    model: nn.Module,
    dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Forward entire dataset through frozen encoder and collect features + labels.
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    model.eval()
    feats_list = []
    labels_list = []

    with torch.no_grad():
        for x, y in tqdm(loader, desc="Extracting features", leave=False):
            x = x.to(device, non_blocking=True)
            feats = model(x)
            feats_list.append(feats.cpu().numpy())
            labels_list.append(y.numpy())

    X = np.concatenate(feats_list, axis=0)
    y = np.concatenate(labels_list, axis=0)
    return X, y


def load_or_compute_all_features(
    domain_name: str,
    config: ExperimentConfig,
    model: nn.Module,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cache all features for a domain as one .npz file:
        {domain}_all.npz with arrays X, y
    """
    ensure_dir(config.features_dir)
    fname = os.path.join(config.features_dir, f"{domain_name}_all.npz")

    if os.path.exists(fname):
        data = np.load(fname)
        X, y = data["X"], data["y"]
        print(f"[{domain_name}] Loaded cached features: {X.shape}")
    else:
        ds = get_full_dataset(domain_name, config)
        X, y = extract_features_full_dataset(
            model, ds, device, config.batch_size, config.num_workers
        )
        np.savez_compressed(fname, X=X, y=y)
        print(f"[{domain_name}] Computed and saved features: {X.shape}")

    # Optional cap on total samples per domain
    if X.shape[0] > config.max_total_samples_per_domain:
        rs = np.random.RandomState(config.seed)
        idx = rs.choice(X.shape[0], size=config.max_total_samples_per_domain, replace=False)
        X = X[idx]
        y = y[idx]
        print(f"[{domain_name}] Subsampled to {X.shape[0]} for efficiency.")

    return X, y


def split_train_test(
    X_all: np.ndarray,
    y_all: np.ndarray,
    config: ExperimentConfig,
    domain_name: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministic train/test split in feature space using config.seed and domain name.
    """
    # Deterministic per-domain seed without depending on Python's hash randomization.
    dom_seed = int.from_bytes(domain_name.encode("utf-8"), "little") % 10**6
    rs = np.random.RandomState(config.seed + dom_seed)

    n = X_all.shape[0]
    idx = rs.permutation(n)
    X_all = X_all[idx]
    y_all = y_all[idx]

    n_train = int(config.train_fraction * n)
    n_train = min(n_train, config.max_train_samples)
    n_test = min(n - n_train, config.max_test_samples)

    X_train = X_all[:n_train]
    y_train = y_all[:n_train]
    X_test = X_all[n_train:n_train + n_test]
    y_test = y_all[n_train:n_train + n_test]

    print(
        f"[{domain_name}] train={X_train.shape[0]} test={X_test.shape[0]} "
        f"(total {n})"
    )
    return X_train, y_train, X_test, y_test


# ============================
# 3. Distance measures in feature space
# ============================

def compute_sliced_w2(
    XA: np.ndarray,
    XB: np.ndarray,
    max_samples: int,
    n_projections: int,
    seed: int,
) -> float:
    """
    Approximate Wasserstein-2 distance between XA and XB using sliced W2:

    - Sample random directions v in R^d.
    - Project XA, XB onto v.
    - 1D W2^2 is mean squared diff of sorted projections.
    - Average over directions, then sqrt.
    """
    rs = np.random.RandomState(seed)

    nA, d = XA.shape
    nB, d2 = XB.shape
    assert d == d2, "Feature dimensions must match."

    n = min(max_samples, nA, nB)
    if n == 0:
        return 0.0

    idxA = rs.choice(nA, size=n, replace=False)
    idxB = rs.choice(nB, size=n, replace=False)
    XA_sub = XA[idxA].astype(np.float64)
    XB_sub = XB[idxB].astype(np.float64)

    W2_sq_acc = 0.0

    for _ in range(n_projections):
        v = rs.randn(d)
        v /= (np.linalg.norm(v) + 1e-8)
        s = XA_sub @ v
        t = XB_sub @ v
        s_sorted = np.sort(s)
        t_sorted = np.sort(t)
        W2_sq_acc += np.mean((s_sorted - t_sorted) ** 2)

    W2_sq = W2_sq_acc / n_projections
    W2 = float(np.sqrt(max(W2_sq, 0.0)))
    print(f"[Sliced W2] n={n}, dirs={n_projections}, W2^2={W2_sq:.6f}, W2={W2:.6f}")
    return W2


def compute_mean_distance(
    XA: np.ndarray,
    XB: np.ndarray,
    max_samples: int = 5000,
    seed: int = 42,
) -> float:
    rs = np.random.RandomState(seed)
    nA, d = XA.shape
    nB, d2 = XB.shape
    n = min(max_samples, nA, nB)
    idxA = rs.choice(nA, size=n, replace=False)
    idxB = rs.choice(nB, size=n, replace=False)
    mA = XA[idxA].mean(axis=0)
    mB = XB[idxB].mean(axis=0)
    return float(np.linalg.norm(mA - mB))


def compute_cov_distance(
    XA: np.ndarray,
    XB: np.ndarray,
    max_samples: int = 5000,
    seed: int = 42,
) -> float:
    rs = np.random.RandomState(seed)
    nA, d = XA.shape
    nB, d2 = XB.shape
    n = min(max_samples, nA, nB)
    idxA = rs.choice(nA, size=n, replace=False)
    idxB = rs.choice(nB, size=n, replace=False)

    XA_sub = XA[idxA].astype(np.float64)
    XB_sub = XB[idxB].astype(np.float64)

    covA = np.cov(XA_sub, rowvar=False)
    covB = np.cov(XB_sub, rowvar=False)
    return float(np.linalg.norm(covA - covB, ord="fro"))


def compute_mmd_rbf(
    XA: np.ndarray,
    XB: np.ndarray,
    max_samples: int = 2000,
    seed: int = 42,
) -> float:
    """
    Compute RBF MMD (sqrt(MMD^2)) between XA and XB using a single RBF kernel
    with bandwidth chosen by median heuristic on cross distances.
    """
    rs = np.random.RandomState(seed)
    nA, d = XA.shape
    nB, d2 = XB.shape
    n = min(max_samples, nA, nB)
    if n == 0:
        return 0.0

    idxA = rs.choice(nA, size=n, replace=False)
    idxB = rs.choice(nB, size=n, replace=False)
    XA_sub = XA[idxA].astype(np.float64)
    XB_sub = XB[idxB].astype(np.float64)

    # pairwise squared distances
    XX = np.sum(XA_sub ** 2, axis=1, keepdims=True)
    YY = np.sum(XB_sub ** 2, axis=1, keepdims=True)

    distAA = XX + XX.T - 2.0 * XA_sub @ XA_sub.T
    distBB = YY + YY.T - 2.0 * XB_sub @ XB_sub.T
    distAB = XX + YY.T - 2.0 * XA_sub @ XB_sub.T

    # median heuristic on cross-distances
    sigma2 = np.median(distAB)
    if sigma2 <= 0:
        sigma2 = 1.0

    KAA = np.exp(-distAA / (2.0 * sigma2))
    KBB = np.exp(-distBB / (2.0 * sigma2))
    KAB = np.exp(-distAB / (2.0 * sigma2))

    mmd2 = KAA.mean() + KBB.mean() - 2.0 * KAB.mean()
    if mmd2 < 0:
        mmd2 = 0.0
    return float(np.sqrt(mmd2))


# ============================
# 4. Probes & training
# ============================

class LinearProbe(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class MLPProbe(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_probe(
    probe_type: str,
    in_dim: int,
    num_classes: int,
    hidden_dim: int = 256,
) -> nn.Module:
    if probe_type == "linear":
        return LinearProbe(in_dim, num_classes)
    elif probe_type == "mlp":
        return MLPProbe(in_dim, num_classes, hidden_dim)
    else:
        raise ValueError(f"Unknown probe_type '{probe_type}' (use 'linear' or 'mlp').")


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


def train_probe(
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
    probe_type: str,
    hidden_dim: int,
    init_state_dict: Optional[Dict] = None,
    verbose_prefix: str = "",
) -> Tuple[nn.Module, List[Dict]]:
    """
    Train a (linear or MLP) probe on precomputed features.
    Returns model and a history list with metrics per epoch.
    """
    model = build_probe(probe_type, in_dim, num_classes, hidden_dim).to(device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9
    )
    criterion = nn.CrossEntropyLoss()
    train_loader = make_feature_dataloader(X_train, y_train, batch_size=batch_size, shuffle=True)

    history: List[Dict] = []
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


# ============================
# 5. Single A->B experiment
# ============================

def run_single_experiment(
    source_domain: str,
    target_domain: str,
    config: ExperimentConfig,
    device: torch.device,
    target_train_samples: int,
    regime_name: str,
) -> Dict:
    """
    Run one adaptation experiment A->B under a given regime (full / few-shot):

      - load features for A, B
      - split each into train/test
      - compute distances between domain marginals (train)
      - train probe on A
      - evaluate zero-shot on B
      - adapt on B from scratch vs init-from-A
      - compute T_alpha metrics
    """
    print("=" * 80)
    print(f"Experiment: {source_domain} -> {target_domain}  (regime: {regime_name}, "
          f"B_train<= {target_train_samples})")
    print("=" * 80)

    # 1. Feature extractor
    feat_model = ResNetFeatureExtractor().to(device)
    feat_model.eval()

    # 2. Load / compute all features for A and B
    XA_all, yA_all = load_or_compute_all_features(source_domain, config, feat_model, device)
    XB_all, yB_all = load_or_compute_all_features(target_domain, config, feat_model, device)

    # 3. Split into train / test
    XA_train_full, yA_train_full, XA_test, yA_test = split_train_test(
        XA_all, yA_all, config, source_domain
    )
    XB_train_full, yB_train_full, XB_test, yB_test = split_train_test(
        XB_all, yB_all, config, target_domain
    )

    in_dim = XA_train_full.shape[1]
    num_classes = len(np.unique(yA_train_full))
    print(f"Feature dim: {in_dim}, num_classes (from source): {num_classes}")

    # 4. Distances between domains (train subsets)
    XA_dist = XA_train_full
    XB_dist = XB_train_full

    W2 = compute_sliced_w2(
        XA_dist, XB_dist,
        max_samples=config.ot_max_samples,
        n_projections=config.ot_n_projections,
        seed=config.seed,
    )
    mean_dist = compute_mean_distance(XA_dist, XB_dist, seed=config.seed)
    cov_dist = compute_cov_distance(XA_dist, XB_dist, seed=config.seed)
    mmd_rbf = compute_mmd_rbf(XA_dist, XB_dist, seed=config.seed)

    print(f"Distances A({source_domain}) vs B({target_domain}): "
          f"W2={W2:.4f}, mean={mean_dist:.4f}, covF={cov_dist:.4f}, MMD={mmd_rbf:.4f}")

    # 5. Train source probe on A
    print("\nTraining source probe on domain A...")
    probe_A, hist_A = train_probe(
        XA_train_full,
        yA_train_full,
        XA_test,
        yA_test,
        in_dim=in_dim,
        num_classes=num_classes,
        device=device,
        num_epochs=config.num_epochs_source,
        batch_size=config.batch_size,
        lr=config.lr,
        weight_decay=config.weight_decay,
        probe_type=config.probe_type,
        hidden_dim=config.probe_hidden_dim,
        init_state_dict=None,
        verbose_prefix="[A] ",
    )
    source_state = probe_A.state_dict()

    # Evaluate zero-shot performance of A-probe on B-test
    _, zero_shot_acc = evaluate_probe(probe_A, XB_test, yB_test, device)
    print(f"Zero-shot accuracy of A-probe on B-test: {zero_shot_acc:.4f}")

    # 6. Select B training subset according to regime
    b_train_max = min(target_train_samples, XB_train_full.shape[0])
    XB_train = XB_train_full[:b_train_max]
    yB_train = yB_train_full[:b_train_max]
    print(f"B training samples used for regime '{regime_name}': {XB_train.shape[0]}")

    # 7. Adaptation on B: from random init (scratch)
    print("\nAdapting on B from random init...")
    probe_B_scratch, hist_B_scratch = train_probe(
        XB_train,
        yB_train,
        XB_test,
        yB_test,
        in_dim=in_dim,
        num_classes=num_classes,
        device=device,
        num_epochs=config.num_epochs_adapt,
        batch_size=config.batch_size,
        lr=config.lr,
        weight_decay=config.weight_decay,
        probe_type=config.probe_type,
        hidden_dim=config.probe_hidden_dim,
        init_state_dict=None,
        verbose_prefix="[B_scratch] ",
    )

    # 8. Adaptation on B: initialized from A-probe
    print("\nAdapting on B from A-probe init...")
    probe_B_initA, hist_B_initA = train_probe(
        XB_train,
        yB_train,
        XB_test,
        yB_test,
        in_dim=in_dim,
        num_classes=num_classes,
        device=device,
        num_epochs=config.num_epochs_adapt,
        batch_size=config.batch_size,
        lr=config.lr,
        weight_decay=config.weight_decay,
        probe_type=config.probe_type,
        hidden_dim=config.probe_hidden_dim,
        init_state_dict=source_state,
        verbose_prefix="[B_initA] ",
    )

    # 9. Adaptation metrics
    best_acc_B_scratch = max(h["val_acc"] for h in hist_B_scratch)
    best_acc_B_initA = max(h["val_acc"] for h in hist_B_initA)
    target_acc = max(best_acc_B_scratch, best_acc_B_initA)

    T_alpha_scratch = compute_T_alpha(hist_B_scratch, config.alpha_target, target_acc)
    T_alpha_initA = compute_T_alpha(hist_B_initA, config.alpha_target, target_acc)

    print("\n--- Adaptation summary ---")
    print(f"Best B-test acc (scratch): {best_acc_B_scratch:.4f}")
    print(f"Best B-test acc (initA):   {best_acc_B_initA:.4f}")
    print(f"Target accuracy for T_alpha: {target_acc:.4f}")
    print(f"T_alpha (scratch): {T_alpha_scratch}")
    print(f"T_alpha (initA):   {T_alpha_initA}")

    result = {
        "source_domain": source_domain,
        "target_domain": target_domain,
        "regime": regime_name,
        "probe_type": config.probe_type,
        "b_train_samples": XB_train.shape[0],
        "nA_train": XA_train_full.shape[0],
        "nB_train_full": XB_train_full.shape[0],
        "W2": W2,
        "mean_dist": mean_dist,
        "cov_dist": cov_dist,
        "mmd_rbf": mmd_rbf,
        "zero_shot_acc": zero_shot_acc,
        "best_B_acc_scratch": best_acc_B_scratch,
        "best_B_acc_initA": best_acc_B_initA,
        "T_alpha_scratch": T_alpha_scratch,
        "T_alpha_initA": T_alpha_initA,
        "alpha_target": config.alpha_target,
    }

    return result


# ============================
# 6. Plotting
# ============================

def plot_results_scatter(results: List[Dict], out_dir: str):
    ensure_dir(out_dir)

    # W2 vs T_alpha_initA
    xs, ys, labels = [], [], []
    for r in results:
        if r["T_alpha_initA"] is None:
            continue
        xs.append(r["W2"])
        ys.append(r["T_alpha_initA"])
        labels.append(
            f"{r['source_domain']}->{r['target_domain']} "
            f"[{r['regime']}, {r['probe_type']}]"
        )

    if len(xs) > 0:
        plt.figure()
        plt.scatter(xs, ys)
        for x, y, lab in zip(xs, ys, labels):
            plt.text(x, y, lab, fontsize=6)
        plt.xlabel("Sliced W2 (feature space)")
        plt.ylabel(
            f"T_alpha_initA (steps to {results[0]['alpha_target'] * 100:.0f}% target acc)"
        )
        plt.title("W2 vs Adaptation Speed (init from A)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "W2_vs_Talpha_initA_extended.png"), dpi=200)
        plt.close()

    # W2 vs zero-shot accuracy
    xs, ys, labels = [], [], []
    for r in results:
        xs.append(r["W2"])
        ys.append(r["zero_shot_acc"])
        labels.append(
            f"{r['source_domain']}->{r['target_domain']} "
            f"[{r['regime']}, {r['probe_type']}]"
        )

    plt.figure()
    plt.scatter(xs, ys)
    for x, y, lab in zip(xs, ys, labels):
        plt.text(x, y, lab, fontsize=6)
    plt.xlabel("Sliced W2 (feature space)")
    plt.ylabel("Zero-shot accuracy on B-test")
    plt.title("W2 vs Zero-shot Accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "W2_vs_zero_shot_extended.png"), dpi=200)
    plt.close()


# ============================
# 7. Main driver
# ============================

def main():
    config = ExperimentConfig()
    set_seed(config.seed)
    device = get_device()
    print(f"Using device: {device}")

    ensure_dir(config.results_dir)

    # Base vision pairs
    domain_pairs: List[Tuple[str, str]] = [
        ("cifar10", "stl10"),
        ("stl10", "cifar10"),
    ]

    # Optionally add Office-Home pairs if dataset is present
    if os.path.isdir(config.office_home_root):
        office_domains = [
            "officehome_art",
            "officehome_clipart",
            "officehome_product",
            "officehome_real",
        ]
        for src in office_domains:
            for tgt in office_domains:
                if src != tgt:
                    domain_pairs.append((src, tgt))
        print(f"Office-Home root found at {config.office_home_root}. "
              f"Added {len(office_domains) * (len(office_domains) - 1)} domain pairs.")
    else:
        print(f"Office-Home root not found at {config.office_home_root}. "
              f"Skipping Office-Home experiments.")

    all_results: List[Dict] = []

    for (src, tgt) in domain_pairs:
        # Full-data regime
        result_full = run_single_experiment(
            src,
            tgt,
            config,
            device,
            target_train_samples=config.target_full_train_samples,
            regime_name="full",
        )
        all_results.append(result_full)

        # Few-shot regime
        if config.target_fewshot_train_samples > 0:
            result_few = run_single_experiment(
                src,
                tgt,
                config,
                device,
                target_train_samples=config.target_fewshot_train_samples,
                regime_name="fewshot",
            )
            all_results.append(result_few)

    df = pd.DataFrame(all_results)
    csv_path = os.path.join(config.results_dir, "ot_adaptation_extended_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved summary results to {csv_path}")

    plot_results_scatter(all_results, config.results_dir)
    print(f"Saved plots to {config.results_dir}")


if __name__ == "__main__":
    main()
