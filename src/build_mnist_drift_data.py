#!/usr/bin/env python
"""
Build MNIST-based reference and current datasets with synthetic drift.
Outputs parquet files in: data/

Creates:
  - ref_emb.parquet
  - cur_clean_emb.parquet
  - cur_brightness_emb.parquet
  - cur_blur_emb.parquet
  - cur_rotation_emb.parquet
  - cur_noise_emb.parquet

Each file has:
  - 50 embedding columns: emb_0 ... emb_49 (PCA of pixels)
  - weight column: synthetic weight dependent on label (and +10% shift in current)
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# optional: for blur/rotation (kept minimal)
from scipy.ndimage import gaussian_filter, rotate

def load_mnist_openml(n_ref=15000, n_cur=5000, seed=42):
    """Fetch MNIST from OpenML (requires internet). Returns (X_ref, y_ref, X_cur, y_cur)."""
    from sklearn.datasets import fetch_openml
    rng = np.random.default_rng(seed)
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X = mnist.data.astype(np.float32) / 255.0
    y = mnist.target.astype(int)

    # deterministic split: first n_ref for reference, next n_cur for current
    X_ref, y_ref = X[:n_ref], y[:n_ref]
    X_cur, y_cur = X[n_ref:n_ref + n_cur], y[n_ref:n_ref + n_cur]
    return X_ref, y_ref, X_cur, y_cur

def load_mnist_csv(csv_path: Path, n_ref=15000, n_cur=5000):
    """Load MNIST-like CSV with 784 pixel columns + 'label' column locally."""
    df = pd.read_csv(csv_path)
    assert "label" in df.columns, "CSV must contain a 'label' column."
    pixel_cols = [c for c in df.columns if c != "label"]
    X = df[pixel_cols].to_numpy(np.float32) / 255.0
    y = df["label"].to_numpy(int)

    X_ref, y_ref = X[:n_ref], y[:n_ref]
    X_cur, y_cur = X[n_ref:n_ref + n_cur], y[n_ref:n_ref + n_cur]
    return X_ref, y_ref, X_cur, y_cur

def make_weight(y, base=2.0, per_digit=0.05, noise=0.02, rng=None):
    """Synthetic weight feature correlated with label."""
    rng = np.random.default_rng() if rng is None else rng
    w = base + per_digit * y + rng.normal(0, noise, size=y.shape[0])
    return w.astype(np.float32)

def embed_pca(X, n_components=50):
    """PCA embeddings from flattened pixels."""
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X)  # (n, 784)
    pca = PCA(n_components=n_components, random_state=0)
    Z = pca.fit_transform(Xs).astype(np.float32)
    return Z

def brightness_shift(X_img, factor=1.2):
    return np.clip(X_img * factor, 0.0, 1.0)

def blur_images(X_img, sigma=1.0):
    # X_img shape: (n, 784) -> apply per image then flatten
    n = X_img.shape[0]
    out = np.empty_like(X_img)
    for i in range(n):
        img = X_img[i].reshape(28, 28)
        out[i] = gaussian_filter(img, sigma=sigma).reshape(-1)
    return out

def rotate_images(X_img, degrees=15.0):
    n = X_img.shape[0]
    out = np.empty_like(X_img)
    for i in range(n):
        img = X_img[i].reshape(28, 28)
        out[i] = rotate(img, degrees=degrees, reshape=False, order=1, mode="nearest").reshape(-1)
    return out

def add_noise(X_img, sigma=0.1, seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, size=X_img.shape).astype(np.float32)
    return np.clip(X_img + noise, 0.0, 1.0)

def to_parquet(path: Path, Z: np.ndarray, weight: np.ndarray):
    cols = {f"emb_{i}": Z[:, i] for i in range(Z.shape[1])}
    cols["weight"] = weight
    df = pd.DataFrame(cols)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)

def main():
    ap = argparse.ArgumentParser(description="Build MNIST drift datasets (parquet).")
    ap.add_argument("--data-dir", type=Path, default=Path("data"), help="Output data folder")
    ap.add_argument("--source", choices=["openml", "csv"], default="openml",
                    help="MNIST source: fetch from OpenML or read a local CSV")
    ap.add_argument("--csv-path", type=Path, help="MNIST CSV path (if --source=csv)")
    ap.add_argument("--n-ref", type=int, default=15000)
    ap.add_argument("--n-cur", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--weight-shift", type=float, default=0.10, help="Relative +% shift for current weight")
    args = ap.parse_args()

    out_dir = args.data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load MNIST
    if args.source == "openml":
        print("Loading MNIST from OpenML…")
        X_ref, y_ref, X_cur, y_cur = load_mnist_openml(args.n_ref, args.n_cur, seed=args.seed)
    else:
        assert args.csv_path and args.csv_path.exists(), "Provide a valid --csv-path"
        print(f"Loading MNIST from CSV: {args.csv_path}")
        X_ref, y_ref, X_cur, y_cur = load_mnist_csv(args.csv_path, args.n_ref, args.n_cur)

    # 2) Build reference set: embeddings + weight
    print("Building reference embeddings (PCA → 50)…")
    Z_ref = embed_pca(X_ref, n_components=50)
    w_ref = make_weight(y_ref, rng=np.random.default_rng(args.seed))

    to_parquet(out_dir / "ref_emb.parquet", Z_ref, w_ref)
    print(f"✓ Saved {out_dir/'ref_emb.parquet'}")

    # 3) Current variants (each re-embedded to reflect true drift)
    print("Building current variants with synthetic drifts…")
    rng = np.random.default_rng(args.seed)

    # base "clean" (no image drift), but +weight shift
    w_cur_clean = make_weight(y_cur, rng=rng) * (1.0 + args.weight_shift)
    to_parquet(out_dir / "cur_clean_emb.parquet", embed_pca(X_cur, 50), w_cur_clean)

    # brightness
    X_bright = brightness_shift(X_cur, factor=1.25)
    w_cur_bright = make_weight(y_cur, rng=rng) * (1.0 + args.weight_shift)
    to_parquet(out_dir / "cur_brightness_emb.parquet", embed_pca(X_bright, 50), w_cur_bright)

    # blur
    X_blur = blur_images(X_cur, sigma=1.0)
    w_cur_blur = make_weight(y_cur, rng=rng) * (1.0 + args.weight_shift)
    to_parquet(out_dir / "cur_blur_emb.parquet", embed_pca(X_blur, 50), w_cur_blur)

    # rotation
    X_rot = rotate_images(X_cur, degrees=15.0)
    w_cur_rot = make_weight(y_cur, rng=rng) * (1.0 + args.weight_shift)
    to_parquet(out_dir / "cur_rotation_emb.parquet", embed_pca(X_rot, 50), w_cur_rot)

    # noise
    X_noise = add_noise(X_cur, sigma=0.15, seed=args.seed)
    w_cur_noise = make_weight(y_cur, rng=rng) * (1.0 + args.weight_shift)
    to_parquet(out_dir / "cur_noise_emb.parquet", embed_pca(X_noise, 50), w_cur_noise)

    print(f"\nAll parquet files saved in: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
