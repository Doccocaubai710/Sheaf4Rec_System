import subprocess
import sys

import numpy as np
import pandas as pd

from config import SEED


def generate_synthetic(n_users, n_items, n_interactions, seed=SEED):
    """Sinh dữ liệu synthetic mô phỏng phân phối long-tail (popularity-skewed),
    CHỈ dùng khi không tải được dataset thật (kiểm chứng pipeline không lỗi)."""
    rng = np.random.default_rng(seed)
    item_popularity = rng.zipf(a=1.6, size=n_items).astype(float)
    item_popularity /= item_popularity.sum()
    user_activity = rng.zipf(a=1.8, size=n_users).astype(float)
    user_activity /= user_activity.sum()

    users = rng.choice(n_users, size=n_interactions, p=user_activity)
    items = rng.choice(n_items, size=n_interactions, p=item_popularity)
    ratings = rng.integers(1, 6, size=n_interactions)
    timestamps = rng.integers(1_600_000_000, 1_700_000_000, size=n_interactions)

    return pd.DataFrame({
        "user_id": [f"U{u}" for u in users],
        "item_id": [f"I{i}" for i in items],
        "rating": ratings,
        "timestamp": timestamps,
    })


def load_amazon_beauty_real():
    """Tải TOÀN BỘ category All Beauty từ McAuley-Lab/Amazon-Reviews-2023 (Hugging Face)."""
    try:
        from datasets import load_dataset
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
        from datasets import load_dataset

    try:
        ds = load_dataset(
            "json",
            data_files="https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
                       "resolve/main/raw/review_categories/All_Beauty.jsonl",
        )
        df = ds["train"].to_pandas()
    except Exception:
        ds = load_dataset("McAuley-Lab/Amazon-Reviews-2023", "raw_review_All_Beauty")
        split = "full" if "full" in ds else list(ds.keys())[0]
        df = ds[split].to_pandas()

    df = df.rename(columns={"parent_asin": "item_id"})
    return df[["user_id", "item_id", "rating", "timestamp"]]


def load_movielens_1m_real():
    """Tải trực tiếp ml-1m.zip chính thức từ GroupLens (không cần đăng ký)."""
    import io
    import urllib.request
    import zipfile

    url = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
    with urllib.request.urlopen(url, timeout=60) as resp:
        raw = resp.read()
    zf = zipfile.ZipFile(io.BytesIO(raw))
    with zf.open("ml-1m/ratings.dat") as f:
        df = pd.read_csv(f, sep="::", engine="python", encoding="latin-1",
                          names=["user_id", "item_id", "rating", "timestamp"])
    df["user_id"] = df["user_id"].astype(str)
    df["item_id"] = df["item_id"].astype(str)
    return df


# Registry: mỗi dataset có 1 loader thật + 1 fallback synthetic cùng quy mô tương đối
DATASET_REGISTRY = {
    "amazon_beauty": {
        "display_name": "Amazon Beauty (All Beauty)",
        "loader": load_amazon_beauty_real,
        "synthetic": lambda: generate_synthetic(2000, 800, 30000),
    },
    "movielens_1m": {
        "display_name": "MovieLens 1M",
        "loader": load_movielens_1m_real,
        "synthetic": lambda: generate_synthetic(6040, 3900, 100000),
    },
}


def load_dataset_by_name(name):
    cfg = DATASET_REGISTRY[name]
    try:
        df = cfg["loader"]()
        print(f"[{name}] Đã tải dữ liệu THẬT, shape = {df.shape}")
        return df, True
    except Exception as e:
        print(f"[{name}] Không tải được dữ liệu thật ({type(e).__name__}: {e}).")
        print(f"[{name}] -> Dùng synthetic fallback (chỉ để kiểm thử pipeline).")
        df = cfg["synthetic"]()
        print(f"[{name}] Synthetic data shape = {df.shape}")
        return df, False
