import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def _save_or_show(save_path):
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def eda_plots(data, name="dataset", save_path=None):
    """Thống kê tổng quan & sparsity + biểu đồ phân phối rating / interactions / long-tail."""
    n_users_raw = data["user_id"].nunique()
    n_items_raw = data["item_id"].nunique()
    n_interactions_raw = len(data)
    sparsity = 1 - n_interactions_raw / (n_users_raw * n_items_raw)

    print(f"[{name}] Số user: {n_users_raw}")
    print(f"[{name}] Số item: {n_items_raw}")
    print(f"[{name}] Số interactions: {n_interactions_raw}")
    print(f"[{name}] Sparsity: {sparsity:.4%}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    data["rating"].value_counts().sort_index().plot(kind="bar", ax=axes[0], color="steelblue")
    axes[0].set_title(f"[{name}] Phân phối rating")
    axes[0].set_xlabel("Rating"); axes[0].set_ylabel("Số lượng")

    user_counts = data["user_id"].value_counts()
    axes[1].hist(user_counts.values, bins=50, color="darkorange")
    axes[1].set_title(f"[{name}] Số interaction / user")
    axes[1].set_xlabel("Số interactions"); axes[1].set_ylabel("Số user"); axes[1].set_yscale("log")

    item_counts = data["item_id"].value_counts().sort_values(ascending=False).values
    axes[2].plot(np.arange(len(item_counts)), item_counts, color="seagreen")
    axes[2].set_title(f"[{name}] Long-tail item popularity")
    axes[2].set_xlabel("Item rank"); axes[2].set_ylabel("Số interactions")

    plt.tight_layout()
    _save_or_show(save_path)
    return {"n_users": n_users_raw, "n_items": n_items_raw,
            "n_interactions": n_interactions_raw, "sparsity": sparsity}


def plot_post_filter_distribution(data_filtered, save_path=None):
    """Phân phối số tương tác/User và /Item sau k-core filtering."""
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    sns.histplot(data_filtered.groupby("u_idx").size(), bins=30, kde=True, color="blue")
    plt.title("Phân phối số tương tác/User (sau k-core)")
    plt.subplot(1, 2, 2)
    sns.histplot(data_filtered.groupby("i_idx").size(), bins=30, kde=True, color="green")
    plt.title("Phân phối số tương tác/Item (sau k-core)")
    _save_or_show(save_path)
