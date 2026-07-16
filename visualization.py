import matplotlib.pyplot as plt


def _save_or_show(save_path):
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_loss_curves(histories, title="Training loss", save_path=None):
    plt.figure(figsize=(7, 4))
    for name, history in histories.items():
        plt.plot(history, label=name)
    plt.xlabel("Epoch"); plt.ylabel("BPR loss (official BPR_train_original)")
    plt.title(title)
    plt.legend(); plt.grid(alpha=0.3)
    _save_or_show(save_path)


def plot_metric_bar(results_df, metrics=("NDCG@10", "NDCG@20"), title="Model comparison", save_path=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    results_df[list(metrics)].plot(kind="bar", ax=ax, colormap="viridis")
    ax.set_title(title)
    ax.set_ylabel("Score")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    _save_or_show(save_path)


def plot_multi_dataset_comparison(combined_results, metric="NDCG@10", dataset_display_names=None, save_path=None):
    pivot = combined_results[metric].unstack("dataset")
    if dataset_display_names:
        pivot = pivot.rename(columns=dataset_display_names)
    ax = pivot.plot(kind="bar", figsize=(11, 5), colormap="viridis")
    ax.set_title(f"So sánh {metric} giữa các model, theo từng dataset")
    ax.set_ylabel(metric)
    plt.xticks(rotation=30, ha="right")
    plt.legend(title="Dataset")
    plt.tight_layout()
    _save_or_show(save_path)


def print_best_model_per_dataset(combined_results, dataset_display_names=None, metric="NDCG@10"):
    print(f"Model tốt nhất theo {metric}, mỗi dataset:")
    for dname in combined_results.index.get_level_values("dataset").unique():
        sub = combined_results.loc[dname]
        best = sub[metric].idxmax()
        label = dataset_display_names.get(dname, dname) if dataset_display_names else dname
        print(f"  {label}: {best} ({metric} = {sub.loc[best, metric]:.4f})")
