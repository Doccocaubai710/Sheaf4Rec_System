import argparse
import os

import pandas as pd

from config import DEVICE, EMBED_DIM, MIN_INTERACTIONS, N_EPOCHS, N_LAYERS, set_seed
from rec_datasets import DATASET_REGISTRY
from eda import eda_plots, plot_post_filter_distribution
from pipeline import prepare_dataset, run_full_pipeline
from visualization import (
    plot_loss_curves,
    plot_metric_bar,
    plot_multi_dataset_comparison,
    print_best_model_per_dataset,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train & compare GNN recommenders (PureMF/LightGCN/NGCF/GAT/UltraGCN/"
                     "Sheaf4Rec) on Amazon Reviews 2023 / MovieLens 1M."
    )
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_REGISTRY.keys()),
                         choices=list(DATASET_REGISTRY.keys()))
    parser.add_argument("--epochs", type=int, default=N_EPOCHS)
    parser.add_argument("--min-interactions", type=int, default=MIN_INTERACTIONS)
    parser.add_argument("--embed-dim", type=int, default=EMBED_DIM)
    parser.add_argument("--n-layers", type=int, default=N_LAYERS)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--skip-eda", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed()
    os.makedirs(args.output_dir, exist_ok=True)

    all_results = {}
    for dname in args.datasets:
        display_name = DATASET_REGISTRY[dname]["display_name"]
        print(f"\n{'=' * 60}\nĐANG CHẠY PIPELINE CHO: {display_name}\n{'=' * 60}")

        prepared = prepare_dataset(dname, min_interactions=args.min_interactions, device=DEVICE)

        if not args.skip_eda:
            eda_plots(prepared["data"], display_name,
                      save_path=os.path.join(args.output_dir, f"eda_{dname}.png"))
            plot_post_filter_distribution(
                prepared["data_filtered"],
                save_path=os.path.join(args.output_dir, f"post_filter_{dname}.png"),
            )

        results_df, histories = run_full_pipeline(
            dname, prepared=prepared, embed_dim=args.embed_dim, n_layers=args.n_layers,
            epochs=args.epochs, device=DEVICE,
        )
        all_results[dname] = results_df

        plot_loss_curves(histories, title=f"Training loss — {display_name}",
                          save_path=os.path.join(args.output_dir, f"loss_{dname}.png"))
        plot_metric_bar(results_df, title=f"So sánh model — {display_name}",
                         save_path=os.path.join(args.output_dir, f"metrics_{dname}.png"))

    combined_results = pd.concat(all_results, names=["dataset", "model"])
    csv_path = os.path.join(args.output_dir, "multi_dataset_results.csv")
    combined_results.to_csv(csv_path)
    print(f"\nĐã lưu bảng so sánh đa dataset: {csv_path}")
    print(combined_results.round(4))

    display_names = {k: v["display_name"] for k, v in DATASET_REGISTRY.items()}
    plot_multi_dataset_comparison(
        combined_results, dataset_display_names=display_names,
        save_path=os.path.join(args.output_dir, "ndcg10_comparison.png"),
    )
    print_best_model_per_dataset(combined_results, dataset_display_names=display_names)


if __name__ == "__main__":
    main()
