import pandas as pd

from config import DEVICE, EMBED_DIM, MIN_INTERACTIONS, N_EPOCHS, N_LAYERS, SEED, VAL_RATIO
from rec_datasets import load_dataset_by_name
from evaluation import evaluate_official, ValidationView
from graph import build_normalized_graph
from lightgcn_official import GraphRecDataset, LightGCN, PureMF, configure_world, make_config, utils
from models import build_extra_models
from preprocessing import leave_one_out_split, preprocess, split_validation
from training import train_bpr_model

RESULT_COLUMNS = ["Recall@10", "Recall@20", "Precision@10", "Precision@20",
                   "NDCG@10", "NDCG@20", "HitRatio@10"]


def prepare_dataset(dataset_name, min_interactions=MIN_INTERACTIONS, device=DEVICE, val_ratio=VAL_RATIO):
    """Load -> preprocess (k-core + id mapping) -> leave-one-out split -> normalized graph.
    Test set được tách thêm 1 phần user (val_ratio) làm validation set để early stopping,
    tách theo user nên không đụng vào train graph lẫn không rò rỉ vào test set cuối cùng."""
    data, is_real = load_dataset_by_name(dataset_name)
    data_filtered, _, _, n_users, n_items = preprocess(data, min_interactions=min_interactions)
    train_pairs, test_pairs = leave_one_out_split(data_filtered)
    val_pairs, test_pairs = split_validation(test_pairs, val_ratio=val_ratio)
    graph = build_normalized_graph(n_users, n_items, train_pairs, device)
    return {
        "dataset_name": dataset_name,
        "data": data,
        "is_real": is_real,
        "data_filtered": data_filtered,
        "n_users": n_users,
        "n_items": n_items,
        "train_pairs": train_pairs,
        "val_pairs": val_pairs,
        "test_pairs": test_pairs,
        "graph": graph,
    }


def run_full_pipeline(dataset_name, prepared=None, min_interactions=MIN_INTERACTIONS,
                       embed_dim=EMBED_DIM, n_layers=N_LAYERS, epochs=N_EPOCHS,
                       device=DEVICE, verbose=True):
    """Xây dataset adapter + tất cả model (PureMF, LightGCN, NGCF, GAT, UltraGCN, Sheaf4Rec) rồi
    huấn luyện/đánh giá trên MỘT dataset. Trả về (results_df, histories)."""
    log = print if verbose else (lambda *a, **k: None)

    if prepared is None:
        prepared = prepare_dataset(dataset_name, min_interactions=min_interactions, device=device)
    n_users, n_items = prepared["n_users"], prepared["n_items"]
    log(f"[{dataset_name}] {n_users} users, {n_items} items, "
        f"{len(prepared['train_pairs'])} train interactions")

    local_config = make_config(embed_dim=embed_dim, n_layers=n_layers)
    configure_world(local_config, dataset_name)
    ds = GraphRecDataset(n_users, n_items, prepared["train_pairs"], prepared["test_pairs"], prepared["graph"])
    val_view = ValidationView(ds, prepared["val_pairs"]) if prepared.get("val_pairs") else None
    utils.set_seed(SEED)

    models = {
        "PureMF": PureMF(local_config, ds).to(device),
        "LightGCN": LightGCN(local_config, ds).to(device),
        **build_extra_models(local_config, ds, device=device),
    }

    histories, results = {}, {}
    for name, model in models.items():
        bpr_loss = utils.BPRLoss(model, local_config)
        histories[name] = train_bpr_model(ds, model, bpr_loss, epochs,
                                           name=f"{dataset_name}/{name}", log_every=max(epochs // 2, 1),
                                           val_view=val_view)
        results[name] = evaluate_official(ds, model, device=device)

    results_df = pd.DataFrame(results).T[RESULT_COLUMNS]
    results_df["is_real_data"] = prepared["is_real"]
    return results_df, histories
