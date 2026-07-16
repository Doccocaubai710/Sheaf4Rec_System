import random

from config import MIN_INTERACTIONS, SEED, VAL_RATIO


def preprocess(data, min_interactions=MIN_INTERACTIONS, max_iter=5):
    """Remove duplicates + k-core filtering, rồi map user/item id sang chỉ số liên tục."""
    data = data.drop_duplicates(subset=["user_id", "item_id"], keep="last").reset_index(drop=True)
    for _ in range(max_iter):
        u_counts = data["user_id"].value_counts()
        i_counts = data["item_id"].value_counts()
        valid_users = u_counts[u_counts >= min_interactions].index
        valid_items = i_counts[i_counts >= min_interactions].index
        new_data = data[data["user_id"].isin(valid_users) & data["item_id"].isin(valid_items)]
        if len(new_data) == len(data):
            break
        data = new_data
    data = data.reset_index(drop=True)

    user_ids, item_ids = data["user_id"].unique(), data["item_id"].unique()
    user2idx = {u: i for i, u in enumerate(user_ids)}
    item2idx = {it: i for i, it in enumerate(item_ids)}
    data["u_idx"] = data["user_id"].map(user2idx)
    data["i_idx"] = data["item_id"].map(item2idx)

    return data, user2idx, item2idx, len(user_ids), len(item_ids)


def leave_one_out_split(data):
    """Train/test split (leave-one-out theo timestamp cho mỗi user)."""
    data = data.sort_values(["u_idx", "timestamp"])
    test_rows = data.groupby("u_idx").tail(1)
    train_rows = data.drop(test_rows.index)
    train_pairs = list(set(zip(train_rows["u_idx"], train_rows["i_idx"])))
    test_pairs = list(zip(test_rows["u_idx"], test_rows["i_idx"]))
    return train_pairs, test_pairs


def split_validation(test_pairs, val_ratio=VAL_RATIO, seed=SEED):
    """Tách 1 phần USER (không phải interaction) trong test set ra làm validation set, dùng để
    early-stop mà không đụng vào train graph lẫn không rò rỉ vào test set cuối cùng."""
    users = sorted({u for u, _ in test_pairs})
    rng = random.Random(seed)
    rng.shuffle(users)
    n_val = max(1, int(len(users) * val_ratio))
    val_users = set(users[:n_val])
    val_pairs = [(u, i) for u, i in test_pairs if u in val_users]
    remaining_pairs = [(u, i) for u, i in test_pairs if u not in val_users]
    return val_pairs, remaining_pairs
