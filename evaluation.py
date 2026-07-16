import numpy as np
import torch

from config import DEVICE
from lightgcn_official import utils


class ValidationView:
    """View nhẹ dùng chung allPos (item đã tương tác trong train) của 1 GraphRecDataset nhưng
    thay testDict bằng 1 tập held-out khác (validation). Dùng để early-stop trong lúc train mà
    không đụng vào test set cuối cùng (tránh rò rỉ thông tin khi chọn epoch dừng)."""

    def __init__(self, base_dataset, pairs):
        self.allPos = base_dataset.allPos
        self._testDict = {}
        for u, i in pairs:
            self._testDict.setdefault(u, []).append(i)

    @property
    def testDict(self):
        return self._testDict

    def getUserPosItems(self, users):
        return [self.allPos[u] for u in users]


def evaluate_official(dataset, model, ks=(10, 20), batch_size=1000, device=DEVICE):
    """Đánh giá dùng metric formulas chính thức (utils.RecallPrecision_ATk, utils.NDCGatK_r)."""
    model.eval()
    testDict = dataset.testDict
    users = list(testDict.keys())
    max_k = max(ks)

    all_topk = []
    ground_truth = []

    with torch.no_grad():
        for start in range(0, len(users), batch_size):
            batch_users = users[start:start + batch_size]
            batch_users_t = torch.tensor(batch_users, dtype=torch.long, device=device)
            ratings = model.getUsersRating(batch_users_t)

            allPos = dataset.getUserPosItems(batch_users)
            exclude_index, exclude_items = [], []
            for i, items in enumerate(allPos):
                exclude_index += [i] * len(items)
                exclude_items += list(items)
            if exclude_index:
                ratings[exclude_index, exclude_items] = -(1 << 10)

            _, topk_idx = torch.topk(ratings, k=max_k)
            all_topk.append(topk_idx.cpu().numpy())
            ground_truth.extend([testDict[u] for u in batch_users])

    topk_idx = np.concatenate(all_topk, axis=0)
    r = utils.getLabel(ground_truth, topk_idx)  # OFFICIAL function

    metrics = {}
    for k in ks:
        ret = utils.RecallPrecision_ATk(ground_truth, r, k)  # OFFICIAL function
        metrics[f"Recall@{k}"] = ret["recall"] / len(users)
        metrics[f"Precision@{k}"] = ret["precision"] / len(users)
        metrics[f"NDCG@{k}"] = utils.NDCGatK_r(ground_truth, r, k) / len(users)  # OFFICIAL function

    hits = (r[:, :10].sum(axis=1) > 0).sum()
    metrics["HitRatio@10"] = hits / len(users)
    return metrics
