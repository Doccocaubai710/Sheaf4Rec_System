import numpy as np
import torch

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EMBED_DIM = 64
N_LAYERS = 5

MIN_INTERACTIONS = 2
N_EPOCHS = 100

VAL_RATIO = 0.2  # tỉ lệ user trong test set dùng làm validation cho early stopping
EARLY_STOP_EVAL_EVERY = 5  # đánh giá validation mỗi bao nhiêu epoch
EARLY_STOP_PATIENCE = 6  # dừng nếu không cải thiện sau bấy nhiêu lần đánh giá liên tiếp
EARLY_STOP_METRIC = "NDCG@10"

PRIMARY_DATASET = "amazon_beauty"


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
