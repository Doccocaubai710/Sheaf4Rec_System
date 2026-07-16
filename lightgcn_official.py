"""Bridge to the official LightGCN-PyTorch repo (gusye1234/LightGCN-PyTorch).

Clones the repo, registers a stub `world` config module in sys.modules (the
official model.py/utils.py/Procedure.py read config via `import world`), then
imports the official PureMF/LightGCN/utils/Procedure unmodified. This module
has import-time side effects (git clone + dynamic imports) by design -- it is
the single place other modules go to reuse the official implementation as-is.
"""
import os
import subprocess
import sys
import types

import numpy as np

from config import DEVICE, SEED

REPO_DIR = "LightGCN-PyTorch"


def ensure_lightgcn_repo(repo_dir=REPO_DIR):
    if not os.path.exists(repo_dir):
        result = subprocess.run(
            ["git", "clone", "--depth", "1",
             "https://github.com/gusye1234/LightGCN-PyTorch.git", repo_dir],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print("Clone thất bại (có thể do mạng bị giới hạn):", result.stderr[-500:])
        else:
            print("Đã clone official repo LightGCN-PyTorch thành công.")
    else:
        print("Repo đã tồn tại, bỏ qua clone.")

    code_dir = os.path.join(repo_dir, "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    return code_dir


def make_config(embed_dim=64, n_layers=5):
    return {
        "bpr_batch_size": 2048,
        "latent_dim_rec": embed_dim,
        "lightGCN_n_layers": n_layers,
        "dropout": 0,
        "keep_prob": 0.6,
        "A_split": False,
        "pretrain": 0,
        "decay": 1e-4,
        "lr": 1e-3,
        "test_u_batch_size": 100,
        "multicore": 0,
        "A_n_fold": 100,
        "bigdata": False,
    }


def _register_stub_world(config, dataset_name, model_name="lgn", device=DEVICE, seed=SEED, topks=(10, 20)):
    world = types.ModuleType("world")
    world.cprint = lambda words: print(f"[world] {words}")
    world.config = config
    world.device = device
    world.dataset = dataset_name
    world.model_name = model_name
    world.seed = seed
    world.tensorboard = False
    world.topks = list(topks)
    sys.modules["world"] = world
    return world


# Cloning + registering the stub `world` module must happen BEFORE importing
# the official modules below, since they do `import world` at import time.
ensure_lightgcn_repo()
stub_world = _register_stub_world(make_config(), dataset_name="amazon_beauty")

from dataloader import BasicDataset  # noqa: E402
from model import PureMF, LightGCN  # noqa: E402
import utils  # noqa: E402
import Procedure  # noqa: E402

print("Đã import thành công model.PureMF, model.LightGCN, utils, Procedure (official code).")


def configure_world(config, dataset_name, model_name="lgn"):
    """Mutate the shared `world` stub in place so official modules that already
    hold a reference to it (model.py, utils.py, Procedure.py) see the update."""
    stub_world.config = config
    stub_world.dataset = dataset_name
    stub_world.model_name = model_name
    return stub_world


class GraphRecDataset(BasicDataset):
    """Adapter TỔNG QUÁT -- nạp dữ liệu (n_users/n_items/train_pairs/test_pairs/graph) vào
    đúng interface BasicDataset gốc, dùng chung cho mọi dataset."""

    def __init__(self, n_users, n_items, train_pairs, test_pairs, A_norm_sparse):
        super().__init__()
        self._n_users = n_users
        self._m_items = n_items
        self.Graph = A_norm_sparse

        user_items = {}
        for u, i in train_pairs:
            user_items.setdefault(u, []).append(i)
        self._allPos = [np.array(user_items.get(u, []), dtype=np.int64) for u in range(n_users)]

        self._testDict = {}
        for u, i in test_pairs:
            self._testDict.setdefault(u, []).append(i)

        self._trainDataSize = len(train_pairs)

    @property
    def n_users(self):
        return self._n_users

    @property
    def m_items(self):
        return self._m_items

    @property
    def trainDataSize(self):
        return self._trainDataSize

    @property
    def testDict(self):
        return self._testDict

    @property
    def allPos(self):
        return self._allPos

    def getUserPosItems(self, users):
        return [self._allPos[u] for u in users]

    def getSparseGraph(self):
        return self.Graph
