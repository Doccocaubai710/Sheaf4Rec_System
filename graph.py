import numpy as np
import scipy.sparse as sp
import torch

from config import DEVICE


def build_normalized_graph(n_u, n_i, pairs, device=DEVICE):
    """Xây edge_index và ma trận kề chuẩn hoá (symmetric normalized adjacency, sparse)."""
    train_u = np.array([u for u, i in pairs])
    train_i = np.array([i for u, i in pairs])

    row = np.concatenate([train_u, train_i + n_u])
    col = np.concatenate([train_i + n_u, train_u])
    data_ = np.ones(len(row))

    n_nodes = n_u + n_i
    A = sp.coo_matrix((data_, (row, col)), shape=(n_nodes, n_nodes))

    deg = np.array(A.sum(axis=1)).flatten()
    deg[deg == 0] = 1e-10
    d_inv_sqrt = np.power(deg, -0.5)
    D_inv_sqrt = sp.diags(d_inv_sqrt)
    A_norm = (D_inv_sqrt @ A @ D_inv_sqrt).tocoo()

    indices = torch.tensor(np.vstack([A_norm.row, A_norm.col]), dtype=torch.long)
    values = torch.tensor(A_norm.data, dtype=torch.float32)
    A_norm_torch = torch.sparse_coo_tensor(indices, values, size=(n_nodes, n_nodes)).coalesce().to(device)
    print(f"Đồ thị: {n_nodes} nodes, {A.nnz} directed edges (sau symmetric hoá)")
    return A_norm_torch
