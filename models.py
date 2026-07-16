import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as geom_nn
from torch_geometric.utils import degree

from config import DEVICE


class BPRModelBase(nn.Module):
    """Lớp cơ sở dùng chung: cùng công thức BPR loss với official PureMF/LightGCN, để so sánh
    công bằng ảnh hưởng của kiến trúc propagation, không phải ảnh hưởng của loss khác nhau."""

    def bpr_loss(self, users, pos, neg):
        users_emb, items_emb = self.forward()
        user_e, pos_e, neg_e = users_emb[users], items_emb[pos], items_emb[neg]
        pos_scores = torch.mul(user_e, pos_e).sum(dim=1)
        neg_scores = torch.mul(user_e, neg_e).sum(dim=1)
        loss = torch.mean(nn.Softplus()(neg_scores - pos_scores))
        reg_loss = (1 / 2) * (user_e.norm(2).pow(2) + pos_e.norm(2).pow(2) + neg_e.norm(2).pow(2)) / float(len(users))
        return loss, reg_loss

    def getUsersRating(self, users):
        u, i = self.forward()
        return torch.matmul(u[users], i.t())


class NGCFConv(geom_nn.MessagePassing):
    """Port trung thực NGCFConv từ Sheaf4Rec/competitors/ngcf.py -- đây chính là baseline NGCF
    mà paper Sheaf4Rec dùng để so sánh (import qua `from competitors import ngcf`), đúng công
    thức propagation gốc của NGCF: message_{u<-i} = norm*(W1 e_i + W2 (e_i ⊙ e_u)), cộng thêm
    self-connection W1 e_u sau khi aggregate, rồi dropout + LeakyReLU."""

    def __init__(self, latent_dim, dropout, bias=True):
        super().__init__(aggr="add")
        self.dropout = dropout
        self.lin_1 = nn.Linear(latent_dim, latent_dim, bias=bias)
        self.lin_2 = nn.Linear(latent_dim, latent_dim, bias=bias)
        nn.init.xavier_uniform_(self.lin_1.weight)
        nn.init.xavier_uniform_(self.lin_2.weight)

    def forward(self, x, edge_index):
        from_, to_ = edge_index
        deg = degree(to_, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0
        norm = deg_inv_sqrt[from_] * deg_inv_sqrt[to_]

        out = self.propagate(edge_index, x=(x, x), norm=norm)
        out = out + self.lin_1(x)
        out = F.dropout(out, self.dropout, self.training)
        return F.leaky_relu(out)

    def message(self, x_j, x_i, norm):
        return norm.view(-1, 1) * (self.lin_1(x_j) + self.lin_2(x_j * x_i))


class NGCFRec(BPRModelBase):
    """NGCF nhiều lớp thực sự (bản trước chỉ lan truyền 1-hop, không xếp chồng theo n_layers):
    xếp chồng n_layers NGCFConv (giống hệt cách RecSysGNN(model='ngcf') dùng trong repo gốc),
    rồi lấy trung bình embedding của tất cả các layer (kể cả layer 0/ego) -- đúng cách
    RecSysGNN kết hợp layer cho 'ngcf' (torch.mean(torch.stack(embs), dim=0)), giống hệt
    LightGCN để phép so sánh công bằng về độ sâu propagation."""

    def __init__(self, config, dataset, dropout=0.1):
        super().__init__()
        self.n_user, self.m_item = dataset.n_users, dataset.m_items
        self.latent_dim = config["latent_dim_rec"]
        self.n_layers = config.get("lightGCN_n_layers", 3)
        self.embedding_user = nn.Embedding(self.n_user, self.latent_dim)
        self.embedding_item = nn.Embedding(self.m_item, self.latent_dim)
        nn.init.normal_(self.embedding_user.weight, std=0.1)
        nn.init.normal_(self.embedding_item.weight, std=0.1)
        self.edge_index = dataset.Graph.indices()
        self.convs = nn.ModuleList(
            NGCFConv(self.latent_dim, dropout) for _ in range(self.n_layers)
        )

    def forward(self):
        x = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
        embs = [x]
        for conv in self.convs:
            x = conv(x, self.edge_index)
            embs.append(x)
        out = torch.mean(torch.stack(embs, dim=1), dim=1)
        return torch.split(out, [self.n_user, self.m_item])


class GATRec(BPRModelBase):
    """GAT nhiều lớp thực sự (bản trước chỉ 1 lớp GATConv, không đa-hop): xếp chồng n_layers
    GATConv(heads=1), đúng như baseline GAT của Sheaf4Rec (`GATConv(latent_dim, latent_dim, 1,
    0.6)` lặp lại num_layers lần trong RecSysGNN(model='gat')), rồi lấy trung bình embedding
    các layer như LightGCN/NGCF. Dùng keyword arg `dropout=0.6` thay vì truyền 0.6 theo vị trí
    như code gốc -- trong chữ ký GATConv(in, out, heads, concat, negative_slope, dropout,...),
    tham số thứ 4 là `concat` chứ không phải `dropout`, nên code gốc vô tình gán 0.6 vào
    `concat` (vẫn truthy nên không đổi hành vi) thay vì bật dropout attention như có vẻ tác giả
    định làm; ở đây set đúng dropout=0.6 cho đúng ý định gốc."""

    def __init__(self, config, dataset, dropout=0.6):
        super().__init__()
        self.n_user, self.m_item = dataset.n_users, dataset.m_items
        self.latent_dim = config["latent_dim_rec"]
        self.n_layers = config.get("lightGCN_n_layers", 3)
        self.embedding_user = nn.Embedding(self.n_user, self.latent_dim)
        self.embedding_item = nn.Embedding(self.m_item, self.latent_dim)
        nn.init.normal_(self.embedding_user.weight, std=0.1)
        nn.init.normal_(self.embedding_item.weight, std=0.1)
        self.edge_index = dataset.Graph.indices()
        self.convs = nn.ModuleList(
            geom_nn.GATConv(self.latent_dim, self.latent_dim, heads=1, dropout=dropout)
            for _ in range(self.n_layers)
        )

    def forward(self):
        x = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
        embs = [x]
        for conv in self.convs:
            x = conv(x, self.edge_index)
            embs.append(x)
        out = torch.mean(torch.stack(embs, dim=1), dim=1)
        return torch.split(out, [self.n_user, self.m_item])


class UltraGCNRec(BPRModelBase):
    def __init__(self, config, dataset):
        super().__init__()
        self.n_user, self.m_item = dataset.n_users, dataset.m_items
        self.embedding_user = nn.Embedding(self.n_user, config["latent_dim_rec"])
        self.embedding_item = nn.Embedding(self.m_item, config["latent_dim_rec"])
        nn.init.normal_(self.embedding_user.weight, std=0.1)
        nn.init.normal_(self.embedding_item.weight, std=0.1)

    def forward(self):
        return self.embedding_user.weight, self.embedding_item.weight


class SheafDiffusionRec(BPRModelBase):
    """Vanilla Neural Sheaf Diffusion đơn giản hoá (stalk d=1), theo Sheaf4Rec Sec 3.3/4.5:
    X(t+1) = X(t) - Delta_F X(t), với Delta_F là sheaf Laplacian chuẩn hoá xây từ 1 hệ số
    restriction vô hướng học được cho MỖI NODE (không phải official implementation)."""

    def __init__(self, config, dataset):
        super().__init__()
        self.n_user, self.m_item = dataset.n_users, dataset.m_items
        self.latent_dim = config["latent_dim_rec"]
        self.n_layers = config.get("lightGCN_n_layers", 3)
        self.embedding_user = nn.Embedding(self.n_user, self.latent_dim)
        self.embedding_item = nn.Embedding(self.m_item, self.latent_dim)
        nn.init.normal_(self.embedding_user.weight, std=0.1)
        nn.init.normal_(self.embedding_item.weight, std=0.1)
        self.graph = dataset.Graph
        n_nodes = self.n_user + self.m_item
        self.restriction = nn.Parameter(torch.ones(n_nodes))  # F_{v<|e} vô hướng, 1 giá trị/node

    def _sheaf_graph(self):
        idx = self.graph.indices()
        base_val = self.graph.values()
        sheaf_val = base_val * self.restriction[idx[0]] * self.restriction[idx[1]]
        return torch.sparse_coo_tensor(idx, sheaf_val, self.graph.shape).coalesce()

    def forward(self):
        ego = torch.cat([self.embedding_user.weight, self.embedding_item.weight])
        sheaf_graph = self._sheaf_graph()
        embs, x = [ego], ego
        for _ in range(self.n_layers):
            x = torch.sparse.mm(sheaf_graph, x)  # bước diffusion
            embs.append(x)
        out = torch.mean(torch.stack(embs, dim=1), dim=1)  # layer combination như LightGCN
        return torch.split(out, [self.n_user, self.m_item])


class SheafConvLayerOriginal(nn.Module):
    """Port trung thực của SheafConvLayer gốc (Sheaf4Rec/models.py), chỉ thay 2 chỗ:
    (1) num_nodes/edge_index truyền qua constructor thay vì biến global `number_of_nodes`
    lấy từ `from dataset import *` trong repo gốc; (2) scatter_add (torch_scatter, không có
    trong env này) thay bằng zeros().index_add_() tương đương. Toán học (restriction map học
    theo từng EDGE bằng 1 MLP, sheaf Laplacian chuẩn hoá, linear transform + step residual mỗi
    layer) giữ nguyên như bản gốc."""

    def __init__(self, num_nodes, edge_index, latent_dim, step_size=1.0):
        super().__init__()
        self.num_nodes = num_nodes
        self.edge_index = edge_index
        self.step_size = step_size
        self.linear = nn.Linear(latent_dim, latent_dim)
        self.sheaf_learner = nn.Linear(2 * latent_dim, 1, bias=False)
        self.left_idx, self.right_idx = self._compute_left_right_map_index()

    def _compute_left_right_map_index(self):
        edge_index_cpu = self.edge_index.cpu()
        edge_to_idx = {
            (edge_index_cpu[0, e].item(), edge_index_cpu[1, e].item()): e
            for e in range(edge_index_cpu.size(1))
        }
        left_index, right_index = [], []
        for e in range(edge_index_cpu.size(1)):
            source, target = edge_index_cpu[0, e].item(), edge_index_cpu[1, e].item()
            left_index.append(e)
            right_index.append(edge_to_idx[(target, source)])

        device = self.edge_index.device
        left_index = torch.tensor(left_index, dtype=torch.long, device=device)
        right_index = torch.tensor(right_index, dtype=torch.long, device=device)
        return left_index, right_index

    def _laplacian_matmul(self, maps, y):
        """Tính laplacian @ y mà KHÔNG dựng sparse_coo_tensor rồi gọi torch.sparse.mm: khi
        values của sparse tensor cần gradient (trường hợp của ta, vì maps phụ thuộc
        sheaf_learner), backward của torch.sparse.mm dựng 1 ma trận dense (num_nodes,
        num_nodes) để tính grad cho values -- với đồ thị vài chục nghìn node việc này tốn
        hàng GB và gây OOM. Thay bằng index_add_/gather thủ công cho đúng kết quả toán học
        (identical với sparse_matrix @ y) nhưng không có bước dense N*N nào."""
        row, col = self.edge_index
        left_maps = torch.index_select(maps, index=self.left_idx, dim=0)
        right_maps = torch.index_select(maps, index=self.right_idx, dim=0)
        non_diag_maps = -left_maps * right_maps
        diag_maps = torch.zeros(self.num_nodes, 1, device=maps.device, dtype=maps.dtype)
        diag_maps.index_add_(0, row, maps ** 2)

        d_sqrt_inv = (diag_maps + 1).pow(-0.5)
        left_norm, right_norm = d_sqrt_inv[row], d_sqrt_inv[col]
        norm_maps = left_norm * non_diag_maps * right_norm
        diag = d_sqrt_inv * diag_maps * d_sqrt_inv

        off_diag_contrib = torch.zeros_like(y).index_add_(0, row, norm_maps * y[col])
        return diag * y + off_diag_contrib

    def _predict_restriction_maps(self, x):
        row, col = self.edge_index
        x_row = torch.index_select(x, dim=0, index=row)
        x_col = torch.index_select(x, dim=0, index=col)
        maps = self.sheaf_learner(torch.cat([x_row, x_col], dim=1))
        return torch.tanh(maps)

    def forward(self, x):
        maps = self._predict_restriction_maps(x)
        y = self.linear(x)
        return x - self.step_size * self._laplacian_matmul(maps, y)


class SheafDiffusionRecOriginal(BPRModelBase):
    """Port của kiến trúc Sheaf4Rec GỐC (Sheaf4Rec/models.py: SheafConvLayer + RecSysGNN
    model='sheaf'), khác với SheafDiffusionRec (simplified) ở trên tại 3 điểm cốt lõi:
    (1) restriction map học theo từng EDGE từ 1 MLP nhận concat(embedding 2 đầu mút), không
    phải 1 scalar tĩnh học theo từng NODE; (2) sheaf Laplacian chuẩn hoá dựng lại từ đầu (degree
    = tổng bình phương map), không phải nhân đè lên adjacency đã chuẩn hoá của LightGCN;
    (3) mỗi layer có linear transform + step-size residual riêng, và các layer được NỐI
    (concat) thay vì lấy trung bình -- nên vector biểu diễn cuối cùng có chiều
    latent_dim * (n_layers + 1)."""

    def __init__(self, config, dataset, step_size=1.0):
        super().__init__()
        self.n_user, self.m_item = dataset.n_users, dataset.m_items
        self.latent_dim = config["latent_dim_rec"]
        self.n_layers = config.get("lightGCN_n_layers", 3)
        n_nodes = self.n_user + self.m_item
        self.embedding = nn.Embedding(n_nodes, self.latent_dim)
        nn.init.normal_(self.embedding.weight, std=0.1)
        edge_index = dataset.Graph.indices()
        self.convs = nn.ModuleList(
            SheafConvLayerOriginal(n_nodes, edge_index, self.latent_dim, step_size=step_size)
            for _ in range(self.n_layers)
        )

    def forward(self):
        x = self.embedding.weight
        embs = [x]
        for conv in self.convs:
            x = conv(x)
            embs.append(x)
        out = torch.cat(embs, dim=-1)
        return torch.split(out, [self.n_user, self.m_item])


def build_extra_models(config, dataset, device=DEVICE):
    return {
        "NGCF": NGCFRec(config, dataset).to(device),
        "GAT": GATRec(config, dataset).to(device),
        "UltraGCN": UltraGCNRec(config, dataset).to(device),
        "Sheaf4Rec (simplified)": SheafDiffusionRec(config, dataset).to(device),
        "Sheaf4Rec (original)": SheafDiffusionRecOriginal(config, dataset).to(device),
    }
