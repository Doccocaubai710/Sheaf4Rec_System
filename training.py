import copy

from config import EARLY_STOP_EVAL_EVERY, EARLY_STOP_METRIC, EARLY_STOP_PATIENCE
from evaluation import evaluate_official
from lightgcn_official import Procedure


def train_bpr_model(dataset, model, bpr_loss, epochs, name="model", log_every=5,
                     val_view=None, eval_every=EARLY_STOP_EVAL_EVERY,
                     patience=EARLY_STOP_PATIENCE, metric_key=EARLY_STOP_METRIC):
    """Vòng lặp huấn luyện dùng đúng official Procedure.BPR_train_original, tái sử dụng
    cho mọi model (official hoặc tự triển khai) miễn có .bpr_loss(users,pos,neg).

    Nếu truyền val_view (ValidationView tách riêng khỏi test set cuối), sẽ early-stop theo
    metric_key đo trên validation và khôi phục lại trọng số tốt nhất trước khi trả về. Cần
    thiết vì các model không hội tụ giống nhau: LightGCN cải thiện đều tới epoch ~100, trong
    khi Sheaf4Rec (original) đạt đỉnh NDCG@10 ở epoch ~5 rồi giảm dần do overfit -- train cố
    định 1 số epoch như nhau cho mọi model sẽ bất công với model overfit sớm."""
    history = []
    best_metric, best_epoch, best_state, rounds_without_improve = -1.0, -1, None, 0

    for epoch in range(epochs):
        out = Procedure.BPR_train_original(dataset, model, bpr_loss, epoch)
        loss_val = float(out.split("loss")[1].split("-")[0])
        history.append(loss_val)
        if epoch % log_every == 0 or epoch == epochs - 1:
            print(f"[{name}] Epoch {epoch:3d} | {out}")

        if val_view is not None and (epoch % eval_every == 0 or epoch == epochs - 1):
            val_score = evaluate_official(val_view, model)[metric_key]
            if val_score > best_metric:
                best_metric, best_epoch = val_score, epoch
                best_state = copy.deepcopy(model.state_dict())
                rounds_without_improve = 0
            else:
                rounds_without_improve += 1
            print(f"[{name}] Epoch {epoch:3d} | val {metric_key}={val_score:.4f} "
                  f"(best={best_metric:.4f} @ epoch {best_epoch})")
            if rounds_without_improve >= patience:
                print(f"[{name}] Early stopping tại epoch {epoch} "
                      f"(val {metric_key} không cải thiện trong {patience * eval_every} epoch)")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[{name}] Khôi phục trọng số tốt nhất tại epoch {best_epoch} "
              f"(val {metric_key}={best_metric:.4f})")

    return history
