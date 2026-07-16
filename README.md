# Face Attribute Search — Human-in-the-loop

Hệ thống tìm kiếm khuôn mặt từ **mô tả bằng lời** (như lời khai nhân chứng), theo
vòng lặp có người tham gia: mô tả → lọc theo thuộc tính → chọn ảnh neo (anchor) →
tinh chỉnh bằng độ tương đồng bộ phận + mô tả bổ sung → lặp đến khi ra đúng người.

## 1. Tổng quan pipeline

```
User Query (text)
      │
      ▼
Qwen trích attribute  ──►  ép về vocab (enum) cố định
      │
      ▼
Giai đoạn 1: Attribute matching trên CSV
  · gender / age là HARD FILTER (loại thẳng nếu không khớp)
  · các attribute khác cộng điểm mềm
      │
      ▼
Top-K khuôn mặt  ──►  người dùng CLICK chọn 1 ảnh làm ANCHOR
      │
      ▼
Giai đoạn 2 (lặp):
  · Image similarity: fuse embedding các bộ phận (eye/eyebrow/lips/nose)
    của anchor  →  cosine với DB fusion  →  ranking
  · Additional text (tùy chọn): attribute matching bổ sung
  · Gộp:  score = α·image + (1-α)·text   (giữ hard-filter gender/age)
      │
      ▼
Top-K mới  ──►  chọn anchor mới  ──►  lặp lại
```

Điểm cốt lõi:
- **Giai đoạn 1** = text → thuộc tính, khớp trên các file CSV.
- **Giai đoạn 2** = ảnh anchor → embedding bộ phận đã fuse sẵn, so cosine với DB.
- **Không** train model nào lúc chạy; mọi embedding đã được tính sẵn.

## 2. Thành phần đã xây dựng

| Thành phần | File / thư mục | Mô tả |
|---|---|---|
| Trích landmark + crop bộ phận | `process_dataset.py` | InsightFace 68 landmark → crop eye/eyebrow/nose/mouth/jaw/cheek + face, xuất ImageFolder theo ID + `meta.json` (kích thước normalize) |
| Attribute CSV | `csv/*.csv` | Mỗi bộ phận 1 file (eyes, eyebrow, nose, lips, chin, forehead, cheek, face, skin, age_gender), gán bằng LLM |
| Part-fusion (Triton) | `triton_model/` | Model gộp embedding 4 bộ phận (eye, eyebrow, lips, nose) → 1 vector 512-D theo `part_mask` |
| DB fusion (8 mask) | `summarize/*.json` | Chạy fusion trên toàn DB với 8 tổ hợp mask cố định |
| Đánh giá | `eval_rewrite.py` | Qwen viết lại `reason` → search lại → Recall@5/10/25 |
| Ứng dụng search | `search_hitl.py` | UI Gradio 2 giai đoạn + vòng lặp human-in-the-loop |

### Bảng mask → file fusion (thứ tự part: `[eye, eyebrow, lips, nose]`, eye luôn = 1)

| Bộ phận dùng | Mask | File trong `summarize/` |
|---|---|---|
| eye | `[1,0,0,0]` | `test_summarize_eye_only.json` |
| eye + eyebrow | `[1,1,0,0]` | `test_sumarize_embedding_w_eyebrows.json` |
| eye + lips | `[1,0,1,0]` | `test_sumarize_embedding_w_mouth.json` |
| eye + nose | `[1,0,0,1]` | `test_sumarize_embedding_w_nose.json` |
| eye + eyebrow + lips | `[1,1,1,0]` | `test_sumarize_embedding_wo_nose.json` |
| eye + eyebrow + nose | `[1,1,0,1]` | `test_sumarize_embedding_wo_mouth.json` |
| eye + lips + nose | `[1,0,1,1]` | `test_sumarize_embedding_wo_eyebrows.json` |
| eye + eyebrow + lips + nose | `[1,1,1,1]` | `test_sumarize_embedding_full.json` |

## 3. Cài đặt

Khuyến nghị **2 môi trường tách biệt** (tránh xung đột giữa InsightFace/ONNX và transformers):

```bash
# env cho search + LLM
conda create -n qwen_search python=3.10 -y
conda activate qwen_search
# GPU Blackwell (RTX 50xx): dùng bản CUDA 12.8 stable, KHÔNG dùng --pre/nightly
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install "transformers>=4.45" accelerate huggingface_hub pandas numpy gradio sentencepiece

# env cho tiền xử lý (crop landmark)
conda create -n face_prep python=3.10 -y
conda activate face_prep
pip install insightface onnxruntime-gpu opencv-python numpy
```

Tải model Qwen về local (chạy một lần):

```bash
export HF_HOME=$PWD/hf_cache
hf auth login
hf download Qwen/Qwen2.5-7B-Instruct --local-dir models/Qwen2.5-7B-Instruct
```

> Card 16GB nên dùng bản 4-bit (`Qwen/Qwen2.5-7B-Instruct-AWQ`) hoặc `Qwen2.5-3B-Instruct`.

## 4. Chạy từng bước

### 4.1. Tiền xử lý: crop bộ phận từ ảnh (env `face_prep`)

Input là folder phẳng các ảnh `{ID}.png`:

```bash
python process_dataset.py --input vnface_best_shot --out train_data
```

Kết quả: `train_data/<part>/<ID>/<ID>.png` (ImageFolder) + `train_data/meta/<ID>.json`.

### 4.2. (Tùy chọn) Sinh DB fusion bằng Triton

```bash
cd triton_model && docker compose up        # khởi động Triton
# sinh file fusion cho 1 mask, ví dụ full [1,1,1,1]:
python triton_model/infer_folder_to_json.py \
    --input-root /path/to/part_embeddings \
    --parts eye,eyebrow,lips,nose \
    --query-parts eye,eyebrow,lips,nose \
    --output-json summarize/test_sumarize_embedding_full.json
```

Lặp lại cho đủ 8 mask (xem bảng ở mục 2).

### 4.3. Chạy ứng dụng search (env `qwen_search`)

```bash
python search_hitl.py \
  --csv-dir ./csv \
  --fusion-dir ./summarize \
  --qwen-model models/Qwen2.5-7B-Instruct \
  --img-root vnface_aligned_1024 \
  --top-k 12
```

Mở `http://127.0.0.1:7860` trong trình duyệt. Thêm `--share` nếu chạy remote cần link public.

**Cách dùng UI:**
1. Nhập mô tả tiếng Anh → **Search (GĐ1)**. Gender/age được lọc cứng.
2. **Click 1 ảnh** trong gallery → nó thành *anchor* (hiện bên trái).
3. Tick các bộ phận **đã giống** (eye luôn bật), gõ thêm *Additional requirements*, chỉnh **α** → **Refine (GĐ2)**.
4. Click ảnh mới để đổi anchor → lặp lại đến khi ra đúng người.

### 4.4. (Tùy chọn) Đánh giá Recall

```bash
python eval_rewrite.py \
  --csv-dir ./csv \
  --qwen-model models/Qwen2.5-7B-Instruct \
  --groups eyebrows \
  --limit 200
```

In ra Recall@5 / @10 / @25.

## 5. Ghi chú kỹ thuật

- **Chuẩn hóa key + value của LLM:** Qwen đôi khi trả key `age_gender_gender` thay vì
  `age_gender.gender`, hoặc value `young adult` thay vì `young-adult`. Code chuẩn hóa
  cả key lẫn value (bỏ dấu chấm/gạch nối/khoảng trắng) trước khi khớp vocab — nếu bỏ
  bước này, thuộc tính sẽ bị loại âm thầm và hard-filter không hoạt động.
- **Hard-filter gender/age** được **nhớ xuyên suốt** các vòng lặp (kể cả nhánh image),
  nên kết quả không rơi ra người khác giới/khác nhóm tuổi giữa chừng.
- **ID khớp giữa CSV, embedding và ảnh** = tên file bỏ đuôi (`C3DTD__22260001`). Lệch
  key là giai đoạn 2 ra rỗng.
- **Lưu ý bản chất embedding:** part-embedding là embedding *nhận diện danh tính*, nên
  "tìm mắt giống" thiên về kéo ra người giống toàn cục hơn là hình dạng mắt tương tự.

## 6. Cấu trúc thư mục

```
FaceSketch/
├── search_hitl.py            # app search chính (GĐ1 + GĐ2 + vòng lặp)
├── process_dataset.py        # crop bộ phận từ ảnh -> ImageFolder + meta
├── eval_rewrite.py           # đánh giá Recall@k
├── triton_model/             # PartFusion model + client
├── csv/                      # attribute CSV (gitignored)
├── embedding/                # part embedding JSON (gitignored)
├── summarize/                # 8 file DB fusion (gitignored)
├── vnface_aligned_1024/      # ảnh gốc theo ID (gitignored)
├── models/                   # Qwen + weights (gitignored)
└── README.md
```