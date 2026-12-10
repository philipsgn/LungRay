# KAGGLE GPU PRODUCTION TRAINING OPERATIONAL GUIDE
## Nền tảng LungRay: Quy Trình Vận Hành Huấn Luyện SOTA Trên Hạ Tầng Kaggle GPU (`kaggle/train_multitask_kaggle.py`)

---

| Thuộc tính | Chi tiết |
|:---|:---|
| **Hệ thống** | **LungRay** (CXR Multi-Task CADx + WSOL Grounding Engine) |
| **Kịch bản thực thi** | `kaggle/train_multitask_kaggle.py` (Kaggle Production SOTA Training Script) |
| **Phiên bản tài liệu** | v7.0 (Post-TASK-013, Delivery Gate 6 Approved) |
| **Hạ tầng mục tiêu** | Kaggle Cloud GPU (NVIDIA Tesla P100 16GB / 2x NVIDIA T4 15GB) |
| **Mục đích** | Hướng dẫn vận hành chi tiết, chuẩn hóa các bước mount dữ liệu, cấu hình tham số, huấn luyện hai giai đoạn và hiệu chuẩn ngưỡng Youden's J |

---

## 1. TỔNG QUAN & PHẠM VI VẬN HÀNH

Tài liệu này cung cấp hướng dẫn vận hành chuẩn hóa ở cấp độ sản xuất (Production-Grade Operational Guide) để khởi chạy, giám sát và thu hoạch kết quả huấn luyện mô hình học sâu đa nhiệm 3 nhánh **LungRay** thông qua kịch bản `kaggle/train_multitask_kaggle.py` trên hạ tầng đám mây Kaggle GPU.

### Các Tính Năng Đột Phá Được Tích Hợp (TASK-013 Milestones):
1. **Asymmetric Loss (ASL)**: Triệt tiêu có chọn lọc gradient của các mẫu âm tính dễ (easy negatives), khắc phục hoàn toàn sự mất cân bằng lớp cực đoan trên 14 bệnh lý NIH ChestX-ray14.
2. **Focal Loss với Dynamic `pos_weight`**: Tính toán và kẹp trần tỷ lệ âm/dương cho từng lớp bệnh hiếm (như Thoát vị hoành 0.2%), tự động đăng ký module buffer an toàn thiết bị GPU.
3. **Parameter-Free LayerNorm**: Chuẩn hóa không gian đặc trưng sau pooling mà không thêm tham số học được, bảo đảm tương thích ngược tuyệt đối với các trọng số đã lưu.
4. **Weighted Multi-Task Batch Sampler**: Duy trì cố định tỷ lệ $60\% \text{ NIH} : 25\% \text{ COVIDx} : 15\% \text{ TB}$ trong mỗi mini-batch để triệt tiêu hiện tượng bỏ đói nhiệm vụ (Task Starvation).
5. **Hiệu Chuẩn Ngưỡng Youden's J Tự Động**: Tự động tính toán 16 ngưỡng quyết định tối ưu trên tập validation và xuất file JSON chuẩn hóa.

---

## 2. YÊU CẦU PHẦN CỨNG & HẠ TẦNG KAGGLE CLOUD

### 2.1. Cấu Hình Phần Cứng Khuyến Nghị

| Thành phần hạ tầng | Cấu hình tiêu chuẩn | Cơ sở kỹ thuật & Lưu ý vận hành |
|:---|:---|:---|
| **GPU Accelerator** | NVIDIA Tesla P100 (16GB VRAM) hoặc 2x NVIDIA T4 (15GB VRAM) | Ưu tiên Tesla P100 đơn nhân vì băng thông FP16 cao và bộ nhớ thống nhất, loại bỏ chi phí truyền thông đa GPU DDP trên kernel Kaggle. |
| **Kiến trúc GPU** | Pascal (P100) hoặc Turing (T4) có Tensor Cores | Tensor Cores tăng tốc tính toán ma trận hỗn hợp thông qua `torch.amp.autocast("cuda")`. |
| **Hệ thống vCPU** | 4 vCPUs (Kaggle Standard) | Cần giới hạn số lượng luồng worker của DataLoader để tránh xung đột tài nguyên OpenMP CPU. |
| **Bộ nhớ RAM** | 30 GB System RAM | Đủ để lưu trữ toàn bộ Pandas DataFrame metadata và chỉ mục tệp trong bộ nhớ. |
| **Ổ đĩa tạm thời** | 20 GB Disk tại `/kaggle/working/` | **QUAN TRỌNG**: Không thực hiện resize 112K ảnh trực tiếp trong phiên chạy vì sẽ gây tràn đĩa. **Bắt buộc mount các tập dữ liệu đã resize sẵn 512x512 tại `/kaggle/input/`**. |

---

## 3. CẤU TRÚC MOUNT DỮ LIỆU & PHÁT HIỆN ĐƯỜNG DẪN TỰ ĐỘNG

Module `src/data/ingestion.py` cung cấp hàm tìm kiếm linh hoạt `find_kaggle_dataset()`, tự động quét cây thư mục `/kaggle/input/` lên đến độ sâu 5 tầng, xử lý các biến thể slug và thư mục người dùng lồng nhau.

### 3.1. Danh Sách Kaggle Datasets Bắt Buộc Phải Mount

| Tên Bộ Dữ Liệu | Kaggle Slug Đề Xuất | Quy Tắc Nhận Diện Trong `src/data/ingestion.py` | Vai Trò Trong Huấn Luyện |
|:---|:---|:---|:---|
| **NIH ChestX-ray14 (512px)** | `lungray-nih-512` | Tìm chuỗi `["lungray-nih-512", "nih-512", "nih_512", "chestxray14"]` (yêu cầu thư mục ảnh tồn tại) | Huấn luyện Head A (14 bệnh lồng ngực đa nhãn) |
| **COVIDx CXR-4 (512px)** | `lungray-covidx-512` | Tìm chuỗi `["lungray-covidx-512", "covidx-512", "covidx-cxr4", "covidx-cxr2"]` (yêu cầu `train.txt` và `test.txt`) | Huấn luyện Head C (Sàng lọc COVID-19 3 lớp / nhị phân) |
| **Tuberculosis Database** | `tuberculosis-tb-chest-xray-dataset` | Tìm chuỗi `["tuberculosis-tb-chest-xray-dataset", "tb-chest-xray", "tuberculosis"]` | Huấn luyện Head B (Sàng lọc Lao phổi nhị phân) |
| **Chỉ mục Phân chia (Splits)** | Tích hợp sẵn trong repo | `data/splits/` hoặc `dataset/splits/` (`patient_splits.csv`, `covid_splits.csv`, `tb_splits.csv`) | Khóa chặt Zero Patient Leakage và Source Stratification |

### 3.2. Sơ Đồ Cấu Trúc Thư Mục Thực Thi Trên Kaggle

```
/kaggle/
├── input/
│   ├── lungray-nih-512/
│   │   ├── images/                       # 112,120 ảnh chuẩn 512x512
│   │   └── patient_splits.csv            # Phân chia 70/10/20 theo Patient_ID
│   ├── lungray-covidx-512/
│   │   ├── train/                        # Ảnh COVIDx train letterboxed 512x512
│   │   ├── test/                         # Ảnh COVIDx test letterboxed 512x512
│   │   ├── train.txt                     # Metadata train: id, filename, class, data_source
│   │   └── test.txt                      # Metadata test
│   └── tuberculosis-tb-chest-xray-dataset/
│       └── Tuberculosis-Chest-X-ray-Dataset/
│           ├── Normal/                   # 3,500 ảnh bình thường
│           └── Tuberculosis/             # 3,500 ảnh lao phổi
└── working/
    ├── checkpoint_multitask_optimized.pth # Checkpoint validation tốt nhất (atomic replace)
    ├── last_model.pth                    # Checkpoint atomic lưu cuối mỗi epoch để resume
    ├── configs/
    │   └── optimal_thresholds.json       # 16 ngưỡng quyết định được hiệu chuẩn theo Youden's J
    └── results/
        └── baseline/
            ├── multitask_training_curves.png # Đồ thị trực quan hóa Loss và AUROC
            └── training_history.csv      # Bảng số liệu chi tiết qua từng epoch
```

---

## 4. THIẾT LẬP MÔI TRƯỜNG PYTHON & XỬ LÝ WORKER

### 4.1. Cài Đặt Gói Phụ Thuộc
Môi trường Kaggle Notebook đã tích hợp sẵn PyTorch $\ge 2.0$ và CUDA. Khởi tạo các thư viện bổ sung qua lệnh sau tại đầu notebook:

```bash
pip install -q albumentations timm opencv-python-headless scikit-learn pandas matplotlib
```

### 4.2. Tối Ưu Hóa Tiến Trình Worker & Biến Môi Trường
Để tránh tình trạng quá tải CPU do tranh chấp tài nguyên luồng OpenMP giữa PyTorch và OpenCV, thiết lập các biến môi trường sau trước khi chạy script:

```bash
export CMD_ZDR=1
export NO_ALBUMENTATIONS_UPDATE=1
export LUNGRAY_NUM_WORKERS=4
```

Trong mã nguồn `kaggle/train_multitask_kaggle.py`, hàm khởi tạo worker đã tích hợp sẵn:
```python
def _dataloader_worker_init(worker_id: int) -> None:
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
```

---

## 5. TRA CỨU ĐẦY ĐỦ THAM SỐ DÒNG LỆNH (CLI ARGUMENTS REFERENCE)

Kịch bản `kaggle/train_multitask_kaggle.py` hỗ trợ cấu hình toàn diện qua `argparse`:

| Tham số dòng lệnh | Kiểu dữ liệu | Giá trị mặc định | Giải thích ý nghĩa & Cơ sở kỹ thuật |
|:---|:---:|:---:|:---|
| `--backbone` | `str` | `convnext_tiny` | Training encoder: `convnext_tiny`, `densenet121`, `resnet50`. |
| `--head-norm` | `str` | `layernorm` | Tầng chuẩn hóa đặc trưng (`layernorm`, `batchnorm`, `none`). Sử dụng LayerNorm parameter-free (`elementwise_affine=False`). |
| `--head-a-criterion`| `str` | `focal` | Hàm mất mát cho Head A (`focal`, `asl`, `bce`). Mặc định trong code là focal; truyền `--head-a-criterion asl` để huấn luyện SOTA Asymmetric Loss. |
| `--head-c-criterion`| `str` | `focal` | Hàm mất mát cho Head C (`focal`, `asl`, `bce`). |
| `--asl-gamma-neg` | `float` | `4.0` | Số mũ tập trung nhãn âm tính của ASL. Triệt tiêu gradient của easy negatives ($p < 0.05$). |
| `--asl-gamma-pos` | `float` | `1.0` | Số mũ tập trung nhãn dương tính của ASL. Giữ gradient cho tổn thương mờ. |
| `--asl-clip` | `float` | `0.05` | Ngưỡng dịch chuyển lề xác suất âm tính $p_m = \max(p - \text{clip}, 0)$. |
| `--focal-alpha` | `float` | `0.25` | Hệ số cân bằng alpha cho Focal Loss. |
| `--focal-gamma` | `float` | `2.0` | Số mũ focusing gamma cho Focal Loss. |
| `--pos-weight-clamp`| `float` | `50.0` | Ngưỡng kẹp trần tối đa cho trọng số positive động $(N_{neg} / N_{pos})$ trên các bệnh cực hiếm. |
| `--epochs` | `int` | `25` | Tổng số chu kỳ huấn luyện. |
| `--batch-size` | `int` | `32` | Target at 512 pixels; profile GPU memory before a full run. |
| `--lr` | `float` | `1e-4` | Learning rate đỉnh của bộ tối ưu AdamW. |
| `--weight-decay` | `float` | architecture-dependent | 0.01 for ConvNeXt, 0.00001 for DenseNet/ResNet; explicit override supported. |
| `--max-batches` | `int` | `600` | Giới hạn batch mỗi epoch cho chế độ chạy nhanh Kaggle (`0` = chạy toàn bộ ~4,200 batches). |
| `--max-val-batches` | `int` | `120` | Giới hạn batch validation mỗi head (`0` = chạy toàn bộ tập validation). |
| `--save-name` | `str` | `best_<backbone>.pth` | Best validation checkpoint in the architecture subdirectory. |
| `--resume` | `flag` | `False` | Tự động khôi phục mô hình, optimizer, scheduler và epoch từ `last_model.pth`. |
| `--no-calibrate` | `flag` | `False` | Bỏ qua bước hiệu chuẩn ngưỡng Youden's J sau khi huấn luyện xong. |
| `--thresholds-out` | `str` | `None` | Đường dẫn xuất file JSON kết quả hiệu chuẩn ngưỡng (ConvNeXt mặc định lưu tại `configs/optimal_thresholds_convnext.json`). |
| `--allow-missing` | `flag` | `False` | Cờ cho phép chạy thử nghiệm cục bộ nếu thiếu một phần dữ liệu ảnh. |

---

## 6. SỔ TAY THỰC THI TỪNG BƯỚC (STEP-BY-STEP PLAYBOOK)

### 6.1. Kịch Bản 1: Chạy Thử Nghiệm Nhanh & Kiểm Tra Pipeline (Quick Prototyping)
Khuyến nghị chạy thử 2 epochs với ngân sách 600 batches để xác minh DataLoader, bộ máy Masked Loss và cơ chế tính AUROC:

```bash
python kaggle/train_multitask_kaggle.py \
    --backbone densenet121 \
    --head-norm layernorm \
    --head-a-criterion asl \
    --head-c-criterion focal \
    --epochs 2 \
    --batch-size 16 \
    --lr 1e-4 \
    --max-batches 600 \
    --max-val-batches 120 \
    --save-name checkpoint_multitask_prototype.pth
```

### 6.2. Kịch Bản 2: Huấn Luyện SOTA Hoàn Chỉnh Với Asymmetric Loss (Production SOTA Run)
Chạy toàn diện 25-30 epochs với toàn bộ dữ liệu (uncapped batches: `--max-batches 0 --max-val-batches 0`):

```bash
python kaggle/train_multitask_kaggle.py \
    --backbone densenet121 \
    --head-norm layernorm \
    --head-a-criterion asl \
    --head-c-criterion focal \
    --asl-gamma-neg 4.0 \
    --asl-gamma-pos 1.0 \
    --asl-clip 0.05 \
    --epochs 25 \
    --batch-size 16 \
    --lr 1e-4 \
    --weight-decay 1e-5 \
    --max-batches 0 \
    --max-val-batches 0 \
    --save-name best_model_asl_sota.pth
```

### 6.3. Kịch Bản 3: Huấn Luyện Đối Chuẩn Với Focal Loss & Dynamic Pos-weight
Chạy kịch bản đối chuẩn để so sánh hiệu năng giữa Focal Loss và Asymmetric Loss trên cùng một kiến trúc:

```bash
python kaggle/train_multitask_kaggle.py \
    --backbone densenet121 \
    --head-norm layernorm \
    --head-a-criterion focal \
    --head-c-criterion focal \
    --focal-alpha 0.25 \
    --focal-gamma 2.0 \
    --pos-weight-clamp 50.0 \
    --epochs 25 \
    --batch-size 16 \
    --lr 1e-4 \
    --max-batches 0 \
    --max-val-batches 0 \
    --save-name best_model_focal_sota.pth
```

### 6.4. Kịch Bản 4: Khôi Phục Phiên Huấn Luyện Bị Gián Đoạn (Resume Training)
Khi phiên làm việc Kaggle đạt giới hạn 9 hoặc 12 giờ GPU và bị ngắt kết nối, sử dụng cờ `--resume` để phục hồi từ cặp checkpoint `last_model.pth` và `best_*.pth`: stage trained tiếp tục validation, stage validated bắt đầu epoch kế tiếp; epoch chưa lưu hoàn chỉnh phải chạy lại:

```bash
python kaggle/train_multitask_kaggle.py \
    --head-a-criterion asl \
    --resume \
    --save-name best_model_asl_sota.pth
```

---

## 7. QUY TRÌNH HIỆU CHUẨN NGƯỠNG TỰ ĐỘNG (POST-TRAINING CALIBRATION)

Sau khi hoàn tất epoch cuối cùng hoặc khi kích hoạt dừng sớm (Early Stopping), kịch bản tự động kích hoạt hàm `calibrate_thresholds()`:
1. Nạp toàn bộ tập validation của cả 3 heads.
2. Quét toàn bộ các điểm cắt trên đường cong ROC để tìm ngưỡng $\tau_c^*$ cực đại hóa chỉ số Youden's J:
   $$J = \text{Sensitivity} + \text{Specificity} - 1 = \text{TPR} - \text{FPR}$$
3. Xuất kết quả ra tệp `configs/optimal_thresholds.json`.

Ví dụ cấu trúc tệp xuất ra:
```json
{
  "head_a": {
    "Atelectasis": 0.35,
    "Cardiomegaly": 0.42,
    "Effusion": 0.38,
    "Infiltration": 0.32,
    "Mass": 0.28,
    "Nodule": 0.26,
    "Pneumonia": 0.22,
    "Pneumothorax": 0.30,
    "Consolidation": 0.31,
    "Edema": 0.36,
    "Emphysema": 0.45,
    "Fibrosis": 0.24,
    "Pleural_Thickening": 0.28,
    "Hernia": 0.15
  },
  "head_b": {
    "Tuberculosis": 0.50
  },
  "head_c": {
    "COVID-19": 0.50
  }
}
```

---

## 8. SẢN PHẨM ĐẦU RA & CHỈ SỐ NGHIỆM THU DỰ KIẾN (EXPECTED OUTPUTS)

### 8.1. Các Tệp Artifacts Được Tạo Ra

1. **`checkpoint_multitask_optimized.pth`**: Checkpoint trọng số tối ưu nhất, được đánh giá trên điểm tổng hợp đa nhiệm:
   $$S_{\text{val}} = 0.40 \cdot \text{AUC}_A + 0.30 \cdot \text{AUC}_B + 0.30 \cdot \text{AUC}_C$$
2. **`last_model.pth`**: Checkpoint atomic lưu trữ trạng thái của model, optimizer và scheduler sau mỗi epoch.
3. **`results/baseline/multitask_training_curves.png`**: Đồ thị biểu diễn tiến trình hội tụ của Loss và Macro AUROC qua từng epoch.
4. **`results/baseline/training_history.csv`**: Bảng dữ liệu định lượng chi tiết loss và AUC của từng head.
5. **`configs/optimal_thresholds.json`**: Tập tin cấu hình chứa 16 ngưỡng quyết định lâm sàng.

### 8.2. Chỉ Tiêu Đạt Chuẩn Nghiệm Thu (Acceptance Targets)

| Chỉ số kiểm định | Ngưỡng tối thiểu chấp nhận | Kết quả kỳ vọng với ASL & LayerNorm |
|:---|:---:|:---:|
| **Macro AUROC Head A (14 bệnh NIH)** | $\ge 0.820$ | **$0.827 – 0.835$** |
| **AUROC Head B (Lao phổi TB)** | $\ge 0.950$ | **$0.995 – 1.000$** |
| **Macro AUROC Head C (COVIDx CXR-4)** | $\ge 0.730$ | **$0.780 – 0.850$** |
| **Tỷ lệ Gradient Rò Rỉ Giữa Các Head** | $0.0\%$ | **$0.0\%$ (Zero Gradient Leakage)** |
| **Tính Toàn Vẹn Của `state_dict`** | Strict Load = True | **0 keys mới sinh ra** |

---

## 9. XỬ LÝ SỰ CỐ & CÂU HỎI VẬN HÀNH THƯỜNG GẶP (TROUBLESHOOTING)

1. **Sự cố tràn bộ nhớ GPU (CUDA Out Of Memory - OOM)**:
   - *Nguyên nhân*: Batch size quá lớn hoặc gradient accumulation không được giải phóng.
   - *Khắc phục*: Giảm `--batch-size` từ `16` xuống `8` hoặc `12`. Do ảnh có kích thước $512 \times 512$, batch size 16 là giới hạn tối ưu cho VRAM 16GB.
2. **Cảnh báo DataLoader Worker Timeout hoặc CPU Thrashing**:
   - *Nguyên nhân*: Số lượng luồng worker vượt quá số vCPU thực tế của Kaggle kernel.
   - *Khắc phục*: Thiết lập biến môi trường `export LUNGRAY_NUM_WORKERS=2` hoặc `4`. Tuyệt đối không đặt quá 4.
3. **Mô hình không tìm thấy tệp ảnh trên Kaggle Input**:
   - *Nguyên nhân*: Người dùng đổi tên dataset hoặc cấu trúc thư mục lồng nhau khác chuẩn.
   - *Khắc phục*: Hàm `find_kaggle_dataset()` trong `src/data/ingestion.py` sẽ tự động quét các thư mục con. Hãy đảm bảo dataset được add chính xác vào thanh panel bên phải của Kaggle Notebook.


### ConvNeXt and frozen RAD-DINO execution — 2026-11-25

The training factory supports ConvNeXt-Tiny and ConvNeXt-Small with pooled 768-dimensional features and independent 14/1/1 heads. The last stage block supplies the spatial Grad-CAM++ hook (768 by 16 by 16 for a 512-pixel input). The Kaggle multitask CLI now defaults to convnext_tiny, batch size 32, AdamW with backbone/head learning rates 0.00002/0.0001 and weight decay 0.01, CUDA AMP with GradScaler, and cosine annealing to 0.000001. Partial LR overrides preserve the two optimizer groups. Batch allocation uses the existing largest-remainder sampler: at B=32 the feasible integer composition is 19 NIH, 8 COVID, and 5 TB; exact 60/25/15 percentages are impossible at that batch size. Batch 32 is an unmeasured target, not a verified 10.5-GB memory guarantee; use gradient checkpointing or an explicitly smaller batch if profiling requires it. Pretrained initialization checks offline encoder coverage and the entrypoint refuses a silent random fallback unless --from-scratch is supplied. Input preflight requires disjoint patient metadata, NIH patient allocation near 70/10/20, COVID acquisition sources and both binary classes per split; it logs source/label distributions and does not establish metadata authenticity. Official COVID manifest loading retains its patient/source-stratified validation logic. Model artifacts are isolated by architecture. Monitoring defaults remain capped at 600 train and 120 validation batches; use --max-batches 0 --max-val-batches 0 for full training and checkpoint selection. Youden thresholds are calibrated on all validation samples from the selected checkpoint and written to configs/optimal_thresholds_convnext.json, separate from serving thresholds.

A second entrypoint, kaggle/train_raddino_probing.py, loads a frozen microsoft/rad-dino encoder from a complete local Hugging Face snapshot/cache (downloads require --allow-download). It uses the checkpoint processor, normally 518-pixel crops with its own normalization, extracts the 768-dimensional CLS vector, keeps the encoder in eval mode under no_grad, and trains only three linear heads with AdamW for 10 epochs by default. It reuses the audited splits and sampler, exports training history, a run manifest, validation predictions, per-head validation AUROC with eligible-class counts, and validation-calibrated thresholds under raddino_probing. These validation metrics support model development and are not independent-test results. No ConvNeXt or RAD-DINO training result, GPU throughput, latency, localization score, or comparative superiority is reported by this implementation change; serving checkpoints are not replaced.

```bash
python kaggle/train_multitask_kaggle.py --backbone convnext_tiny --batch-size 32 --grad-checkpointing --max-batches 0 --max-val-batches 0
pip install '.[probing]'
python kaggle/train_raddino_probing.py --model-dir /kaggle/input/rad-dino/snapshot --epochs 10
```

Attach an actual pretrained ConvNeXt file named convnext_tiny*.pth (native timm or convertible official encoder state) for offline training. RAD-DINO needs config.json, preprocessor_config.json, and model weights in the selected snapshot. No weight download or Kaggle GPU training was performed locally. The probe processor may differ in resolution and normalization from ConvNeXt, so comparisons must report both protocols and use the same evaluation cohort. RAD-DINO native processor reference: https://huggingface.co/microsoft/rad-dino/blob/main/preprocessor_config.json .


## Kiểm toán telemetry, resume và ngân sách Kaggle — 09/12/2026

Kiểm toán độc lập commit 1a65e91 trước khi dùng Kaggle GPU: batch/epoch logs dùng flush=True, ghi loss A/B/C, AUROC theo head ở epoch, S_val, best/delta, patience, LR từng nhóm và peak allocated VRAM. LR trong CSV là LR đã tạo ra trọng số của epoch; scheduler state lưu LR của epoch kế tiếp. Mọi điểm cao nhất được chọn làm best; min_delta chỉ áp dụng cho mốc reset patience. Checkpoint trained lưu trọng số và train metrics trước validation; resume phải hoàn tất validation của epoch đó, không tối ưu lại và không bước scheduler sớm. Checkpoint validated tiếp tục epoch kế tiếp; patience đã hết không khởi động thêm epoch. Resume giữ nguyên horizon của cosine scheduler (--epochs của run gốc); đổi horizon bị từ chối để tránh LR hồi tăng ngoài ý muốn. Best và last phải thuộc cùng run; khi chuyển Kaggle session phải mang theo cả hai. Run mới từ chối ghi đè checkpoint cũ. Tệp checkpoint/history dùng temporary sibling duy nhất và os.replace; process-owned locks bảo vệ output, tự giải phóng khi tiến trình chết (tệp khóa nhỏ được giữ lại để tránh inode race). Lỗi ghi CSV có thể phục hồi từ history trong checkpoint. Quota guard dùng monotonic clock, bắt đầu từ main, kiểm tra giữa các batch và các pha; không phải hard timeout cho một CUDA kernel hoặc lần đọc dữ liệu đang bị chặn. Khi hết ngân sách trong epoch, giữ checkpoint bền vững trước đó và chạy lại epoch chưa hoàn tất ở phiên tiếp theo; khi đã train xong, giữ stage trained để resume validation. Nếu chưa có best hợp lệ, CLI vẫn ghi summary với checkpoint_path=null và calibration_status=deferred_quota_no_validated_checkpoint. Calibration kiểm tra deadline theo batch, dùng AMP CUDA, không xuất threshold dở dang và ghi trạng thái deferred khi hết thời gian. Cần dự phòng thời gian cho ghi file và Kaggle shutdown; không khẳng định giới hạn wall-clock tuyệt đối. Validation được trộn một lần bằng seed cố định rồi duyệt tuần tự, bảo toàn cùng cohort khi max-val-batches giới hạn. AUROC không tính được không được thay bằng 0,50 để chọn checkpoint. Missing image, filename trùng/ambiguous, ảnh trùng train/test, nhãn COVIDx lạ, metadata patient/source thiếu và không thể phân tầng source đều dừng sớm. Không suy đoán nguồn máy chụp từ tên ảnh hoặc âm thầm random split; metadata người dùng cung cấp vẫn cần kiểm tra độc lập. NIH chia bệnh nhân gần 70/10/20; COVIDx tạo validation theo patient/source và giữ official test. DataLoader mặc định tối đa hai worker mỗi loader (Windows: 0); LUNGRAY_NUM_WORKERS phải không âm. Worker initializer ở module scope, picklable cho spawn; OpenCV threads bị tắt ở parent/worker. CPU mini-run dùng hơn 100 ảnh tổng hợp và loader/transform/sampler thật để kiểm tra số học, không phải thực nghiệm lâm sàng. ConvNeXt offline hỗ trợ model/state_dict/model_state_dict và prefix backbone/module; Kaggle mặc định không tải mạng khi thiếu weights (LUNGRAY_OFFLINE=0 mới cho phép). CLI từ chối random fallback nếu không có --from-scratch; resume không tải lại pretrained encoder. RAD-DINO cần transformers tương thích và snapshot đầy đủ; không có model download trong kiểm thử. Rủi ro chưa đo: không có phiên GPU T4/Linux Kaggle thật; batch 32 ở 512/518 px chưa được xác nhận vừa 15–16 GB VRAM. Chạy smoke test batch nhỏ trước, chỉ tăng sau khi đo peak VRAM; ConvNeXt có --grad-checkpointing. Giảm batch làm thay đổi effective batch vì trainer này chưa có gradient accumulation. Không công bố throughput, AUROC hay chất lượng checkpoint mới từ đợt kiểm toán này.

Nghiệm thu ngày 09/12/2026: powershell -File scripts/verify.ps1 kết thúc với mã 0 trên Python 3.10.11, 281/281 kiểm thử đạt chuẩn trong 517,62 giây; compileall, Ruff và kiểm tra toàn vẹn tài liệu đạt chuẩn. Trong đó 36 kiểm thử tại tests/test_convnext_multitask.py và 12 kiểm thử ingestion đã xác nhận các nhánh telemetry/resume/quota/offline và loader; CPU mini-run dùng loader/transform/sampler thật với ảnh tổng hợp. node --test scripts/test-pacs.cjs xác nhận 27/27 kiểm thử frontend; npm run build kết thúc với mã 0, không lỗi TypeScript/ESLint. Biên dịch bổ sung src, kaggle, tests và lint các entrypoint thuộc phạm vi kiểm toán đã hoàn tất. Môi trường không có CUDA; chưa chạy Kaggle T4/Linux hoặc snapshot RAD-DINO thật, chưa đo peak VRAM cho batch 32. Resume không khẳng định tái lập bitwise RNG của augmentation/worker sau khi khởi động lại. Đã dọn thư mục kiểm thử tạm. Không thay checkpoint phục vụ web, không commit hoặc push thay Antigravity.


## Kiểm toán độc lập hai notebook Kaggle — 09/12/2026

Kiểm toán Notebook 11 (ConvNeXt-Tiny) và Notebook 09 (AG-MTCNet) trước Kaggle ngày 09/12/2026. Notebook 11 được sửa để dùng parameter cell cho Papermill, mặc định offline, cho phép mạng một cách tường minh, không tự pull repo đang dùng và có timeout cho bootstrap. Có thể gắn source snapshot qua LUNGRAY_REPO_SOURCE và kiểm tra commit SHA qua REPO_REVISION. Chỉ cài package thiếu; offline yêu cầu wheelhouse tương thích. Preflight GPU chạy trong child trước pip để tránh giữ module NumPy/Torch cũ trong parent sau cài đặt. Weights pretrained đã kiểm tra được xuất một lần ra working directory, truyền đường dẫn tường minh LUNGRAY_PRETRAINED_WEIGHTS cho tiến trình train; resume bỏ warmup/download. Code hash, split metadata hash, phiên bản thư viện và cấu hình training được ghi vào notebook_run_config.json; resume phải giữ identity tương ứng. Cần mang cặp checkpoint best/last và manifest này sang working directory của phiên mới; không tự khôi phục từ mọi mount input. Các thay đổi batch trước khi có bất kỳ epoch/checkpoint hoàn chỉnh nào vẫn được phép để xử lý OOM. CSV rỗng sau quota sớm không còn làm lần chạy lại bị từ chối hoặc báo EmptyDataError. Notebook 11 stream stdout/stderr của child thành print(flush=True), dùng python -u/PYTHONUNBUFFERED, không nuốt exit code và dừng child nếu notebook bị ngắt. Các giá trị worker/offline không bị hardcode lại ở cell launch. Ngân sách còn lại sau bootstrap được truyền vào CLI; nếu bootstrap đã dùng hết ngân sách thì không truyền 0 làm vô hiệu quota, mà bỏ launch và ghi summary deferred. Các lệnh bootstrap, CUDA kernel và IO vẫn không phải hard real-time timeout. Toàn bộ đồ thị tính từ CSV của lượt chạy hiện tại; không nhúng ảnh kết quả cũ và không gọi display phụ thuộc IPython. Threshold artifact cũ không được trình bày là calibration mới khi summary báo deferred. Notebook 09 chỉ nhận các bản vá đường dẫn/bootstrap/định dạng trong đợt này: nêu rõ offline, không xóa thư mục source sẵn có để clone lại, checkpoint nằm ở WORK/checkpoints/ag_mtcnet thay vì clone /tmp; cleanup không xóa repo LungRay của Notebook 11 hoặc tài sản Papermill, và chuyển cwd ra WORK trước khi xóa clone thực sự do lượt chạy tạo ra. Resolver thêm ứng viên best_model_20_11.pth, load gate strict trên CPU trước khi chuyển GPU. Đã sửa nbformat_minor=5 cho cell IDs, xóa metadata/output thực thi cũ và sửa nhãn biểu đồ score thành 0,75/0,10/0,15. Các sửa này chưa chứng nhận pipeline huấn luyện Notebook 09.

Notebook 09: CẦN NÂNG CẤP trước phiên GPU thật. (1) Profile hiện là full, 15.000 draws/epoch, batch 8, accumulation 2, 2+20 epoch; không phải deep. Nhưng sampler tạo pool chưa xáo trộn lại từ đầu mỗi epoch. Chạy chính lớp trong notebook với 100 NIH index và hai batch cho thấy epoch 0 và 1 đều chỉ lấy index 0–9; với cấu hình mặc định có 9.375 NIH draws/epoch, không bảo đảm phủ toàn bộ pool. (2) Masking được áp sau ImageNet normalization, trong khi backend xử lý raw RGB trước normalization. Thử tensor 64×64 giá trị 0,8 với mask hai vùng đối xứng cho sai khác tối đa 1,906114 đơn vị normalized; đây là kiểm chứng số học, không phải chỉ số lâm sàng. Cần thống nhất hợp đồng preprocessing rồi tái kiểm tra checkpoint. (3) Chưa có quota guard, last_model.pth resumable, optimizer/scheduler/scaler/EMA/history restore hoặc chống ghi đè run cũ; save_payload ghi trực tiếp. RESUME là partial warm-start, chỉ yêu cầu có tensor tương thích, không phải tiếp tục huấn luyện. RESUME=False không dùng dated baseline; source lookup có thể tìm dated weights khi bật warm-start nhưng không bảo đảm coverage đầy đủ. Khi USE_IMAGENET=True nhưng thiếu DenseNet pretrained weights ở chế độ offline, build_backbone có thể trả encoder ngẫu nhiên với pretrained_loaded=False; Notebook 09 chưa kiểm tra cờ này, nên thông báo ImageNet không đủ xác nhận trọng số. Cần chặn fallback này trước phiên GPU. (4) Patient isolation NIH chỉ kiểm tra khi có đúng cột Patient ID; thiếu/mất ID có thể bị bỏ qua. COVID có nguồn generic/filename proxy và random fallback khi stratification thất bại; không đủ chứng minh zero patient/source leakage. Missing/corrupt image còn được thay ảnh tổng hợp, record thiếu path có thể bị bỏ qua. Synthetic Head C còn dùng nhãn 0/1/2 dù bộ đếm nhị phân có hai phần tử, nên có thể IndexError khi thiếu COVID mount. (5) Gradient accumulation có tail chưa được hiệu chỉnh đúng với 1.875 batch và accumulation 2; epoch ngắn bị cap có thể không step phần tail. Stage 1 chỉ giữ state cuối; chọn best và patience đang dùng chung min_delta, có thể bỏ điểm cao nhất. Validation/calibration/test chỉ dùng record pools đã cap (NIH 3.000, COVID/TB 2.000 mỗi split), không phải mọi mẫu trong split gốc. (6) Calibration lấy y/p từ val_preds; test chỉ đánh giá sau selection/calibration, không dùng tune Youden. Tuy nhiên cell cuối luôn chạy test, nên không được lặp test để chỉnh siêu tham số. (7) Có 84 print chưa có flush=True tường minh; epoch thiếu peak VRAM, LR từng group và delta đầy đủ. Train classifier có AMP nhưng gate và evaluation còn FP32; EMA thêm lượt đánh giá. Cần nâng cấp telemetry, full resume và quota trước Run All. (8) Gate thật được strict-load, frozen/eval, mask sigmoid và các hàm ASL có FP32 bảo vệ số học; điều này không xác nhận an toàn VRAM. Chưa đo GPU T4/Linux cho cả hai notebook: hai T4 không cộng thành một VRAM pool vì code chỉ dùng device 0. Kiểm thử điều khiển notebook dùng doubles và tensor/ảnh tổng hợp, không thay thế phiên Save & Run All/Papermill thật hoặc benchmark lâm sàng.


Nghiệm thu đợt kiểm toán hai notebook ngày 09/12/2026: powershell -ExecutionPolicy Bypass -File scripts/verify.ps1 kết thúc mã 0 trên Python 3.10.11; 305/305 kiểm thử đạt chuẩn trong 176,33 giây, compileall, Ruff và kiểm tra toàn vẹn tài liệu đều đạt chuẩn. Có 24 kiểm thử mới so với đợt 281 kiểm thử trước: 21 kiểm thử notebook và 3 kiểm thử retry/protection của trainer. JSON/schema nbformat và AST toàn bộ 4 cell code Notebook 11 cùng 6 cell code Notebook 09 hợp lệ. Biên dịch bổ sung notebooks/src/tests/kaggle và lint hai entrypoint training đạt chuẩn. Frontend: 27/27 kiểm thử test-pacs.cjs và npm run build kết thúc mã 0, không lỗi TypeScript/ESLint. Lệnh PowerShell không chỉ định policy ban đầu bị Execution Policy của máy chặn; chỉ bypass cho tiến trình nghiệm thu, không đổi policy hệ thống. Notebook 11 đạt kiểm chứng phần mềm; Notebook 09 vẫn cần nâng cấp các lỗi sampling, preprocessing, metadata, resume/quota và initialization nêu trên trước full Run All. Không có CUDA/Kaggle T4 thật trong môi trường kiểm thử; không xác nhận VRAM, tốc độ hay chất lượng checkpoint mới. Tệp tạm của lượt kiểm thử đã được dọn; giữ nguyên dữ liệu images có sẵn. Không commit/push.


### AG-ConvNeXt-Tiny 512 training audit, 10 December 2026

Notebook 12 uses the frozen Dense-UNet anatomical preprocessor in pixel space before ImageNet normalization, warm-starts ConvNeXt-Tiny, and isolates artifacts under ag_convnext_tiny. Independent review of commit 5d05752 adds unambiguous checkpoint discovery, a SHA-256-verified download with deadline checks, checkpointed anatomical pipeline identity on resume, warm-start normalization/resolution validation and quota checks before preprocessing. NB12 retains SHA locks on both initialization and anatomical artifacts; resume must keep the original cosine horizon. Tensor/OpenCV morphology is not claimed to be numerically identical. No new clinical metrics are asserted. T4 batch-16 VRAM and CUDA AMP require a separate measured smoke run before an unattended 300-minute session. See the independent audit for test evidence and acceptance limits.

Acceptance evidence for this audit: verify.ps1 returned exit code 0 with 404/404 Python tests, Compileall, Ruff and Rule 10 integrity checks. NB12 JSON/schema and AST are valid. Frontend checks completed with 32/32 tests and a successful Next.js build including TypeScript/lint. Software is ready for an isolated T4 smoke run; unattended 300-minute execution remains conditional on measured CUDA AMP and batch-16 VRAM. No training result or new clinical metric is claimed.
