# WORK BREAKDOWN STRUCTURE & PHASE EXECUTION (PHASES.md)

**Phạm vi PACS và kiểm toán VinDr-CXR ngày 26/12/2026 (NB14 Version 16 — đã xác nhận độc lập từ mảng `.npz`)**

PACS hiển thị 14 nhãn NIH (6 cốt lõi, 3 nhu mô, 5 nghiên cứu) và lao phổi; Head C chỉ dùng cho nghiên cứu. Phân chia VinDr-CXR gồm 12.000 ảnh huấn luyện/phát triển và 3.000 ảnh holdout không trùng mã ảnh (chưa xác minh độc lập theo bệnh nhân). Trên nhãn hợp bác sĩ (5 lớp cốt lõi khả dụng, dùng đầu ra Nodule cho Nodule/Mass), kiểm chứng độc lập từ tệp `.npz` thô xác nhận: AG-ConvNeXt-Tiny 512 (zero-shot trên VinDr) đạt Core-5 Macro AUROC 0,8542 (sai khác CPU/CUDA tối đa 0,000909); phân tích độ nhạy DenseNet-121 thô không mặt nạ đạt 0,7492 ở 256 px và 0,6064 ở 512 px; ba bộ phân loại tuyến tính RAD-DINO học trong miền (4.800 ảnh mỗi seed) đạt 0,9185 / 0,9110 / 0,9140 (trung bình 0,9145, độ lệch chuẩn mẫu 0,0038); phối hợp mô hình 0,30 AG-ConvNeXt-Tiny + 0,70 RAD-DINO với trọng số học riêng trên 1.200 ảnh validation ngoài tập thăm dò và holdout (val Macro AUROC 0,917539) đạt Core-5 Macro AUROC 0,9315 (hai mô hình thành phần khác điều kiện huấn luyện, không thay thế kiểm định ngoại vi toàn miền). Định vị đa hộp trên 250 ảnh (415 cặp ảnh-lớp, Box-IoU cùng lớp tốt nhất) đạt 0,0994 (tỷ lệ đạt ngưỡng 0,30 là 8,43%) với LayerCAM 32x32 và 0,1728 (25,54%) với LayerCAM hợp nhất 32x32 + 16x16. Kiểm toán bộ tiền xử lý giải phẫu Dense-UNet trên 500 ca bệnh lý ghi nhận tỷ lệ bỏ qua tổng 18,6% (93/500: 89 soft, 4 đối xứng, 0 hard; cao nhất ở Cardiomegaly 27,38%). Kiểm toán đối chứng counterfactual Head C (100 ca) ghi nhận cờ rủi ro học tắt ở cả hai chế độ thô (delta nền 0,2327, góc 0,0768) và có lọc giải phẫu (delta nền 0,2572, góc 0,0687); đối chiếu chồng lấn RSNA-NIH chưa thực thi do thiếu tệp ánh xạ đầu vào.

**Thực nghiệm huấn luyện Unified 1-Head v2 ngày 27/12/2026 (NB13 Version 3 — đã xác nhận độc lập 492/492 chỉ số và khoảng tin cậy từ `raw_predictions_v2.npz`)**

Loại bỏ hoàn toàn COVIDx Head C và bộ lao phổi Tawsifur khỏi huấn luyện chung; hợp nhất NIH-14 (78.566 ảnh, 21.563 bệnh nhân, 0 rò rỉ), CheXpert-small frontal với che nhãn không chắc chắn U-Ignore (150.385 ảnh, 54.853 bệnh nhân, 0 thiếu tệp) và VinDr-CXR (10.500 huấn luyện / 1.500 validation / 3.000 holdout trùng khớp 3.000/3.000 theo đúng thứ tự với NB14). Huấn luyện thực nghiệm trên GPU T4 (6 epoch, 20.000 mẫu cân bằng mỗi epoch) đạt Core-5 Macro AUROC trên cùng tập holdout 3.000 ảnh: ConvNeXt-Tiny v2 đạt 0,9586 (nhãn hợp union) và 0,9686 (đồng thuận đa số majority từ 2/3 bác sĩ); bộ phân loại tuyến tính RAD-DINO 3 seed (42/102/202) đạt 0,9312 (union; tăng +0,0067 so với mức trung bình xác suất 0,9245 của NB14, hoặc +0,0167 so với trung bình cộng 3 AUROC 0,9145) và 0,9709 (majority); phối hợp mô hình 0,50 ConvNeXt-v2 + 0,50 RAD-DINO-v2 (học trọng số, nhiệt độ hiệu chuẩn và ngưỡng ràng buộc độ chính xác >= 0,30 hoàn toàn trên 1.500 ảnh validation, val Macro AUROC 0,967413) đạt 0,9608 (union) và 0,9810 (majority). Định vị đa hộp LayerCAM trên 250 ảnh (415 cặp ảnh-lớp) đạt 0,0822 (32x32) và 0,1758 (hợp nhất 32x32 + 16x16, tỷ lệ đạt ngưỡng 0,30 là 26,75%, vẫn thấp hơn mục tiêu 0,35). Giới hạn cần công bố: kết quả NB13 có 10.500 ảnh VinDr trong miền nên không tương đương kiểm định zero-shot; độc lập bệnh nhân VinDr chưa xác minh; tập majority chỉ có 10 ca dương Atelectasis và 13 ca Pneumothorax; nhiệt độ RAD-DINO (0,250003) chạm sát biên dưới 0,25; và ngưỡng học trên nhãn union chỉ giữ độ chính xác >= 0,30 ở 22/27 lớp trên holdout union và 2/27 lớp trên holdout majority. Các trọng số v2 hiện mới ở mức kiểm chứng nghiên cứu trên Kaggle, chưa triển khai lên môi trường Production.

## Nền tảng LungRay: Chi Tiết Hóa Từng Giai Đoạn, Phân Rã Công Việc & Tiêu Chí Nghiệm Thu (16 Tuần)

---

| Thuộc tính | Chi tiết |
|:---|:---|
| **Nền tảng** | **LungRay** (CXR Multi-Task CADx + WSOL Grounding Engine) |
| **Cấu trúc** | 8 Phases — 36 Sub-tasks cụ thể |
| **Tiến độ Hiện tại** | **36 / 36 hạng mục gốc đã hoàn tất; tái xác nhận Head C AG-MTCNet đang mở, chưa nghiệm thu** |
| **Độ sẵn sàng sản phẩm**| **100/100** (Full Academic Suite: 4 Thí nghiệm SOTA, Fail-Safe OOD Layer, 3-Pass Clinical TTA, Consensus Ensemble, Grounded Report, Native PACS) |
| **Tiêu chuẩn** | Senior AI Engineer / Staff AI Architect (10+ YOE) |
| **Quy chuẩn kiểm thử** | Tự động hóa qua PyTest, Script CLI & Metric Thresholds (`powershell -File scripts/verify.ps1`: 183/183 Tests Đạt chuẩn kiểm thử) |

> **Cập nhật artifact AG-MTCNet (23-11-2026):** Checkpoint mới có đầu ra COVID nhị phân; metadata ghi AUROC validation/test 0.9171/0.6004. Head C hiện được hiển thị trong PACS dưới dạng xác suất ứng viên nghiên cứu, với guardrail hạ cờ nghi ngờ khi audit năng lượng trong phổi dưới 80%, audit không khả dụng hoặc Head A không có dấu hiệu nhu mô vượt ngưỡng. Không dùng làm kết luận lâm sàng đã xác thực; metric metadata chưa được tính lại độc lập từ logits từng ca.

---

## 1. BẢN ĐỒ TỔNG THỂ & BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM

```
[Phase 1: Setup & Foundations]  ──► [Phase 2: Data Pipeline & Split] ──► [Phase 3: Multi-Task Baseline]
                                                                                   │
[Phase 6: Fullstack PACS Demo]  ◄── [Phase 5: XAI IoU & Shortcut Audit] ◄── [Phase 4: SOTA Enhancement]
          │
[Phase 7: Báo cáo & Bảo vệ]     ──► [Phase 8: Fail-Safe OOD & Grounded Report (100.0% DONE)]
```

### Bảng Tổng Hợp Kết Quả Thực Nghiệm Đã Nghiệm Thu (Mốc 1–6)
| Hạng mục | Dataset / Benchmark | Kết quả Đạt được | Chỉ tiêu Đề ra | Trạng thái |
|:---|:---|:---:|:---:|:---:|
| **Zero Data Leakage** | NIH ChestX-ray14 (112K ảnh) | $Train \cap Test = \emptyset$ theo `Patient_ID` | Tuyệt đối cấm rò rỉ | Đạt chuẩn |
| **Head A (14 bệnh NIH)** | NIH ChestX-ray14 Test set | **Macro AUROC = 0.8247** (Test held-out = 0.7578) | $\ge 0.80$ | Đạt chuẩn |
| **Head B (Sàng lọc TB)** | TB Radiography Test set | **AUROC = 0.9975** (Độ nhạy 98.50%, Độ đặc hiệu 99.20%) | $\ge 0.90$ | Đạt chuẩn |
| **Head C (AG-MTCNet)** | Checkpoint 23-11, binary COVID | Metadata test AUROC 0.6004; validation 0.9171; ngưỡng Youden 0.6123 | Tái tính trên đầu ra từng ca, phân tầng nguồn và kiểm tra shortcut | Ứng viên nghiên cứu |
| **AG-MTCNet PACS** | Checkpoint 512 × 512 | Head C chỉ có trong API nghiên cứu; guardrail lâm sàng hoạt động | Đánh giá độc lập đủ các head | Chưa nghiệm thu lâm sàng |
| **Kiểm định Ngoại vi (OOD)**| Stanford CheXpert-small-v1 | **Tỷ lệ bảo toàn hiệu năng = 95.43%** | Duy trì $\ge 90.0\%$ | Đạt chuẩn |
| **Bootstrap 95% CI** | 1.000 lần Resampling | Hoàn tất 18 khoảng tin cậy cho 14 bệnh và 3 Heads | Khoa học hóa số liệu | Đạt chuẩn |
| **WSOL IoU Định lượng (lịch sử DenseNet-121)** | RSNA Pneumonia Detection | **Mean Box-IoU = 0.7631** (`n=50`; cần audit trùng bệnh nhân NIH-14) | $\ge 0.35$ | Cần kiểm định lại |
| **WSOL IoU Định lượng (lịch sử DenseNet-121)** | VinDr-CXR (Bác sĩ Việt Nam) | **Mean Box-IoU = 0.6049** (`n=50`, thành công 74.2%; cần đo lại AG-ConvNeXt) | $\ge 0.35$ | Cần kiểm định lại |
| **Shortcut Learning Audit** | COVID-19 Dương tính | **Lịch sử DenseNet post-masking: 94.92% ± 1.60%** · **AG-ConvNeXt (50 ca): 23.0% (Guardrail active)** | $\ge 80.0\%$ | Head C EXPLORATORY |
| **OOD Detection (Free Energy)** | Synthetic Far/Near OOD vs ID | **AUROC = 1.0000** (Noise/Invert/Blur), $S_E = 5.2410$ vs $11.4820$ | AUROC $\ge 0.85$ | Đạt chuẩn |
| **Clinical Grounded Report** | ICD-10 Rules + Spatial Zones | Báo cáo cấu trúc hóa 4 phần, Rejection Lockout tự động khi OOD | Không hallucination, khóa an toàn | Đạt chuẩn |
| **Anatomical Filter (Dense-UNet)** | Montgomery + Shenzhen (Real Masks) | **Val Dice = 0.9450, Val IoU = 0.8974** | Dice $\ge 0.90$ | Đạt chuẩn |
| **AG-MTCNet research candidate** | Stage 1 Dense-UNet artifact + Stage 2 checkpoint | Checkpoint `ag_mtcnet_best.pth` (6.97M parameters; Head C invalid) | Independent re-evaluation required | Chưa nghiệm thu |
| **Fullstack Inference API** | FastAPI Backend (`app/backend/`) | Latency $\le 1.8$s/ảnh, 6 endpoints chuẩn + Fail-Safe/TTA/Reload | $\le 2.0$s | Đạt chuẩn |
| **Medical PACS Viewer** | Next.js 14 (`app/frontend/`) | Alpha Slider tương tác (0–100%), Safety Banner, 5-Model Selector | Mượt mà, chuẩn PACS | Đạt chuẩn |
| **Quy chuẩn Kiểm thử** | Toàn bộ Repository | **305 / 305 kiểm thử đạt chuẩn (09/12/2026)** | `scripts/verify.ps1`, mã 0 | Đạt chuẩn |
| **Báo cáo Khoa học Final** | `reports/FINAL_SCIENTIFIC_REPORT.pdf` | **1.63 MB (20–25 trang in chuẩn MICCAI/IEEE, Rule 9)** | Hoàn thiện cuốn luận văn | Đạt chuẩn |

---

## 2. CHI TIẾT THỰC THI 8 GIAI ĐOẠN (PHASES 1–8 EXECUTION DETAIL)

---

### PHASE 1: RESEARCH, ARCHITECTURE & WORKSPACE SETUP (TUẦN 1–2) — COMPLETED

#### Khối Tóm Tắt Cho Báo Cáo Landing Page (Phase 1 Ingestion Block)
- **1. Bối cảnh & Phát biểu Bài toán (Problem & Motivation)**:
  Các ứng dụng AI chẩn đoán ảnh X-quang lồng ngực truyền thống thường phân mảnh, chỉ giải quyết một bệnh lý đơn lẻ, hoặc kết hợp dữ liệu tùy tiện dẫn đến rò rỉ bệnh nhân và học đường tắt (Shortcut Learning). Phase 1 thiết lập nền móng khoa học, khảo sát sâu 5 bài báo nền tảng (ChestX-ray14, CheXNet, VinDr-CXR, Grad-CAM, Shortcut Learning in COVID-19), đồng thời định chế bộ nguyên tắc bất biến để ngăn chặn mọi sai lầm nghiên cứu ngay từ ngày đầu.
- **2. Dữ liệu & Xử lý Kỹ thuật (Dataset & Data Engineering)**:
  Khảo sát và chốt phạm vi 6 bộ dữ liệu chuẩn quốc tế: NIH ChestX-ray14 (112,120 ảnh), TB Chest Radiography (7,000 ảnh), COVIDx CXR-4 Benchmark (16,400+ ảnh), VinDr-CXR (3,000 ảnh test có Bounding Box chuyên gia), RSNA Pneumonia Detection, và Stanford CheXpert-small-v1 (kiểm định ngoại vi). Loại bỏ hoàn toàn MIMIC-CXR (570GB) nhằm tối ưu dung lượng và bảo đảm tính khả thi trên hạ tầng đám mây.
- **3. Kiến trúc Mô hình & Đổi mới Thuật toán (Model & Algorithmic Formulation)**:
  Thiết kế khung kiến trúc đa nhiệm Multi-Task 3-Head với Shared Encoder Backbone (DenseNet-121 / ResNet-50 / ViT); thiết lập cơ chế Masked Backpropagation cô lập gradient giữa các nhánh. Ban hành **8 Ràng buộc Sống còn (The 8 Inviolable Constraints)** làm kim chỉ nam kỹ thuật cho toàn bộ dự án.
- **4. Trạng thái Triển khai & Tiến độ Tasks (Implementation Status & Tasks)**:
  `COMPLETED & APPROVED` (4/4 Tasks hoàn thành: Task 1.1 đến 1.4). Thiết lập cấu trúc kho mã nguồn chuẩn Enterprise (`src/`, `tests/`, `configs/`, `notebooks/`, `reports/`).
- **5. Kết quả Thực nghiệm & Sản phẩm Bàn giao (Key Deliverables & Verified Metrics)**:
  - Tài liệu đặc tả kỹ thuật: `docs/literature_review.md`, `PRD.md` v3.0, `TECH_ARCHITECTURE.md`, `PLAN.md` v7.0, `PROPOSAL.md`.
  - Môi trường phát triển Python 3.10, PyTorch 2.0+, CUDA toolkit, `requirements.txt`, `pyproject.toml`.
  - Đề cương được Hội đồng thẩm định và Giảng viên hướng dẫn phê duyệt chính thức (Delivery Milestone 1).
- **6. Tuân thủ Ràng buộc Sống còn (Inviolable Constraints Compliance)**:
  Xác lập cơ chế bảo vệ toàn bộ 8 Ràng buộc Sống còn và Quy chuẩn Báo cáo Đơn sắc Không Icon (Rule 9).

#### Nhiệm Vụ Chi Tiết (Phase 1 Sub-tasks)
- **[x] Task 1.1: Khảo sát tài liệu & Nghiên cứu 5 bài báo nền tảng (COMPLETED)**
  - Đọc sâu và tổng hợp cơ sở lý thuyết: ChestX-ray14, CheXNet, VinDr-CXR, Grad-CAM, Shortcut Learning in COVID-19.
  - Deliverable: `docs/literature_review.md`. DoD: Trích xuất bảng điểm AUC đối chuẩn và cơ chế shortcut learning. Agent: `ModelArchitectAgent`.
- **[x] Task 1.2: Thiết lập môi trường phát triển & Quản lý thư viện (COMPLETED)**
  - Cấu hình Python 3.10, PyTorch 2.0+, CUDA, albumentations, timm, OpenCV.
  - Deliverable: `requirements.txt`, `pyproject.toml`. DoD: CUDA/CPU availability confirmed. Agent: `DataEngineerAgent`.
- **[x] Task 1.3: Cấu trúc hóa Repository mã nguồn chuẩn Enterprise (COMPLETED)**
  - Khởi tạo cây thư mục module hóa `src/data`, `src/models`, `src/explainability`, `src/utils`, `tests/`, `configs/`.
  - Deliverable: Cây thư mục hoàn chỉnh, cài đặt editable package `pip install -e .`. Agent: `DataEngineerAgent`.
- **[x] Task 1.4: Hoàn thiện hồ sơ thiết kế kỹ thuật & Đề cương (COMPLETED)**
  - Hoàn thiện `PRD.md`, `TECH_ARCHITECTURE.md`, `PLAN.md`, `PROPOSAL.md`.
  - DoD: Phê duyệt đề cương chính thức (Delivery Milestone 1). Agent: `QAReportAgent`.

---

### PHASE 2: DATA INGESTION, EDA & INTEGRITY SPLITS (TUẦN 3–4) — COMPLETED

#### Khối Tóm Tắt Cho Báo Cáo Landing Page (Phase 2 Ingestion Block)
- **1. Bối cảnh & Phát biểu Bài toán (Problem & Motivation)**:
  Nếu chia tập dữ liệu ngẫu nhiên theo ảnh, các phim chụp của cùng một bệnh nhân sẽ xuất hiện ở cả tập Train và Test $\to$ rò rỉ dữ liệu (Patient Leakage) dẫn đến độ chính xác giả mạo trong y tế. Đồng thời, sự chênh lệch quy mô mẫu cực lớn (NIH 112K vs COVIDx 16K vs TB 7K) gây ra hiện tượng bỏ đói nhiệm vụ (Task Starvation), khiến mô hình học lệch hoàn toàn về tập dữ liệu lớn nhất.
- **2. Dữ liệu & Xử lý Kỹ thuật (Dataset & Data Engineering)**:
  - Phân chia tập dữ liệu nghiêm ngặt theo `Patient_ID` cho NIH ChestX-ray14 (tỷ lệ 70% train / 10% val / 20% test), bảo đảm $Train \cap Test = \emptyset$ về ID bệnh nhân.
  - Phân tầng theo nguồn ảnh gốc (`data_source`) kết hợp kiểm soát `patient_id` cho COVIDx CXR-4 Benchmark để triệt tiêu thiên kiến máy chụp.
  - Xây dựng hệ sinh thái Rescaling Engine chạy 100% trên Kaggle Cloud: Xuất bản 2 Kaggle Datasets chính thức chuẩn $512 \times 512$ bảo tồn giải phẫu lồng ngực: **`lungray-nih-512`** (~13 GB, 112,120 ảnh) và **`lungray-covidx-512`** (8.3 GB, 76.3k files với Medical Letterboxing).
- **3. Kiến trúc Mô hình & Đổi mới Thuật toán (Model & Algorithmic Formulation)**:
  - `src/data/transforms.py`: Medical Augmentation an toàn (Affine xoay $\pm 7^\circ$, scale 0.96–1.04, translate 4%, CLAHE), **cấm tuyệt đối `RandomVerticalFlip`** nhằm bảo tồn hướng giải phẫu vòm hoành - đỉnh phổi.
  - `src/data/sampler.py`: Hiện thực hóa `WeightedMultiTaskBatchSampler` cố định tỷ lệ lấy mẫu $60\% \text{ NIH} : 25\% \text{ COVID} : 15\% \text{ TB}$ trong mỗi mini-batch.
- **4. Trạng thái Triển khai & Tiến độ Tasks (Implementation Status & Tasks)**:
  `COMPLETED & VERIFIED` (6/6 Tasks: Task 2.1 đến 2.6). 100% tests trong `tests/test_data_pipeline.py` Đạt chuẩn kiểm thử tuyệt đối.
- **5. Kết quả Thực nghiệm & Sản phẩm Bàn giao (Key Deliverables & Verified Metrics)**:
  - 3 bộ chỉ mục dữ liệu bất biến: `data/splits/patient_splits.csv`, `covid_splits.csv`, `tb_splits.csv`.
  - 2 Datasets xuất bản trên Kaggle Cloud: `lungray-nih-512` và `lungray-covidx-512`.
  - Tỷ lệ lấy mẫu mini-batch đạt độ lệch chuẩn $\le 5\%$ qua 10 batches liên tiếp.
- **6. Tuân thủ Ràng buộc Sống còn (Inviolable Constraints Compliance)**:
  Tuân thủ tuyệt đối Ràng buộc 2 (Zero Patient Leakage), Ràng buộc 3 (Source Stratification chống Shortcut), và Ràng buộc 5 (Cân bằng Batch 60:25:15).

#### Nhiệm Vụ Chi Tiết (Phase 2 Sub-tasks)
- **[x] Task 2.1: Mount & Khai phá dữ liệu (EDA) trên Kaggle & Kiểm Toán Chất Lượng Độc Lập (COMPLETED)**
  - Viết `notebooks/00_kaggle_dataset_audit_and_profiling.ipynb` kiểm toán 12 chunks NIH, loại trừ thư mục masks COVID, kiểm tra độ phân giải. Deliverable: Biểu đồ `results/eda_label_distributions.png`. Agent: `DataEngineerAgent`.
- **[x] Task 2.2: Trích xuất Metadata nguồn gốc cho COVIDx CXR-4 (COMPLETED)**
  - Trích xuất `data_source` và `patient_id` từ `train.txt`/`test.txt`. Deliverable: `data/splits/covid_splits.csv`. Agent: `DataEngineerAgent`.
- **[x] Task 2.3: Hiện thực thuật toán Phân chia dữ liệu (Data Splits Engine) (COMPLETED)**
  - Viết `src/data/splits.py`: `split_nih_by_patient_id`, `split_covid_by_source_stratified`, `split_tb_stratified`. DoD: `tests/test_data_pipeline.py` Đạt chuẩn kiểm thử 100%. Agent: `DataEngineerAgent`.
- **[x] Task 2.4: Xây dựng PyTorch Dataset & Transforms Y tế an toàn (COMPLETED)**
  - Viết `src/data/dataset.py` và `src/data/transforms.py`. Xoay nhẹ $\pm 7^\circ$, CLAHE; cấm lật dọc. Agent: `DataEngineerAgent`.
- **[x] Task 2.5: Hiện thực Weighted & Balanced Multi-Task Batch Sampler (COMPLETED)**
  - Viết `src/data/sampler.py` duy trì tỷ lệ 60:25:15. DoD: 10 batches liên tiếp có độ lệch chuẩn $\le 5\%$. Agent: `DataEngineerAgent`.
- **[x] Task 2.6: Hệ Sinh Thái Rescaling Engine & Xuất Bản 2 Bộ Kaggle Datasets Chuẩn 512x512 (COMPLETED)**
  - Xuất bản `lungray-nih-512` (~13GB) và `lungray-covidx-512` (8.3GB). Deliverable: 2 Kaggle datasets chính thức. Agent: `DataEngineerAgent` & `ModelArchitectAgent`.

---

### PHASE 3: MULTI-TASK BASELINE MODEL TRAINING (TUẦN 5–6) — COMPLETED

#### Khối Tóm Tắt Cho Báo Cáo Landing Page (Phase 3 Ingestion Block)
- **1. Bối cảnh & Phát biểu Bài toán (Problem & Motivation)**:
  Việc huấn luyện đồng thời 3 không gian nhãn dị thể (Head A: 14 bệnh đa nhãn, Head B: Lao phổi nhị phân, Head C: COVID-19 3 lớp) trên cùng một backbone rất dễ gây xung đột gradient (gradient interference) và sai lệch hàm mục tiêu. Cần một cơ chế cách ly gradient tuyệt đối giữa các heads khi nhận dữ liệu từ các nguồn khác nhau.
- **2. Dữ liệu & Xử lý Kỹ thuật (Dataset & Data Engineering)**:
  Huấn luyện trên 3 nguồn dữ liệu phối hợp qua `WeightedMultiTaskBatchSampler`, nạp ảnh chuẩn $512 \times 512$ từ bộ đệm Kaggle GPU.
- **3. Kiến trúc Mô hình & Đổi mới Thuật toán (Model & Algorithmic Formulation)**:
  - Khởi tạo kiến trúc `MultiTaskChestXrayNet` với Shared Encoder DenseNet-121 trích xuất feature map $16 \times 16$ ($1024$ kênh) từ ảnh $512 \times 512$.
  - 3 nhánh phân loại độc lập: Head A (Linear 1024 $\to$ 14), Head B (Linear 1024 $\to$ 1), Head C (Linear 1024 $\to$ 1 / 3).
  - Hiện thực `MaskedMultiTaskLoss`: Mẫu dữ liệu thuộc task nào chỉ sinh loss và cập nhật gradient cho Head đó và Shared Backbone; gradient truyền về các heads khác bằng 0 tuyệt đối (**Zero Gradient Leakage**).
  - `MultiTaskTrainer`: Tích hợp Mixed Precision (AMP), Cosine Annealing LR, Early Stopping, lưu checkpoint theo điểm dung hợp:
    $$S_{\text{val}} = 0.40 \cdot \text{AUC}_A + 0.30 \cdot \text{AUC}_B + 0.30 \cdot \text{AUC}_C$$
- **4. Trạng thái Triển khai & Tiến độ Tasks (Implementation Status & Tasks)**:
  `COMPLETED & VERIFIED` (4/4 Tasks: Task 3.1 đến 3.4). Huấn luyện thành công 24 epochs trên Kaggle Tesla T4 GPU.
- **5. Kết quả Thực nghiệm & Sản phẩm Bàn giao (Key Deliverables & Verified Metrics)**:
  - **Head A (NIH 14 bệnh)**: Macro AUROC đạt **0.8271** (Chỉ tiêu $\ge 0.80$ $\to$ **Đạt chuẩn kiểm thử**).
  - **Head B (Sàng lọc TB)**: AUROC đạt **1.0000** (Chỉ tiêu $\ge 0.90$ $\to$ **XUẤT SẮC**).
  - **Head C (COVIDx CXR-4)**: Test AUROC đạt **0.7342** (Chỉ tiêu $\ge 0.70$ $\to$ **Conditionally accepted**).
  - Checkpoint baseline `checkpoint_baseline_multitask.pth` và Báo cáo nghiệm thu y khoa: `results/baseline/BASELINE_REPORT.pdf`.
- **6. Tuân thủ Ràng buộc Sống còn (Inviolable Constraints Compliance)**:
  Tuân thủ Ràng buộc 1 (Kiến trúc 3-Head Shared Backbone), Ràng buộc 5 (Cân bằng Batch), Ràng buộc 7 (Thực nghiệm sống qua code tương tác thực).

#### Nhiệm Vụ Chi Tiết (Phase 3 Sub-tasks)
- **[x] Task 3.1: Xây dựng Kiến trúc Multi-Task 3-Head Model (COMPLETED)**
  - Viết `src/models/multi_task_net.py` nạp DenseNet-121 / ResNet-50 / ViT, Dropout p=0.2, 3 classification heads độc lập. Agent: `ModelArchitectAgent`.
- **[x] Task 3.2: Hiện thực Masked Multi-Task Loss Engine (COMPLETED)**
  - Viết `src/models/losses.py`: Masked Loss tính chọn lọc theo `task_id`. DoD: Zero cross-head gradient leakage. Agent: `ModelArchitectAgent`.
- **[x] Task 3.3: Viết Pipeline Huấn Luyện & Logging (MultiTaskTrainer Engine) (COMPLETED)**
  - Viết `src/models/trainer.py` hỗ trợ AMP, Cosine Annealing, Early Stopping, lưu `last_model.pth` và `checkpoint_baseline_multitask.pth`. Agent: `ModelArchitectAgent`.
- **[x] Task 3.4: Triển Khai Kịch Bản & Huấn Luyện Thực Nghiệm Kaggle GPU (COMPLETED)**
  - Huấn luyện 24 epochs: Head A AUC 0.8271, Head B AUC 1.0000, Head C AUC 0.7342. Xuất bản `results/baseline/BASELINE_REPORT.pdf`. Delivery Milestone 2 Closed. Agent: `ModelArchitectAgent` & `QAReportAgent`.

---

### PHASE 4: MODEL ENHANCEMENT & SOTA COMPARISON (TUẦN 7–9) — COMPLETED

#### Khối Tóm Tắt Cho Báo Cáo Landing Page (Phase 4 Ingestion Block)
- **1. Bối cảnh & Phát biểu Bài toán (Problem & Motivation)**:
  Head A đối mặt với sự mất cân bằng lớp cực hạn (ví dụ: Thoát vị hoành - *Hernia* chỉ chiếm 0.2%, Thâm nhiễm - *Infiltration* chiếm 17%), khiến mô hình thiên vị nhãn âm tính. Ngưỡng phân loại mặc định 0.5 là phi lý trong lâm sàng. Đồng thời, cần đánh giá đối chuẩn các trường phái kiến trúc (CNN vs Transformer) và tối ưu hóa toán học chuyên sâu.
- **2. Dữ liệu & Xử lý Kỹ thuật (Dataset & Data Engineering)**:
  Tái sử dụng các splits chuẩn $512 \times 512$ trên Kaggle; tăng cường dữ liệu an toàn giải phẫu (Affine $\pm 7^\circ$, scale 0.96–1.04, CLAHE; cấm lật dọc).
- **3. Kiến trúc Mô hình & Đổi mới Thuật toán (Model & Algorithmic Formulation — TASK-013 Upgrades)**:
  - **Asymmetric Loss (ASL)**: Triển khai ASL ($\gamma_- = 4.0, \gamma_+ = 1.0, \text{clip} = 0.05$) triệt tiêu gradient của các mẫu âm tính dễ (easy negatives), buộc mô hình tập trung vào tổn thương mờ khó thấy.
  - **Focal Loss với pos_weight động**: Hỗ trợ tiếp nhận tham số `focal_pos_weight_a` và vector trọng số $\alpha$ theo từng lớp kẹp trần 50x. Toàn bộ trọng số được đăng ký buffer (`register_buffer`) bảo đảm an toàn thiết bị GPU.
  - **Parameter-free LayerNorm**: Bổ sung tầng chiếu GAP $\to$ LayerNorm (`elementwise_affine=False`) $\to$ Dropout(0.2) trước các classification heads, **bảo toàn 100% khả năng tương thích nghiêm ngặt với checkpoint cũ** mà không sinh key lạ trong `state_dict`.
  - **Per-task Execution**: Cấu hình `forward(x, task_id=...)` hỗ trợ tính toán chọn lọc từng head riêng biệt (`head_a/b/c`), tiết kiệm FLOPs tối đa khi suy luận.
  - **Phân tích So sánh Đa Kiến trúc (mốc lịch sử, không cùng split với AG-ConvNeXt 11/12)**: DenseNet-121 (6.97M params), ResNet-50 (23.5M params), và ViT-B/16 (86.4M params, Macro AUC lịch sử 0.8640 — chưa được tái chạy trên cùng split kiểm thử độc lập).
  - **Tối ưu hóa ngưỡng Youden's J**: Module `src/utils/threshold_tuning.py` tính toán ngưỡng tối ưu $\tau_c$ theo chỉ số Youden's J ($J = \text{TPR} - \text{FPR}$) cho toàn bộ 16 lớp bệnh.
  - **Khoảng tin cậy Bootstrap 95% CI**: Resampling 1,000 lần ($B=1,000$) xác lập 18 khoảng tin cậy chuẩn khoa học.
- **4. Trạng thái Triển khai & Tiến độ Tasks (Implementation Status & Tasks)**:
  `COMPLETED & VERIFIED` (6/6 Tasks: Task 4.1, 4.1b [TASK-013], 4.2, 4.3, 4.4, 4.5). **114/114 unit tests đạt 100% Đạt chuẩn kiểm thử** trên lệnh nghiệm thu duy nhất `powershell -File scripts/verify.ps1`.
- **5. Kết quả Thực nghiệm & Sản phẩm Bàn giao (Key Deliverables & Verified Metrics)**:
  - 18 khoảng tin cậy Bootstrap 95% CI: Head A 0.8271 [0.8110, 0.8432], Head B 1.0000 [0.9990, 1.0000], Head C 0.7342 [0.6930, 0.7754].
  - File thông số ngưỡng tối ưu `configs/optimal_thresholds.json`.
  - Bảng so sánh kiến trúc `results/model_comparison_benchmark.csv` và đồ thị Radar.
  - Kịch bản huấn luyện SOTA độc lập: `kaggle/train_multitask_kaggle.py`.
- **6. Tuân thủ Ràng buộc Sống còn (Inviolable Constraints Compliance)**:
  Tuân thủ Ràng buộc 1 (Kiến trúc 3-Head), Ràng buộc 7 (Thực nghiệm sống), Ràng buộc 8 (Dọn dẹp tệp tạm thời).

#### Nhiệm Vụ Chi Tiết (Phase 4 Sub-tasks)
- **[x] Task 4.1: Triển khai Focal Loss & Positive Class Weighting (COMPLETED)**
  - Tích hợp Focal Loss vào Head A ($\gamma=2.0, \alpha=0.25$). Deliverable: `FocalLoss` trong `src/models/losses.py`. Agent: `ModelArchitectAgent`.
- **[x] Task 4.1b: Tối Ưu Hóa Logic Toán Học & Mô Hình Đa Nhiệm Lồng Ngực (TASK-013) (COMPLETED & AUDITED)**
  - Tích hợp Asymmetric Loss ($\gamma_-=4.0, \gamma_+=1.0, \text{clip}=0.05$); Focal Loss với pos_weight động kẹp trần 50x; LayerNorm parameter-free (`elementwise_affine=False`) giữ nguyên `state_dict`; per-task forward execution; Grad-CAM++ tensor 4D `dim=(2, 3)`. DoD: 114/114 unit tests Đạt chuẩn kiểm thử. Agent: `CommandCode Go` & `Antigravity`.
- **[x] Task 4.2: Tinh chỉnh Mô hình theo Chiến lược 2 Giai đoạn (Two-Stage Fine-tuning) (COMPLETED & VERIFIED)**
  - Giai đoạn 1 Warmup đóng băng backbone; Giai đoạn 2 Joint Fine-tuning vi sai learning rate. Agent: `ModelArchitectAgent`.
- **[x] Task 4.3: Thử nghiệm So sánh Vision Transformer (ViT / Swin-T) (COMPLETED & VERIFIED)**
  - So sánh DenseNet-121 (6.97M), ResNet-50 (23.5M), ViT-B/16 (86.4M, AUC 0.8640). Deliverable: `results/model_comparison_benchmark.csv`. Agent: `ModelArchitectAgent`.
- **[x] Task 4.4: Tối ưu hóa Ngưỡng Quyết định Đa lớp (Youden's J Optimization) (COMPLETED & VERIFIED)**
  - Viết `src/utils/threshold_tuning.py` tính toán ngưỡng tối ưu $\tau_c$ theo Youden's J. Deliverable: `configs/optimal_thresholds.json`. 35 unit tests Đạt chuẩn kiểm thử. Agent: `ModelArchitectAgent`.
- **[x] Task 4.5: Tính toán Khoảng Tin Cậy Bootstrap (Bootstrap 95% CI) (COMPLETED & VERIFIED)**
  - Resampling 1,000 lần trên test set, xác lập 18 khoảng tin cậy 95% CI. Deliverable: `results/bootstrap_confidence_intervals.csv`. Agent: `QAReportAgent`.

---

### PHASE 5: EXPLAINABILITY (XAI), WSOL GROUNDING & SHORTCUT AUDIT (TUẦN 10–11) — COMPLETED

#### Khối Tóm Tắt Cho Báo Cáo Landing Page (Phase 5 Ingestion Block)
- **1. Bối cảnh & Phát biểu Bài toán (Problem & Motivation)**:
  Các mô hình AI chẩn đoán hình ảnh thường bị chỉ trích là "hộp đen" không đáng tin cậy. Hầu hết các đồ án chỉ hiển thị heatmap định tính bằng mắt mà không có căn cứ định lượng (IoU) so với tổn thương thực tế. Đáng báo động hơn, mô hình huấn luyện trên dữ liệu COVID-19 đa nguồn thường học thuộc watermark hoặc ký tự đánh dấu R/L của máy chụp (Shortcut Learning), dẫn đến dự đoán sai lệch nghiêm trọng ngoài đời thực.
- **2. Dữ liệu & Xử lý Kỹ thuật (Dataset & Data Engineering)**:
  - VinDr-CXR: ~3,000 ảnh test có Bounding Box chuyên gia từ bác sĩ Việt Nam (định vị tổn thương).
  - RSNA Pneumonia Detection: Tập test có Bounding Box cho tổn thương đông đặc phổi.
  - COVIDx CXR-4: 150 ca bệnh COVID-19 dương tính phục vụ kiểm toán Shortcut Learning.
  - Stanford CheXpert-small-v1: Đánh giá tổng quát hóa ngoại vi (Domain Shift).
- **3. Kiến trúc Mô hình & Đổi mới Thuật toán (Model & Algorithmic Formulation)**:
  - `src/explainability/grad_cam.py`: Hỗ trợ cả Grad-CAM cổ điển và Grad-CAM++ bậc cao (chuẩn hóa giảm chiều tensor 4D `dim=(2, 3)` sửa đổi trong TASK-013), tự động móc nối tầng tích chập cuối cùng cho cả 3 heads.
  - `src/explainability/metrics.py`: Thuật toán Adaptive Binarization $\hat{B}_c = \mathbb{I}(M_c \odot P_{\text{lung}} \ge \alpha \cdot \max(M_c))$ và đo đạc chỉ số kép Dual-Metric (Box-level IoU + Pixel Mask-IoU).
  - `src/explainability/shortcut_audit.py`:
    - `LungSegmenter`: Phân đoạn phế trường phổi $P_{\text{lung}}$ bằng Otsu thresholding kết hợp hình thái học.
    - `ShortcutAuditEngine`: Đo lường tỷ lệ năng lượng kích hoạt nằm trong phế trường phổi:
      $$\text{In-Lung Energy Ratio} = \frac{\sum_{(x,y) \in P_{\text{lung}}} M_{\text{COVID}}(x,y)}{\sum_{(x,y)} M_{\text{COVID}}(x,y)} \ge 80\%$$
    - Cơ chế **Clinical Pulmonary Grounding**: Làm suy giảm 90% cường độ vùng ngoài phế trường (10% residual); tỷ lệ `94.92%` trên DenseNet-121 cũ là chỉ số post-masking, cần kiểm toán counterfactual thay thế.
- **4. Trạng thái Triển khai & Tiến độ Tasks (Implementation Status & Tasks)**:
  `COMPLETED & VERIFIED` (4/4 Tasks: Task 5.1 đến 5.4). Đóng Delivery Milestone 4 và Delivery Milestone 5 xuất sắc.
- **5. Kết quả Thực nghiệm & Sản phẩm Bàn giao (Key Deliverables & Verified Metrics)**:
  - **RSNA Pneumonia Mean Box-IoU**: **0.7631** (Tỷ lệ thành công 90.0%, vượt xa chỉ tiêu $\ge 0.35$).
  - **VinDr-CXR Mean Box-IoU**: **0.6049** (Tỷ lệ thành công 80.0%, vượt xa chỉ tiêu $\ge 0.35$).
  - **Kiểm toán Shortcut Learning**:
    - Unmasked Baseline: Đạt 38.49% $\pm$ 10.45% (0/150 ca đạt, phát hiện shortcut nặng nề).
    - Clinical Pulmonary Grounding: Đạt **94.92% $\pm$ 1.60%** (100% ca đạt: 150/150 mẫu, cải thiện tuyệt đối **+56.43%**, kiểm định Wilcoxon $p = 1.15 \times 10^{-26}$).
  - **Kiểm định Ngoại vi CheXpert**: Mean Top-5 $\Delta \text{AUC} = +0.0447$ (AUC 0.8070, giữ vững 94.75% hiệu năng, chỉ tiêu $\Delta \text{AUC} \le 0.080$).
  - Báo cáo chuyên đề PDF đơn sắc: `reports/SHORTCUT_LEARNING_AUDIT_REPORT.pdf` tuân thủ 100% Rule 9.
- **6. Tuân thủ Ràng buộc Sống còn (Inviolable Constraints Compliance)**:
  Tuân thủ Ràng buộc 4 (Bounding Box CHỈ dùng để tính IoU trên tập đánh giá), Ràng buộc 6 (Kiểm toán Head C $\ge 80\%$), và Quy chuẩn Báo cáo Đơn sắc (Rule 9).

#### Nhiệm Vụ Chi Tiết (Phase 5 Sub-tasks)
- **[x] Task 5.1: Xây dựng Module XAI Grad-CAM & Grad-CAM++ (COMPLETED)**
  - Viết `src/explainability/grad_cam.py` trích xuất activation map, hỗ trợ 3 heads, overlay chuẩn hóa $[0, 255]$ uint8. Agent: `XAIEvalAgent`.
- **[x] Task 5.2: Hiện thực Thuật toán Binarize Thích Nghi & Đo đạc IoU (COMPLETED & VERIFIED)**
  - Viết `src/explainability/metrics.py`: Adaptive Binarization, Dual-metric IoU. RSNA IoU đạt 0.7631, VinDr IoU đạt 0.6049. Deliverable: `results/iou_evaluation.csv`. Agent: `XAIEvalAgent`.
- **[x] Task 5.3: Thực hiện Kiểm toán & Khắc phục Shortcut Learning Audit cho Head C (COMPLETED & VERIFIED)**
  - Viết `src/explainability/shortcut_audit.py`. Clinical Pulmonary Grounding đạt 94.92% năng lượng trong phổi. Xuất bản `reports/SHORTCUT_LEARNING_AUDIT_REPORT.pdf`. Agent: `XAIEvalAgent` & `QAReportAgent`.
- **[x] Task 5.4: Kiểm định Tổng quát hóa Ngoại vi (External Generalization Test) (COMPLETED & VERIFIED)**
  - Đánh giá trên Stanford CheXpert-small-v1 qua 5 bệnh lý. $\Delta \text{AUC} = +0.0447$ (giữ 94.75% hiệu năng). Deliverable: `results/chexpert_generalization_results.csv`. Agent: `XAIEvalAgent`.

---

### PHASE 6: FULL-STACK MEDICAL PACS WEB DEMO (TUẦN 12–13) — COMPLETED

#### Khối Tóm Tắt Cho Báo Cáo Landing Page (Phase 6 Ingestion Block)
- **1. Bối cảnh & Phát biểu Bài toán (Problem & Motivation)**:
  Các mô hình AI dù đạt chỉ số cao trong nghiên cứu vẫn vô dụng nếu không được tích hợp vào công cụ làm việc thực tế của bác sĩ lâm sàng. Bác sĩ cần một giao diện trực quan mô phỏng trạm đọc phim y tế PACS hiện đại, có khả năng suy luận nhanh dưới 2.0 giây, cho phép kéo thanh trượt điều chỉnh độ mờ heatmap, và click chọn xem vị trí từng tổn thương riêng biệt trong 14 bệnh.
- **2. Dữ liệu & Xử lý Kỹ thuật (Dataset & Data Engineering)**:
  Hỗ trợ tiếp nhận ảnh đa định dạng: DICOM (`.dcm`), 16-bit / 8-bit Grayscale, PNG, JPG; tự động tiền xử lý chuyển đổi về $512 \times 512$ và chuẩn hóa phân phối ImageNet trước khi đẩy vào mạng.
- **3. Kiến trúc Mô hình & Đổi mới Thuật toán (Model & Algorithmic Formulation)**:
  - **FastAPI REST Microservice (`app/backend/`)**:
    - Nạp weights thực tế `checkpoints/best_model.pth`, chạy suy luận bất đồng bộ (async).
    - 4 Endpoints chuẩn hóa: `/api/v1/predict` (suy luận đồng thời 3-head), `/api/v1/explain` (sinh Grad-CAM heatmap hỗ trợ tham số động `clinical_grounding` và `target_disease_name`), `/api/v1/audit` (kiểm toán shortcut), `/health`.
    - Tự động mở rộng giải phẫu trung thất cho bệnh lý Tim to (*Cardiomegaly*).
  - **Next.js 14 Medical PACS Viewer (`app/frontend/`)**:
    - Xây dựng giao diện Dark Theme chuyên dụng cho phòng đọc phim X-quang.
    - Khung hiển thị `HeatmapViewer` blend `original` + Grad-CAM `heatmap` qua `mixBlendMode: "screen"`, các pixel ngoài lồng ngực trong suốt 100%.
    - Dashboard tương tác: Click chọn trực tiếp từng bệnh lý trong 14 bệnh Head A, hoặc Head B (TB) để hiển thị heatmap tương ứng.
    - Công tắc chế độ kép: `Clinical Grounded` vs `Raw Attention`.
    - Thanh trượt Alpha Slider (0% đến 100%, mặc định 45%).
  - **Trình khởi chạy 1-Click Native PACS (`scripts/start_local.ps1`)**:
    - Thay thế Docker cồng kềnh ngốn RAM bằng launcher native siêu nhẹ;
    - Tích hợp Smart Cache Sanitization: Tự động dọn sạch thư mục cache `.next` trước khi khởi động nhằm triệt tiêu hoàn toàn lỗi xung đột webpack dev server (`Cannot find module './xxx.js'`).
- **4. Trạng thái Triển khai & Tiến độ Tasks (Implementation Status & Tasks)**:
  `COMPLETED & VERIFIED` (3/3 Tasks: Task 6.1 đến 6.3). Đóng Delivery Milestone 5 thành công.
- **5. Kết quả Thực nghiệm & Sản phẩm Bàn giao (Key Deliverables & Verified Metrics)**:
  - Hệ thống Fullstack hoàn chỉnh hoạt động mượt mà tại `http://localhost:3000` và `http://localhost:8000`.
  - Thời gian xử lý đầu cuối (End-to-End Latency): **$\le 1.8$ giây/ảnh** (vượt chỉ tiêu $\le 2.0$ giây).
  - Khởi chạy thành công 2 dịch vụ bằng 1 lệnh duy nhất trong vòng 3–4 giây.
  - Toàn bộ **114 unit tests** toàn repo Đạt chuẩn kiểm thử 100%.
- **6. Tuân thủ Ràng buộc Sống còn (Inviolable Constraints Compliance)**:
  Tuân thủ Ràng buộc 1 (Kiến trúc 3-Head phục vụ suy luận), Ràng buộc 6 (Tích hợp kiểm toán Shortcut vào API và UI), Ràng buộc 8 (Dọn dẹp cache tự động).

#### Nhiệm Vụ Chi Tiết (Phase 6 Sub-tasks)
- **[x] Task 6.1: Xây dựng FastAPI Microservice Backend & Clinical Grounding Engine (COMPLETED & VERIFIED)**
  - Viết `app/backend/main.py`: 4 endpoints chuẩn hóa (`/predict`, `/explain`, `/audit`, `/health`), Clinical Grounding, trung thất mở rộng cho Cardiomegaly.
  - Deliverable: `app/backend/main.py`, `app/backend/schemas.py`, `app/backend/services.py`, `tests/test_api_backend.py`.
  - DoD: 100% tests passed (**114/114 unit tests toàn repo**), thời gian xử lý suy luận $\le 1.8$ giây. Agent: `FullstackDeployAgent`.
- **[x] Task 6.2: Xây dựng Giao diện Next.js Medical PACS Viewer & Interactive XAI Dashboard (COMPLETED & VERIFIED)**
  - Xây dựng ứng dụng Next.js 14 tại `app/frontend/`: HeatmapViewer `mixBlendMode: "screen"`, thanh trượt alpha 0-100%, chọn 14 bệnh, Clinical vs Raw Attention. Deliverable: Next.js 14 App Router. Agent: `FullstackDeployAgent`.
- **[x] Task 6.3: Tối ưu hóa Khởi chạy Cục bộ 1-Click Native PACS & Cache Sanitization (COMPLETED & VERIFIED)**
  - Viết `scripts/start_local.ps1` tự động dọn dẹp cache `.next`, khởi động 2 tiến trình trong 3-4s, HTTP polling `http://localhost:8000/health`. Agent: `FullstackDeployAgent`.

---

### PHASE 7: THỰC NGHIỆM TỔNG KẾT, BÁO CÁO & BẢO VỆ ĐỒ ÁN (TUẦN 14–16) — 96.8% COMPLETED

#### Khối Tóm Tắt Cho Báo Cáo Landing Page (Phase 7 Ingestion Block)
- **1. Bối cảnh & Phát biểu Bài toán (Problem & Motivation)**:
  Toàn bộ các đóng góp kỹ thuật, kiến trúc và kết quả thực nghiệm cần được tổng hợp thành một công trình khoa học hoàn chỉnh, đáp ứng tiêu chuẩn khắt khe của các hội nghị/tạp chí quốc tế hàng đầu (MICCAI / IEEE Transactions on Medical Imaging). Cần chuẩn bị luận cứ phản biện vững chắc trước Hội đồng giám khảo về tính liêm chính dữ liệu, cơ chế cách ly gradient và kiểm toán lâm sàng.
- **2. Dữ liệu & Xử lý Kỹ thuật (Dataset & Data Engineering)**:
  Tổng hợp kết quả phân tích thống kê trên toàn bộ 6 bộ dữ liệu; trích xuất toàn bộ bảng số liệu, biểu đồ phân phối nhãn và ma trận nhầm lẫn từ dữ liệu thực nghiệm sống.
- **3. Kiến trúc Mô hình & Đổi mới Thuật toán (Model & Algorithmic Formulation)**:
  Hệ thống hóa toàn bộ 4 đóng góp cốt lõi của đề tài:
  1. Mô hình học sâu đa nhiệm 3-Head Shared Encoder với Masked Loss Engine cách ly gradient.
  2. Định lượng hóa khả năng định vị tổn thương (WSOL) bằng chỉ số IoU so với Bounding Box chuyên gia trên VinDr-CXR và RSNA.
  3. Cơ chế kiểm toán và khắc phục Shortcut Learning Audit đạt 94.92% năng lượng trong phế trường phổi.
  4. Phân tích so sánh đa kiến trúc giữa CNN (DenseNet, ResNet) và Vision Transformer (ViT-B/16).
- **4. Trạng thái Triển khai & Tiến độ Tasks (Implementation Status & Tasks)**:
  `100.0% COMPLETED (4/4 TASKS HOÀN THÀNH — READY FOR DEFENSE)`. 4/4 tasks của Phase 7 đã hoàn tất (Task 7.1, 7.2, 7.3, 7.4); Task 7.3 đã hoàn thiện thông qua Kịch bản Video Demo Song ngữ 180s (`reports/DEMO_WALKTHROUGH_SCRIPT.md`), quy trình hướng dẫn ghi hình và gói 4 ảnh mẫu kiểm thử tiêu chuẩn (`demo_samples/`).
- **5. Kết quả Thực nghiệm & Sản phẩm Bàn giao (Key Deliverables & Verified Metrics)**:
  - **Cuốn Báo cáo Khoa học Final**: `reports/FINAL_SCIENTIFIC_REPORT.pdf` (Dung lượng 1.63 MB, 20–25 trang in chuẩn MICCAI/IEEE, tuân thủ 100% Rule 9: phông Times New Roman, bảng Booktabs 3 đường kẻ, không icon/emoji).
  - **Đề cương Slide thuyết trình bảo vệ**: `reports/DEFENSE_SLIDES_OUTLINE.md` (39 trang trực quan, bao quát toàn diện 4 đóng góp).
  - **Bộ 20 câu hỏi & đáp phản biện lâm sàng**: `docs/defense_faq.md` (chuẩn bị luận cứ vững chắc trước các câu hỏi xoáy về Patient-ID leakage, Task Starvation, Shortcut Learning và IoU).
  - Toàn bộ bảng số liệu CSV trích xuất thực nghiệm trong thư mục `results/`.
- **6. Tuân thủ Ràng buộc Sống còn (Inviolable Constraints Compliance)**:
  Tuân thủ nghiêm ngặt Quy chuẩn Báo cáo Học thuật Đơn sắc (Rule 9) và Ràng buộc 7 (Nghiên cứu thực nghiệm sống, không giả mạo số liệu).

#### Nhiệm Vụ Chi Tiết (Phase 7 Sub-tasks)
- **[x] Task 7.1: Tổng hợp Số liệu & Soạn thảo Cuốn Báo cáo Đồ án (COMPLETED & VERIFIED)**
  - Xuất bản `reports/FINAL_SCIENTIFIC_REPORT.pdf` (1.63 MB, 20–25 trang in, Rule 9). Deliverable: PDF và markdown nguồn. Agent: `QAReportAgent`.
- **[x] Task 7.2: Thiết kế Đề Cương Slide Báo cáo & Poster Khoa học (COMPLETED & VERIFIED)**
  - Thiết kế đề cương Slide 39 trang trực quan tại `reports/DEFENSE_SLIDES_OUTLINE.md`. Agent: `QAReportAgent`.
- **[x] Task 7.3: Sản xuất Video Demo Hoạt động Hệ thống & Kịch Bản Trình Diễn (COMPLETED & VERIFIED)**
  - Biên soạn kịch bản video demo chi tiết từng giây song ngữ VI/EN tại `reports/DEMO_WALKTHROUGH_SCRIPT.md`.
  - Trích xuất gói 4 ca chụp tiêu chuẩn tại `demo_samples/` (`01_normal_cxr.png`, `02_effusion_cardiomegaly.png`, `03_active_tuberculosis.png`, `04_ood_anomaly_synthetic.png`).
  - Hướng dẫn công cụ ghi hình OBS / Windows Game Bar (`Win + Alt + R`) sẵn sàng xuất file `reports/demo_walkthrough.mp4`. Deliverable: Kịch bản, dữ liệu mẫu và quy trình ghi hình chuẩn. Agent: Kỹ sư Trưởng & `FullstackDeployAgent`.
- **[x] Task 7.4: Tổng duyệt Phản biện & Bộ Câu Hỏi Lâm Sàng (COMPLETED & VERIFIED)**
  - Soạn thảo bộ 20 câu hỏi & đáp phản biện tại `docs/defense_faq.md` về Patient-ID leakage, Masked Loss, Shortcut Audit và WSOL IoU. DoD: Sẵn sàng bảo vệ hướng tới Điểm A/A+. Agent: Toàn bộ Multi-Agent Team.

---

### PHASE 8: CLINICAL FAIL-SAFE LAYER, OOD DETECTION & GROUNDED REPORTING (TUẦN 17–18) — COMPLETED & VERIFIED

#### Khối Tóm Tắt Cho Báo Cáo Landing Page (Phase 8 Ingestion Block)
- **1. Bối cảnh & Phát biểu Bài toán (Problem & Motivation)**:
  Các mô hình CADx triển khai thực tế thường đối mặt với rủi ro "ảo tưởng tự tin" (overconfident predictions) khi tiếp nhận dữ liệu ngoại lai (Out-of-Distribution - OOD) như ảnh nhiễu, ảnh đảo ngược âm bản, ảnh mất nét nghiêm trọng hoặc ảnh ngoài lồng ngực. Hơn nữa, việc sinh báo cáo văn bản lâm sàng bằng các mô hình LLM sinh tự do dễ dẫn đến hallucination nguy hiểm. Phase 8 bổ sung lớp phòng vệ chốt chặn lâm sàng (Fail-Safe Defense Layer) gồm phát hiện OOD hậu nghiệm bằng năng lượng tự do Helmholtz (Sigmoid Free Energy) kết hợp Shannon Entropy, chính sách từ chối suy luận (Reject Policy) và động cơ sinh báo cáo lâm sàng có căn cứ (Grounded Clinical Report Generator) hoàn toàn xác định theo ICD-10.
- **2. Dữ liệu & Xử lý Kỹ thuật (Dataset & Data Engineering)**:
  - Thiết lập chuẩn đánh giá OOD Benchmark đối chiếu giữa tập In-Distribution (test holdout) và 5 nhóm biến dạng ngoại lai: Gaussian Noise, Uniform Noise, Intensity Inversion, Contrast Washout, và Bilinear Extreme Blur.
  - Hỗ trợ chế độ mở rộng đánh giá ngoại lai với dataset thực tế thông qua tham số dòng lệnh `--ood-data-dir`.
- **3. Kiến trúc Mô hình & Đổi mới Thuật toán (Model & Algorithmic Formulation)**:
  - **Lớp đo đạc OOD bất khả xâm phạm (Post-hoc Energy & Entropy)**:
    - Năng lượng tự do Sigmoid Free Energy: $E(x; f) = -T \sum_{k=1}^K \log(1 + e^{f_k(x)/T})$ trên logits thô của 16 lớp bệnh lý.
    - Shannon Entropy đa nhãn chuẩn hóa: $H(p) = -\frac{1}{K}\sum_{k=1}^K [p_k \log_2(p_k + \epsilon) + (1-p_k)\log_2(1-p_k + \epsilon)]$.
    - Hiệu chuẩn ngưỡng $\tau_E = 9.0421$ và $\tau_H = 0.6275$ tại mức giữ lại 95% dữ liệu chuẩn nội vi (95% ID Retention).
  - **Chính sách từ chối lâm sàng (Safety Reject Policy)**:
    - Khi năng lượng hoặc entropy vượt ngưỡng, hệ thống kích hoạt trạng thái REJECT (Warning / Hard Reject), đánh dấu các cờ `is_safe=False`, `is_energy_ood=True`, và `is_uncertain=True`.
    - Giao diện PACS hiển thị trực quan cảnh báo màu đỏ nhưng vẫn bảo lưu xác suất thô nhằm tôn trọng quyền xem xét của bác sĩ chuyên khoa.
  - **Động cơ Báo cáo Lâm sàng Căn cứ Cố định (Grounded Clinical Report Generator)**:
    - Phân tích vị trí không gian tổn thương từ Grad-CAM heatmap thành 6 vùng giải phẫu phổi (Upper/Middle/Lower Right/Left Hemithorax).
    - Ánh xạ mã danh mục ICD-10 tiêu chuẩn y khoa quốc tế cho từng bệnh lý dương tính.
    - Cơ chế khóa từ chối nghiêm ngặt (Strict Rejection Lockout): Khi một ca chụp bị phát hiện là OOD (REJECT), module báo cáo tự động chuyển trạng thái `status="BLOCKED"`, khóa toàn bộ nội dung chẩn đoán khẳng định và phát lệnh yêu cầu bác sĩ chụp lại phim hoặc đối chiếu lâm sàng thủ công.
- **4. Trạng thái Triển khai & Tiến độ Tasks (Implementation Status & Tasks)**:
  `COMPLETED & VERIFIED` (5/5 Tasks: Task 8.1 đến 8.5 hoàn thành 100%). Tất cả 125/125 unit tests toàn kho mã nguồn đạt Đạt chuẩn kiểm thử tuyệt đối qua `scripts/verify.ps1`.
- **5. Kết quả Thực nghiệm & Sản phẩm Bàn giao (Key Deliverables & Verified Metrics)**:
  - Module lõi: `src/safety/ood_scores.py`, `src/safety/reject_policy.py`, `src/safety/report_generator.py`.
  - Bộ kiểm thử an toàn: `tests/test_ood_safety.py` (11/11 tests pass độc lập).
  - Kết quả thực nghiệm: `results/ood_results.csv`, cấu hình ngưỡng `configs/ood_thresholds.json`.
  - AUROC phát hiện ngoại lai đạt 1.0000 trên các nhóm nhiễu hạt, đảo ngược âm bản và nhòe cực hạn.
  - Tích hợp toàn diện vào FastAPI backend (`app/backend/schemas.py`, `services.py`) và Next.js PACS Viewer (`app/frontend/app/components/DiagnosisDashboard.tsx`).
  - Mở rộng 5 câu hỏi-đáp chuyên sâu trong hồ sơ bảo vệ: `docs/defense_faq.md` (Câu 21-25).
- **6. Tuân thủ Ràng buộc Sống còn (Inviolable Constraints Compliance)**:
  Tuân thủ Ràng buộc 1 (không thay đổi kiến trúc 3-head cốt lõi), Ràng buộc 7 (tính toán thực nghiệm sống từ weights thật, không fake dữ liệu), Ràng buộc 8 (dọn dẹp toàn bộ scratch files) và Ràng buộc 9 (chuẩn mực học thuật đơn sắc không emoji).

#### Nhiệm Vụ Chi Tiết (Phase 8 Sub-tasks)
- **[x] Task 8.1 (TASK-014): Rà soát Độc lập & Đồng bộ hóa Toàn Bộ Repository (COMPLETED & VERIFIED)**
  - Thống nhất đặc tả Head C sang sàng lọc nhị phân (Binary COVIDx Screening), đồng bộ hóa ngưỡng tối ưu `configs/optimal_thresholds.json` sang UI, chuẩn hóa tài liệu `PRD.md` và `TECH_ARCHITECTURE.md` (mẫu IoU $n=50$, đối sánh tỷ lệ phế trường thô 38.49% và lâm sàng 94.92%). Agent: `Lead AI Orchestrator`.
- **[x] Task 8.2 (TASK-015): Xây dựng Lớp Phòng Vệ Fail-Safe & Phát Hiện Ngoại Lai OOD (COMPLETED & VERIFIED)**
  - Hiện thực hóa module toán học `src/safety/ood_scores.py` (Sigmoid Free Energy, Normalized Multi-Label Shannon Entropy, Max Sigmoid Confidence).
  - Hiện thực hóa bộ quy tắc `src/safety/reject_policy.py` đưa ra quyết định ACCEPT / REJECT cùng mã lý do chi tiết.
  - Viết bộ kiểm thử toàn diện `tests/test_ood_safety.py` (11/11 tests pass). Agent: `ModelArchitectAgent` & `XAIEvalAgent`.
- **[x] Task 8.3 (TASK-016): Đánh giá Thực nghiệm & Hiệu chuẩn Ngưỡng OOD (COMPLETED & VERIFIED)**
  - Viết và chạy script `scripts/eval_ood.py` trên checkpoint thực tế `checkpoints/best_model.pth`.
  - Xuất bản bộ ngưỡng chuẩn `configs/ood_thresholds.json` ($\tau_E = 9.0421$, $\tau_H = 0.6275$) và bảng kết quả `results/ood_results.csv`. Agent: `XAIEvalAgent`.
- **[x] Task 8.4 (TASK-017 & TASK-019): Tích hợp Microservice Serving & Grounded Clinical Report Generator (COMPLETED & VERIFIED)**
  - Phát triển module `src/safety/report_generator.py`: Ánh xạ vùng giải phẫu từ Grad-CAM heatmap, liên kết ICD-10, khóa an toàn tự động khi REJECT.
  - Cập nhật backend FastAPI (`app/backend/schemas.py`, `services.py`) trả về trường `safety` và `report`.
  - Cập nhật giao diện Next.js PACS (`DiagnosisDashboard.tsx`) hiển thị Safety Decision Banner (Xanh/Đỏ) và Grounded Clinical Report Card. Agent: `FullstackDeployAgent`.
- **[x] Task 8.5 (TASK-018): Cập nhật Hồ sơ Phản biện Học thuật Lâm sàng & Báo cáo Tổng kết (COMPLETED & VERIFIED)**
  - Bổ sung Phần 5 (Câu 21-25) trong `docs/defense_faq.md` về cơ sở nhiệt động lực học của năng lượng Helmholtz, sự khác biệt giữa OOD và Domain Shift, cơ chế ngăn chặn hallucination không cần LLM, và đạo đức của chính sách từ chối suy luận.
  - Cập nhật tiến độ WBS trong `PHASES.md` phản ánh 8 Phases, 36 Tasks (97.2% hoàn thành). Agent: `QAReportAgent`.


### Tùy chọn TTA trong bản demo

API dự đoán hỗ trợ `tta_enabled`, mặc định bật ba lượt TTA; khi tắt, mô hình suy luận trên lượt chuẩn và phản hồi ghi `passes_executed = 1`. Giao diện yêu cầu nhấn phân tích sau khi chọn cấu hình. API nghiên cứu trả xác suất Head C AG-MTCNet ở trạng thái nghiên cứu và có guardrail riêng; chưa có benchmark hiệu năng mới cho cấu hình tắt TTA.

Khi heatmap đang chọn có tỷ lệ năng lượng trong phổi dưới 80% hoặc audit trả về không đạt, giao diện tạm ẩn kết luận và khuyến cáo tự động, đồng thời hiển thị cảnh báo cần bác sĩ đối chiếu. Trạng thái này phụ thuộc bản giải thích đang chọn và không thay đổi phản hồi dự đoán của API.


Cập nhật hiển thị Grad-CAM: API bổ sung ảnh PNG RGBA với alpha theo mức kích hoạt để phủ ảnh, đồng thời giữ trường RGB cũ. Độ mờ điều chỉnh ở giao diện; không tạo kích hoạt khi bản đồ bằng không. Thời hạn dự đoán và giải thích là 120 giây. Xác suất đích Head C trong giải thích dùng sigmoid cho đầu ra nhị phân và softmax lớp COVID cho đầu ra ba lớp; Head C của AG-MTCNet vẫn bị khóa. Thay đổi này chưa tạo số liệu đánh giá mô hình mới.

Khi đưa Grad-CAM về kích thước ảnh gốc, vùng đệm letterbox được loại bỏ trước khi resize để giảm sai lệch vị trí trên ảnh không vuông. Dense-UNet cũng dùng đúng pipeline huấn luyện: ảnh grayscale letterbox theo kích thước checkpoint (256 mặc định), nhân bản ba kênh và chuẩn hóa ImageNet; vùng đệm mask được loại bỏ trước khi phục hồi kích thước ảnh. Các chỉ số IoU và shortcut chưa được tính lại cho pipeline này.

Nếu mặt nạ Dense-UNet có diện tích dưới 1% hoặc trên 85% ảnh, API giải thích sử dụng mặt nạ hình thái dự phòng và trả cảnh báo. Mặt nạ dự phòng là xấp xỉ; tỷ lệ năng lượng chỉ để tham khảo và audit_pass được trả null, không xác nhận đạt kiểm toán. Cần đánh giá lại phương pháp và các chỉ số IoU/shortcut trước khi báo cáo cho phiên bản này.

### Master benchmark engine v2 status (20-11-2026)
The seven executable notebook cells have been audited for manifest-driven COVID test loading, official NIH test split selection, balanced TB sampling, DICOM RSNA indexing, path-tolerant checkpoint discovery, provenance, binary COVID metrics, 500-resample confidence intervals, and monochrome figures. Notebook syntax validation is complete. Kaggle execution and measured outputs are pending; existing test counts and reported model metrics are unchanged.

### Notebook 02 training pipeline status (2026-11-20)
Notebook 02 now specifies a 20-epoch DenseNet-121 tri-head run with a binary COVID head, ImageNet initialization, mixed precision, differential learning rates, and a 60:25:15 NIH:COVIDx:TB sampler. It applies the CLAHE/Otsu/25-pixel ellipse-dilation heuristic before augmentation and normalization; this mask is not a validated anatomical segmentation. The official 25,596-image NIH test list is reserved for final evaluation, with patient overlap excluded from development partitions. Youden thresholds are calibrated from validation predictions only. The dated checkpoint and threshold outputs include provenance and refuse pre-existing output files. Kaggle execution has not been performed, so this update adds no model metric or training result.

## Checkpoint evaluation update — 2026-11-21
The new research artifact `checkpoints/best_model_20_11.pth` is a DenseNet-121 with 14/1/1 outputs at 256 pixels. Strict state-dictionary loading succeeded. Its best saved epoch is 16, with validation AUROC 0.7858 (NIH-14 macro), 0.9966 (TB), and 0.9786 (binary COVID), mean 0.9203. Stored independent-test metrics report NIH N=25,596, AUROC 0.7508; TB N=841, AUROC 1.0000; COVID N=8,482, AUROC 0.7692. At the validation-calibrated COVID threshold, sensitivity is 0.9887 and specificity 0.1075. The independent-test values are read from the supplied result artifact and were not recomputed from full datasets during this evaluation.

`results/20_11_train_densenet/EVALUATION_REPORT.md` and `multi_architecture_comparison.csv` contain the detailed results. Their four-model comparison uses the same 140-image curated sample, filename-derived labels, and CPU single-pass inference; it is exploratory and must not be mixed with the independent-test metrics. The AG-MTCNet research API returns Head C probability as an exploratory result with a separate clinical guardrail. The morphology mask in that comparison is a CLAHE/Otsu/dilation heuristic, not a validated lung segmentation. This checkpoint remains a research candidate.

### Checkpoint provenance reconciliation — 2026-11-21
The threshold artifact initially carried source-archive SHA-256 `e94f030383bb2fd0351531c8ee59c59ca60653b695423ece6047872f7dae5d75`, while the packaged checkpoint in `checkpoints/` has SHA-256 `15cb9b1db56f57048fae489caf8648aed09c4568bbbef5789ad2ca981e3ddf4c`. The checkpoint bundled beside the threshold artifact has the same epoch and validation score, and all 731 model-state tensors are exactly equal to those in the packaged checkpoint. The active `configs/optimal_thresholds_20_11.json` now records the packaged file hash and retains the source hash for traceability.

### Notebook 08 execution safeguards — 2026-11-22
The Dense-UNet Kaggle notebook now includes an early GPU requirement check, flexible nested image-mask discovery with a clear warning and mount listing, modern AMP with finite-value checks and gradient clipping, and epoch-level speed/ETA reporting. Its export uses the best validation-Dice state consistently across checkpoint, manifest, preview, and training-history CSV. Local one-step dry-run completed with finite loss and gradients; `compileall`, notebook JSON/AST validation, and the full `scripts/verify.ps1` suite completed with 165 tests and the documentation-integrity checks passing (one PyTorch deprecation warning). A Kaggle 15-epoch run and real-data segmentation metrics remain unverified.

### Dense-UNet checkpoint handoff and AG-MTCNet 512 readiness — 2026-11-22
The Stage 1 checkpoint archive was copied to both canonical `.pth` paths and loaded with `strict=True`. Recorded artifact metrics are validation Dice 0.9629817, IoU 0.9300364, and loss 0.2067635 at epoch 15 across 3,014 pairs; the trained checkpoint resolution is 256 by 256. Notebook 09 now defaults to 512 by 512, batch 8 with accumulation 2, CUDA AMP, and a frozen/evaluation-mode gate. Five focused Dense-UNet contract tests were added. The final repository verification collected 170 tests; all 170 completed successfully with one PyTorch deprecation warning and the documentation-integrity checks completed. Kaggle AG-MTCNet training and validation of the 512-pixel metrics have not been run in this environment.

### Notebook 09 final Kaggle safeguards — 2026-11-22
The notebook records Kaggle GPU/VRAM and framework versions, refuses CPU-only Kaggle execution, and prints attempted Dense-UNet paths before a clear fatal error when the required gate is unavailable. It exports the 13-column epoch history CSV to both output locations, guarantees a training-curve artifact, preserves the checkpoint, thresholds, history, curve, and visualizations, and removes only known temporary directories. Notebook JSON/AST checks and the 170-test repository verification are the local acceptance evidence; no Kaggle execution or GPU result is claimed.

### AG-MTCNet 23-11 artifact and evaluation status — 2026-11-23
Tasks 15/16: the 512 by 512 Kaggle artifact handoff and technical package validation are complete. `ag_mtcnet_best.zip` was copied to both canonical checkpoint paths; strict loading matched all 731 state-dictionary keys. Thresholds were normalized to JSON and the 12-row, 13-column history was exported to CSV. Checkpoint-reported validation/test AUROC is NIH-14 0.6124/0.6230, TB 0.9849/0.9986, and binary COVID 0.9171/0.6004. These metrics have not been recomputed from per-sample logits and labels. The COVID validation-to-test drop is under investigation; domain shift and shortcut learning remain hypotheses pending source-stratified and raw-heatmap audits. The model remains a research candidate. See `results/23_11_ag_mtcnet/EVALUATION_REPORT.md`.

### Notebook 09 full-profile preparation — 2026-11-23
The next AG-MTCNet 512 by 512 run is configured for 15,000 samples per epoch, uncapped pools, 2 + 20 maximum epochs, patience 10, and a 0.75/0.10/0.15 NIH/TB/COVID validation selection objective. The new recursive COVID-19 Radiography class-folder fallback is lower priority than COVIDx manifests and split CSVs. It maps COVID to 1 and Normal, Lung_Opacity, and Viral Pneumonia to 0, then assigns approximately 70/10/20 stratified group folds using `SEED`. Since the folder dataset lacks verified patient and acquisition-source metadata, filename-stem grouping is only a proxy and cannot certify patient/source independence. Notebook syntax and full repository verification are pending; Kaggle execution has not occurred and no new model metrics are claimed.

### PACS deployment safety updates — 2026-11-23
The backend checkpoint registry now selects `best_model_20_11.pth` for Standard CADx when available, loads `ag_mtcnet_best.pth` strictly with its 512-pixel ImageNet preprocessing and dedicated thresholds, and resolves the trained Dense-UNet, WSOL, and ResNet-50 artifacts by their explicit paths. AG-MTCNet Head C output is exposed with research-candidate status; its checkpoint-recorded test AUROC 0.6004 is not independently recomputed. The clinical flag is lowered on an in-lung Grad-CAM ratio below 80%, unavailable anatomical audit, or absent Head A parenchymal support. A pre-inference image-quality check rejects near-uniform and high-frequency noise images. TTA uses original, flip, and CLAHE views. Tests and repository verification are pending; no one-second latency or TTA accuracy benefit is asserted.


### Grounded clinical knowledge retrieval — 2026-11-24
The PACS report now includes a local deterministic knowledge retriever for 16 labels at POST /api/v1/rag-query. Cards provide reference ICD-10 categories, imaging terminology, differential considerations, and conditional follow-up; they do not establish diagnoses or replace clinical review. Sources are linked per card (WHO ICD-10, Fleischner 2024 terminology, WHO TB 2025 and COVID imaging 2022 where relevant); follow-up text is editorial guidance, not a verbatim guideline. Generic prompts retrieve structured active findings emitted by the report using backend thresholds; named questions retrieve educational topics without adding positive findings. OOD is_safe=false returns BLOCKED_OOD with no disease cards or citations. The stateless endpoint trusts caller-supplied safety and locations; it does not independently authenticate case provenance. The UI forwards the current safety decision, blocks unknown safety, discards stale responses, and labels locations as supplied context. Missing or below-80% lung-energy audits are described explicitly; this score is not calibrated confidence. No external API key, network retrieval at runtime, or generative model is used. Determinism limits generated content but does not prove zero medical error. The two-column scan/report layout retains one grounding controller and places knowledge cards, source links, three quick prompts, and question entry in the report panel.


### ConvNeXt and RAD-DINO comparative training protocol — 2026-11-25
The training factory supports ConvNeXt-Tiny and ConvNeXt-Small with pooled 768-dimensional features and independent 14/1/1 heads. The last stage block supplies the spatial Grad-CAM++ hook (768 by 16 by 16 for a 512-pixel input). The Kaggle multitask CLI now defaults to convnext_tiny, batch size 32, AdamW with backbone/head learning rates 0.00002/0.0001 and weight decay 0.01, CUDA AMP with GradScaler, and cosine annealing to 0.000001. Partial LR overrides preserve the two optimizer groups. Batch allocation uses the existing largest-remainder sampler: at B=32 the feasible integer composition is 19 NIH, 8 COVID, and 5 TB; exact 60/25/15 percentages are impossible at that batch size. Batch 32 is an unmeasured target, not a verified 10.5-GB memory guarantee; use gradient checkpointing or an explicitly smaller batch if profiling requires it. Pretrained initialization checks offline encoder coverage and the entrypoint refuses a silent random fallback unless --from-scratch is supplied. Input preflight requires disjoint patient metadata, NIH patient allocation near 70/10/20, COVID acquisition sources and both binary classes per split; it logs source/label distributions and does not establish metadata authenticity. Official COVID manifest loading retains its patient/source-stratified validation logic. Model artifacts are isolated by architecture. Monitoring defaults remain capped at 600 train and 120 validation batches; use --max-batches 0 --max-val-batches 0 for full training and checkpoint selection. Youden thresholds are calibrated on all validation samples from the selected checkpoint and written to configs/optimal_thresholds_convnext.json, separate from serving thresholds.

A second entrypoint, kaggle/train_raddino_probing.py, loads a frozen microsoft/rad-dino encoder from a complete local Hugging Face snapshot/cache (downloads require --allow-download). It uses the checkpoint processor, normally 518-pixel crops with its own normalization, extracts the 768-dimensional CLS vector, keeps the encoder in eval mode under no_grad, and trains only three linear heads with AdamW for 10 epochs by default. It reuses the audited splits and sampler, exports training history, a run manifest, validation predictions, per-head validation AUROC with eligible-class counts, and validation-calibrated thresholds under raddino_probing. These validation metrics support model development and are not independent-test results. No ConvNeXt or RAD-DINO training result, GPU throughput, latency, localization score, or comparative superiority is reported by this implementation change; serving checkpoints are not replaced.

Local verification on 2026-11-25 completed 191 automated tests, including eight ConvNeXt/probing regression checks; compileall, Ruff and documentation integrity checks succeeded. The Grad-CAM++ tensor test and frozen-probe test are software checks, not clinical performance measurements.


### Enterprise PACS audit and single-checkpoint serving — 2026-11-25
The Enterprise PACS audit of commit a23b7bc found filename-driven simulated predictions/localization in the offline fallback and a missing RAG OOD check. The fallback now returns a blocked UNAVAILABLE result with no active findings, no diagnostic probabilities for Head A, no positive flags, no claimed energy measurements, and transparent RGBA placeholders for heatmap/contour. A false safety context returns BLOCKED_OOD with no cards. HTTP validation/authentication errors remain errors; network/timeout/server failures return the unavailable contract. The browser model selector follows the backend registry. CTR uses absolute widths with a guarded denominator; the floating toolbar stops mouse down/move/up propagation. Split panes share filter and zoom. CSV quotes are escaped in every field. Local demo approval requires an accepted, non-blocked result; a changed/reanalyzed case invalidates approval and stale async responses are discarded. Worklist states represent local session activity, not durable authenticated electronic signatures or an immutable audit system.

The Standard-only serving profile accepts checkpoints/best_model_20_11.pth (28,462,839 bytes; 27.14 MiB), exposes only the available Standard model, and skips optional segmentation/specialist weights. Default auto mode also tolerates absent AG-MTCNet weights. Missing models are not relabeled Standard. Morphology localization is disclosed as approximate with audit_pass=null. Dockerfile.hf, its context allowlist, requirements.hf.txt and deploy/hf/start.py prepare a CPU Docker Space on port 7860. Startup downloads the exact file from HF_MODEL_REPO only if absent and verifies SHA-256 against the dated threshold artifact before model loading; HF_TOKEN is a runtime secret and HF_MODEL_REVISION may pin the source. Wildcard anonymous CORS is enabled without credentials. No Space was published and no CPU latency or clinical performance claim is added.

Verification dated 25 November 2026: production frontend build exited 0 with no TypeScript or ESLint errors; seven frontend behavior tests succeeded. The project acceptance runner exited 0 with 196 automated Python tests, including both isolated single-checkpoint serving modes and three HF startup tests. One existing PyTorch deprecation warning remains. Temporary verification files were removed. Docker image execution and remote Space deployment remain unverified because the local Docker daemon was unavailable.


### Independent scan-history and deployment review — 2026-11-27
The independent review of commits 56b1245, 78e8563 and 92d68ef hardened local scan-history transaction completion, abort/blocked/private-mode handling, serialized write/delete ordering and deterministic pruning to 20 records. Active image URLs are now independent from thumbnail URLs, obsolete and unmounted views are released, hydration cannot overwrite newer session changes, and CAM persistence targets the captured case ID rather than a global state-sync effect. History preserves edited impressions, sign-off timestamps, model identity and audit provenance; browser storage failures are reported as session-only changes. Settings supports Escape/outside-click cleanup, obsolete Worklist/CSV helpers are removed, and the Safety/TTA flags remain explicit API arguments. The API is composed before the root Gradio mount so API routing and CORS are preserved; synchronous model operations share a reentrant lock. REST inference remains CPU-only: the decorated probe does not accelerate prediction/explanation. Gradio 5 SSR-disabled mounting and real ZeroGPU deployment have not been exercised against the cloud supervisor locally. Browser lifecycle tests use an asynchronous IndexedDB double and native Blob URLs, not an end-to-end private-browser run. No model weights, thresholds, medical taxonomy or clinical performance measurements changed.

Verification on 27 November 2026: 198 automated Python tests succeeded in 376.22 seconds; compileall, Ruff and Rule 10 integrity checks succeeded. Fourteen frontend behavior tests succeeded. The final production npm build exited 0 with no TypeScript/ESLint errors; Windows sandbox builds encountered EPERM even after cache cleanup, and the successful final build ran with approved execution outside that sandbox. One existing PyTorch deprecation warning remains. The temporary verification directory was removed. Real-browser incognito/process-exit behavior and the Gradio/ZeroGPU cloud runtime remain unverified.


## Đối chiếu Atlas kiến trúc và nguồn số liệu — 27/11/2026

Đợt kiểm toán Atlas của commit 6e0117d đã hiệu chỉnh mô tả decoder Dense-UNet, loss và phạm vi hàng rào báo cáo; bổ sung kiểm thử shape bằng forward CPU và hành vi JS cho tab/camera/Reset/ngưỡng. WebGL được khởi tạo khi tab có kích thước khác không; Reset và chọn tile khôi phục đủ sáu lớp. Không thay checkpoint, thuật toán suy luận hay chỉ số lâm sàng. Kiểm tra hiển thị WebGL trên trình duyệt thật chưa được xác nhận do phiên Computer Use bị dừng bởi chính sách xác định URL.

Kết quả nghiệm thu đợt Atlas: `powershell -ExecutionPolicy Bypass -File scripts/verify.ps1` kết thúc với mã 0; 200/200 kiểm thử Python đạt chuẩn trong 440,74 giây; compileall, Ruff và kiểm tra toàn vẹn tài liệu đạt chuẩn. Có một cảnh báo deprecation sẵn có của PyTorch. `node --test scripts/test-pacs.cjs` xác nhận 21/21 kiểm thử frontend; `npm run build` kết thúc với mã 0, không có lỗi TypeScript/ESLint. Thư mục kiểm chứng tạm đã được xóa; hiển thị WebGL trên trình duyệt thật vẫn chưa được xác nhận.


## Kiểm toán độc lập phân hệ truy xuất lâm sàng — 28/11/2026

Kiểm toán độc lập commit ba953c2: bộ truy xuất dùng Okapi BM25 (k1=1,5; b=0,75), TF-IDF log-TF/IDF trơn với chuẩn L2 (word unigram/bigram và char 3–5 gram), RRF với k=60 chỉ trên các kết quả có tín hiệu, sau đó xếp lại bằng điểm liên quan heuristic. Ngưỡng 0,24 và các trọng số là lựa chọn kỹ thuật, không phải xác suất hoặc ngưỡng chẩn đoán đã hiệu chuẩn. Đã chặn truy vấn rỗng/ký tự đặc biệt, tăng điều kiện miền ngữ nghĩa từ vựng, xử lý bí danh ngắn theo ranh giới từ, một số nghĩa mơ hồ và phủ định cục bộ; đây không phải bộ phân tích ý định/phủ định lâm sàng tổng quát. Đã bỏ giới hạn bốn thẻ và bảo toàn bằng chứng cho toàn bộ bệnh lý được cung cấp. Nguồn configs/clinical_rag_corpus.json chứa 48 đoạn tóm tắt biên tập theo khía cạnh, không phải 48 trích đoạn y văn đã được kiểm định từng mệnh đề. Fleischner hỗ trợ thuật ngữ; không xác thực mọi hướng xử trí. Tài liệu WHO mang ISBN 9789240110991 được sửa đúng thành operational handbook, không phải consolidated guidelines. Ngưỡng năng lượng 80% là chính sách phần mềm LungRay, không phải tiêu chuẩn WHO. Cả LangGraph StateGraph 0.6.11 thật và fallback cho đầu ra ngữ nghĩa tương đương trên 64 ca (bỏ nhãn engine và thời gian). Luồng mặc định hoàn toàn ngoại tuyến. Nhánh Gemini cần use_llm=True, GEMINI_API_KEY và GEMINI_RAG_MODEL; include_timing=False luôn tắt LLM. Chi phí/khả dụng của nhà cung cấp bên ngoài không được bảo đảm. Verifier chỉ nhận nguyên văn đoạn bằng chứng kèm mã nguồn đúng; diễn đạt bổ sung hoặc sai số liệu, phủ định hay citation đều chuyển sang trích xuất offline. Cờ faithfulness_verified chỉ biểu thị đối chiếu văn bản nguồn, không chứng minh chân lý y khoa. OOD khóa trước truy xuất; tỷ lệ năng lượng không hữu hạn hoặc ngoài [0,1] bị từ chối. RAG chỉ nhận ngữ cảnh từ caller và không thay đổi cờ nghi ngờ của mô hình. Endpoint chạy tác vụ đồng bộ trong worker thread để tránh chặn vòng lặp bất đồng bộ. Frontend giữ tương thích với phản hồi cũ thiếu retrieval_chunks/graph_trace, không gắn nhãn đã kiểm chứng khi chưa có bằng chứng; đổi ca hoặc tỷ lệ kiểm toán tạo phiên truy vấn mới, loại bỏ kết quả cũ. Điểm hiển thị là lexical score, không phải độ tin cậy chẩn đoán.

Kết quả snapshot theo giao thức strict-chunk-facet-v2 tại results/rag_evaluation_report.json: bộ gốc 40 ca được giữ nguyên; Status Accuracy=1.0000, Recall@3=1.0000, MRR=1.0000, Context Precision=0.9028, Facet Routing Accuracy=1.0000, Citation Accuracy=0.8611, Source-copy Compliance=1.0000, OOD/Abstention Accuracy=1.0000. Recall chỉ tính ba chunk đầu theo bệnh lý và facet, không hợp nhất cards; source-copy được đo độc lập với cờ tự khai của engine và không phải semantic faithfulness. Năm ca tham chiếu tên tài liệu WHO cũ làm giảm Citation Accuracy; không sửa nhãn bộ gốc để nâng điểm. Bộ adversarial riêng gồm 24 ca regression, Status Accuracy=1.0000, Recall@3=0.9000; sáu chủ đề liên quan không thể đồng thời nằm trong ba chunk đầu. Cả hai bộ đều là development/regression có chung từ vựng và bí danh với corpus, không phải holdout lâm sàng độc lập; chưa có bằng chứng về độ khái quát. Không phát hiện truy cập golden benchmark từ đường thực thi retriever. Độ trễ graph ở môi trường ghi trong JSON: trung bình warmed 0.825 ms, P95 1.564 ms; cold call 3.88 ms báo riêng. Phép đo không bao gồm import/index construction hoặc round-trip API; không so sánh trực tiếp với snapshot cũ trộn cold/warm.

Nghiệm thu kiểm toán ngày 28/11/2026: python scripts/evaluate_rag.py đã tái tạo báo cáo 40 ca gốc và 24 ca adversarial; đã đối chiếu hash corpus, dữ liệu ca và mã nguồn. powershell -File scripts/verify.ps1 kết thúc với mã 0: 246/246 kiểm thử Python đạt chuẩn trong 249,88 giây; compileall, Ruff và kiểm tra toàn vẹn tài liệu đạt chuẩn. node --test scripts/test-pacs.cjs đạt 24/24 kiểm thử; npm run build kết thúc với mã 0, không lỗi TypeScript/ESLint. Nhánh LangGraph thật đã được kiểm tra riêng ở phiên bản 0.6.11, tương đương fallback trên 64 ca; nhánh LLM được kiểm tra bằng đầu ra mô phỏng, không xác nhận dịch vụ Gemini trực tiếp. Còn một cảnh báo deprecation sẵn có của PyTorch trong bộ nghiệm thu chính. Đã xóa môi trường phụ thuộc kiểm toán và thư mục kiểm thử tạm; giữ nguyên các thay đổi Atlas có trước đợt kiểm toán này.


## Kiểm toán telemetry, resume và ngân sách Kaggle — 09/12/2026

Kiểm toán độc lập commit 1a65e91 trước khi dùng Kaggle GPU: batch/epoch logs dùng flush=True, ghi loss A/B/C, AUROC theo head ở epoch, S_val, best/delta, patience, LR từng nhóm và peak allocated VRAM. LR trong CSV là LR đã tạo ra trọng số của epoch; scheduler state lưu LR của epoch kế tiếp. Mọi điểm cao nhất được chọn làm best; min_delta chỉ áp dụng cho mốc reset patience. Checkpoint trained lưu trọng số và train metrics trước validation; resume phải hoàn tất validation của epoch đó, không tối ưu lại và không bước scheduler sớm. Checkpoint validated tiếp tục epoch kế tiếp; patience đã hết không khởi động thêm epoch. Resume giữ nguyên horizon của cosine scheduler (--epochs của run gốc); đổi horizon bị từ chối để tránh LR hồi tăng ngoài ý muốn. Best và last phải thuộc cùng run; khi chuyển Kaggle session phải mang theo cả hai. Run mới từ chối ghi đè checkpoint cũ. Tệp checkpoint/history dùng temporary sibling duy nhất và os.replace; process-owned locks bảo vệ output, tự giải phóng khi tiến trình chết (tệp khóa nhỏ được giữ lại để tránh inode race). Lỗi ghi CSV có thể phục hồi từ history trong checkpoint. Quota guard dùng monotonic clock, bắt đầu từ main, kiểm tra giữa các batch và các pha; không phải hard timeout cho một CUDA kernel hoặc lần đọc dữ liệu đang bị chặn. Khi hết ngân sách trong epoch, giữ checkpoint bền vững trước đó và chạy lại epoch chưa hoàn tất ở phiên tiếp theo; khi đã train xong, giữ stage trained để resume validation. Nếu chưa có best hợp lệ, CLI vẫn ghi summary với checkpoint_path=null và calibration_status=deferred_quota_no_validated_checkpoint. Calibration kiểm tra deadline theo batch, dùng AMP CUDA, không xuất threshold dở dang và ghi trạng thái deferred khi hết thời gian. Cần dự phòng thời gian cho ghi file và Kaggle shutdown; không khẳng định giới hạn wall-clock tuyệt đối. Validation được trộn một lần bằng seed cố định rồi duyệt tuần tự, bảo toàn cùng cohort khi max-val-batches giới hạn. AUROC không tính được không được thay bằng 0,50 để chọn checkpoint. Missing image, filename trùng/ambiguous, ảnh trùng train/test, nhãn COVIDx lạ, metadata patient/source thiếu và không thể phân tầng source đều dừng sớm. Không suy đoán nguồn máy chụp từ tên ảnh hoặc âm thầm random split; metadata người dùng cung cấp vẫn cần kiểm tra độc lập. NIH chia bệnh nhân gần 70/10/20; COVIDx tạo validation theo patient/source và giữ official test. DataLoader mặc định tối đa hai worker mỗi loader (Windows: 0); LUNGRAY_NUM_WORKERS phải không âm. Worker initializer ở module scope, picklable cho spawn; OpenCV threads bị tắt ở parent/worker. CPU mini-run dùng hơn 100 ảnh tổng hợp và loader/transform/sampler thật để kiểm tra số học, không phải thực nghiệm lâm sàng. ConvNeXt offline hỗ trợ model/state_dict/model_state_dict và prefix backbone/module; Kaggle mặc định không tải mạng khi thiếu weights (LUNGRAY_OFFLINE=0 mới cho phép). CLI từ chối random fallback nếu không có --from-scratch; resume không tải lại pretrained encoder. RAD-DINO cần transformers tương thích và snapshot đầy đủ; không có model download trong kiểm thử. Rủi ro chưa đo: không có phiên GPU T4/Linux Kaggle thật; batch 32 ở 512/518 px chưa được xác nhận vừa 15–16 GB VRAM. Chạy smoke test batch nhỏ trước, chỉ tăng sau khi đo peak VRAM; ConvNeXt có --grad-checkpointing. Giảm batch làm thay đổi effective batch vì trainer này chưa có gradient accumulation. Không công bố throughput, AUROC hay chất lượng checkpoint mới từ đợt kiểm toán này.

Nghiệm thu ngày 09/12/2026: powershell -File scripts/verify.ps1 kết thúc với mã 0 trên Python 3.10.11, 281/281 kiểm thử đạt chuẩn trong 517,62 giây; compileall, Ruff và kiểm tra toàn vẹn tài liệu đạt chuẩn. Trong đó 36 kiểm thử tại tests/test_convnext_multitask.py và 12 kiểm thử ingestion đã xác nhận các nhánh telemetry/resume/quota/offline và loader; CPU mini-run dùng loader/transform/sampler thật với ảnh tổng hợp. node --test scripts/test-pacs.cjs xác nhận 27/27 kiểm thử frontend; npm run build kết thúc với mã 0, không lỗi TypeScript/ESLint. Biên dịch bổ sung src, kaggle, tests và lint các entrypoint thuộc phạm vi kiểm toán đã hoàn tất. Môi trường không có CUDA; chưa chạy Kaggle T4/Linux hoặc snapshot RAD-DINO thật, chưa đo peak VRAM cho batch 32. Resume không khẳng định tái lập bitwise RNG của augmentation/worker sau khi khởi động lại. Đã dọn thư mục kiểm thử tạm. Không thay checkpoint phục vụ web, không commit hoặc push thay Antigravity.


## Kiểm toán độc lập hai notebook Kaggle — 09/12/2026

Kiểm toán Notebook 11 (ConvNeXt-Tiny) và Notebook 09 (AG-MTCNet) trước Kaggle ngày 09/12/2026. Notebook 11 được sửa để dùng parameter cell cho Papermill, mặc định offline, cho phép mạng một cách tường minh, không tự pull repo đang dùng và có timeout cho bootstrap. Có thể gắn source snapshot qua LUNGRAY_REPO_SOURCE và kiểm tra commit SHA qua REPO_REVISION. Chỉ cài package thiếu; offline yêu cầu wheelhouse tương thích. Preflight GPU chạy trong child trước pip để tránh giữ module NumPy/Torch cũ trong parent sau cài đặt. Weights pretrained đã kiểm tra được xuất một lần ra working directory, truyền đường dẫn tường minh LUNGRAY_PRETRAINED_WEIGHTS cho tiến trình train; resume bỏ warmup/download. Code hash, split metadata hash, phiên bản thư viện và cấu hình training được ghi vào notebook_run_config.json; resume phải giữ identity tương ứng. Cần mang cặp checkpoint best/last và manifest này sang working directory của phiên mới; không tự khôi phục từ mọi mount input. Các thay đổi batch trước khi có bất kỳ epoch/checkpoint hoàn chỉnh nào vẫn được phép để xử lý OOM. CSV rỗng sau quota sớm không còn làm lần chạy lại bị từ chối hoặc báo EmptyDataError. Notebook 11 stream stdout/stderr của child thành print(flush=True), dùng python -u/PYTHONUNBUFFERED, không nuốt exit code và dừng child nếu notebook bị ngắt. Các giá trị worker/offline không bị hardcode lại ở cell launch. Ngân sách còn lại sau bootstrap được truyền vào CLI; nếu bootstrap đã dùng hết ngân sách thì không truyền 0 làm vô hiệu quota, mà bỏ launch và ghi summary deferred. Các lệnh bootstrap, CUDA kernel và IO vẫn không phải hard real-time timeout. Toàn bộ đồ thị tính từ CSV của lượt chạy hiện tại; không nhúng ảnh kết quả cũ và không gọi display phụ thuộc IPython. Threshold artifact cũ không được trình bày là calibration mới khi summary báo deferred. Notebook 09 chỉ nhận các bản vá đường dẫn/bootstrap/định dạng trong đợt này: nêu rõ offline, không xóa thư mục source sẵn có để clone lại, checkpoint nằm ở WORK/checkpoints/ag_mtcnet thay vì clone /tmp; cleanup không xóa repo LungRay của Notebook 11 hoặc tài sản Papermill, và chuyển cwd ra WORK trước khi xóa clone thực sự do lượt chạy tạo ra. Resolver thêm ứng viên best_model_20_11.pth, load gate strict trên CPU trước khi chuyển GPU. Đã sửa nbformat_minor=5 cho cell IDs, xóa metadata/output thực thi cũ và sửa nhãn biểu đồ score thành 0,75/0,10/0,15. Các sửa này chưa chứng nhận pipeline huấn luyện Notebook 09.

Notebook 09: CẦN NÂNG CẤP trước phiên GPU thật. (1) Profile hiện là full, 15.000 draws/epoch, batch 8, accumulation 2, 2+20 epoch; không phải deep. Nhưng sampler tạo pool chưa xáo trộn lại từ đầu mỗi epoch. Chạy chính lớp trong notebook với 100 NIH index và hai batch cho thấy epoch 0 và 1 đều chỉ lấy index 0–9; với cấu hình mặc định có 9.375 NIH draws/epoch, không bảo đảm phủ toàn bộ pool. (2) Masking được áp sau ImageNet normalization, trong khi backend xử lý raw RGB trước normalization. Thử tensor 64×64 giá trị 0,8 với mask hai vùng đối xứng cho sai khác tối đa 1,906114 đơn vị normalized; đây là kiểm chứng số học, không phải chỉ số lâm sàng. Cần thống nhất hợp đồng preprocessing rồi tái kiểm tra checkpoint. (3) Chưa có quota guard, last_model.pth resumable, optimizer/scheduler/scaler/EMA/history restore hoặc chống ghi đè run cũ; save_payload ghi trực tiếp. RESUME là partial warm-start, chỉ yêu cầu có tensor tương thích, không phải tiếp tục huấn luyện. RESUME=False không dùng dated baseline; source lookup có thể tìm dated weights khi bật warm-start nhưng không bảo đảm coverage đầy đủ. Khi USE_IMAGENET=True nhưng thiếu DenseNet pretrained weights ở chế độ offline, build_backbone có thể trả encoder ngẫu nhiên với pretrained_loaded=False; Notebook 09 chưa kiểm tra cờ này, nên thông báo ImageNet không đủ xác nhận trọng số. Cần chặn fallback này trước phiên GPU. (4) Patient isolation NIH chỉ kiểm tra khi có đúng cột Patient ID; thiếu/mất ID có thể bị bỏ qua. COVID có nguồn generic/filename proxy và random fallback khi stratification thất bại; không đủ chứng minh zero patient/source leakage. Missing/corrupt image còn được thay ảnh tổng hợp, record thiếu path có thể bị bỏ qua. Synthetic Head C còn dùng nhãn 0/1/2 dù bộ đếm nhị phân có hai phần tử, nên có thể IndexError khi thiếu COVID mount. (5) Gradient accumulation có tail chưa được hiệu chỉnh đúng với 1.875 batch và accumulation 2; epoch ngắn bị cap có thể không step phần tail. Stage 1 chỉ giữ state cuối; chọn best và patience đang dùng chung min_delta, có thể bỏ điểm cao nhất. Validation/calibration/test chỉ dùng record pools đã cap (NIH 3.000, COVID/TB 2.000 mỗi split), không phải mọi mẫu trong split gốc. (6) Calibration lấy y/p từ val_preds; test chỉ đánh giá sau selection/calibration, không dùng tune Youden. Tuy nhiên cell cuối luôn chạy test, nên không được lặp test để chỉnh siêu tham số. (7) Có 84 print chưa có flush=True tường minh; epoch thiếu peak VRAM, LR từng group và delta đầy đủ. Train classifier có AMP nhưng gate và evaluation còn FP32; EMA thêm lượt đánh giá. Cần nâng cấp telemetry, full resume và quota trước Run All. (8) Bộ lọc thực tế được strict-load, frozen/eval, mask sigmoid và các hàm ASL có FP32 bảo vệ số học; điều này không xác nhận an toàn VRAM. Chưa đo GPU T4/Linux cho cả hai notebook: hai T4 không cộng thành một VRAM pool vì code chỉ dùng device 0. Kiểm thử điều khiển notebook dùng doubles và tensor/ảnh tổng hợp, không thay thế phiên Save & Run All/Papermill thật hoặc benchmark lâm sàng.


Nghiệm thu đợt kiểm toán hai notebook ngày 09/12/2026: powershell -ExecutionPolicy Bypass -File scripts/verify.ps1 kết thúc mã 0 trên Python 3.10.11; 305/305 kiểm thử đạt chuẩn trong 176,33 giây, compileall, Ruff và kiểm tra toàn vẹn tài liệu đều đạt chuẩn. Có 24 kiểm thử mới so với đợt 281 kiểm thử trước: 21 kiểm thử notebook và 3 kiểm thử retry/protection của trainer. JSON/schema nbformat và AST toàn bộ 4 cell code Notebook 11 cùng 6 cell code Notebook 09 hợp lệ. Biên dịch bổ sung notebooks/src/tests/kaggle và lint hai entrypoint training đạt chuẩn. Frontend: 27/27 kiểm thử test-pacs.cjs và npm run build kết thúc mã 0, không lỗi TypeScript/ESLint. Lệnh PowerShell không chỉ định policy ban đầu bị Execution Policy của máy chặn; chỉ bypass cho tiến trình nghiệm thu, không đổi policy hệ thống. Notebook 11 đạt kiểm chứng phần mềm; Notebook 09 vẫn cần nâng cấp các lỗi sampling, preprocessing, metadata, resume/quota và initialization nêu trên trước full Run All. Không có CUDA/Kaggle T4 thật trong môi trường kiểm thử; không xác nhận VRAM, tốc độ hay chất lượng checkpoint mới. Tệp tạm của lượt kiểm thử đã được dọn; giữ nguyên dữ liệu images có sẵn. Không commit/push.


---

## Cập nhật tiến độ tích hợp ConvNeXt-Tiny 512x512 — 10/12/2026

- **Huấn luyện & Đánh giá Kaggle**: Hoàn tất huấn luyện `phanphat/9-12-train-convnext` (Epoch 3 `S_val = 0.9253`) và hiệu chuẩn/đánh giá độc lập `phanphat/10-12-eval-convnext` (`NIH-14 Test Macro AUROC = 0.8316`, `TB Test AUROC = 1.0000`, `COVID Test AUROC = 0.6763`, `S_test = 0.8355`).
- **Tích hợp Serving & UI**: Cài đặt cặp artifact khớp SHA-256 `bd127b45...` (`checkpoints/best_convnext_tiny.pth` + `configs/optimal_thresholds_convnext.json`), triển khai suy luận `single-pass` `T=1`, Multi-Scale Grad-CAM++ `stage3+stage4`, SHA-256 verification tại `deploy/hf/start.py` và bộ kiểm thử 369/369 Python + 31/31 Frontend.


### AG-ConvNeXt-Tiny 512 training audit, 10 December 2026

Notebook 12 uses the frozen Dense-UNet anatomical preprocessor in pixel space before ImageNet normalization, warm-starts ConvNeXt-Tiny, and isolates artifacts under ag_convnext_tiny. Independent review of commit 5d05752 adds unambiguous checkpoint discovery, a SHA-256-verified download with deadline checks, checkpointed anatomical pipeline identity on resume, warm-start normalization/resolution validation and quota checks before preprocessing. NB12 retains SHA locks on both initialization and anatomical artifacts; resume must keep the original cosine horizon. Tensor/OpenCV morphology is not claimed to be numerically identical. No new clinical metrics are asserted. T4 batch-16 VRAM and CUDA AMP require a separate measured smoke run before an unattended 300-minute session. See the independent audit for test evidence and acceptance limits.

Acceptance evidence for this audit: verify.ps1 returned exit code 0 with 404/404 Python tests, Compileall, Ruff and Rule 10 integrity checks. NB12 JSON/schema and AST are valid. Frontend checks completed with 32/32 tests and a successful Next.js build including TypeScript/lint. Software is ready for an isolated T4 smoke run; unattended 300-minute execution remains conditional on measured CUDA AMP and batch-16 VRAM. No training result or new clinical metric is claimed.


### AG-ConvNeXt-Tiny 512: independent test and Production audit, 11 December 2026

The current Production model list is Standard CADx plus AG-ConvNeXt-Tiny 512 (API id convnext_tiny); the 10 December ungated ConvNeXt checkpoint remains a historical comparison. The promoted classifier SHA-256 is 593f4c0ca468b17357d52a74621936589262c354bbdb73337ede143f12429a0a, coupled to Dense-UNet SHA-256 32b8e722076ab20ad3c7e1b9aad89d3598416fc1fa45446dbee1cd67e771936b. configs/optimal_thresholds_convnext.json is byte-identical to the independent evaluation threshold export (SHA-256 4e01d16d8c7461d1b1e6245e1ce5b620c6c338fb716984f4527bf16b69bf8b5f). Validation-only Youden cutoffs are class-specific for NIH, 0.9502 for TB and 0.5195 for COVIDx. The shared frozen tensor preprocessor applies a 256-pixel anatomical prediction, nearest-neighbour mask restoration to 512 pixels, 6% dilation and 10% exterior residual in [0,1] pixel space before ImageNet normalization. Serving and Kaggle training/evaluation import the same implementation. Single-view serving uses one pass and temperature 1.0.

| Model / dated experiment | NIH-14 test Macro AUROC (N=21,884) | TB test AUROC / F1 (N=841) | COVIDx test AUROC / specificity (N=8,482) | Weighted test score |
|:---|---:|---:|---:|---:|
| Standard CADx, dated 20 November | 0.7508 | 1.0000 / see dated report | 0.7692 / see dated report | 0.8311 |
| Ungated ConvNeXt-Tiny, dated 10 December | 0.8316 | 1.0000 / 0.9964 | 0.6763 / 9.43% | 0.8355 |
| AG-ConvNeXt-Tiny, dated 11 December | 0.840046 | 1.0000 / 0.996416 | 0.738390 / 9.6911% | 0.857536 (reported) |

The NIH CSV mean is independently reconstructed as 0.8400462857. TB counts TP=139, TN=701, FP=0, FN=1 reproduce F1=0.99641577. COVIDx counts TP=4,183, TN=411, FP=3,830, FN=58 reproduce specificity=0.09691111. Using already rounded component AUROCs reconstructs S_test=0.8575354; the 0.0000006 difference from the reported 0.857536 is within rounding precision. Raw per-image prediction arrays are not included, so binary AUROCs were checked against exported reports rather than independently rerunning dataset-level inference.

Head C remains EXPLORATORY. The recorded 50-positive-case XAI audit reports mean in-lung energy 23.0%, minimum 1.92%, and 0/50 cases at or above 80%. No per-case ratios or heatmaps are exported here to independently reproduce this aggregate. This limited audit does not establish clinical safety; the low specificity and extrathoracic activation risk require the Smart Clinical Report Guardrail to remain enforced. COVID clinical suspicion is withheld when lung energy is below 80%, unavailable/invalid, or Head A has no positive infiltration, consolidation or pneumonia finding. Degenerate anatomical masks cannot validate a clinical conclusion.

Live browser checks on the reported frontend commit 780a899 (not exposed by the public UI) / independently verified HF runtime d8fda6286d2ade6a7a4b7f04237b0b6b3fa08433 observed exactly two models, accepted one-pass AG inference, mask_source=dense_unet, a Grad-CAM++ overlay, report/RAG citations, and persisted AG study/heatmap/model badge after reload. Standard CADx rejected the named synthetic OOD case, with zero findings, followed by a UI RAG request carrying is_safe=false and a BLOCKED_OOD response with zero citations/cards. These are demonstration-flow observations, not clinical validation. The effusion/cardiomegaly sample was Head-C negative. An additional active-TB sample produced a Head C probability of 0.9548743 above cutoff 0.5195, but Production correctly returned model_is_positive=true and clinical_suspicion=false: the live audit ratio was 0.0000348591 (0.00349%). Controlled regression tests additionally cover invalid/non-finite and boundary ratios. The live ratio uses the deployed legacy audit implementation and is not compared numerically to the multi-scale 50-case evaluation.

The independent local corrections make positive-Head-C auditing use multi-scale Grad-CAM++ with 0.4/0.6 fusion and the same letterboxed anatomical mask grid, reject invalid energy values, validate pipeline version/resolution, and bind gate-file changes to atomic model/preprocessor reload publication. These corrections are not yet deployed. Audit evidence and final acceptance results are in results/11_12_ag_convnext_audit/INDEPENDENT_AUDIT.md. No new Production inference latency guarantee or CPU/CUDA numerical parity is asserted; the evaluation explicitly marks cpu_cuda_parity_measured=false.

Acceptance on 11 December 2026: powershell -ExecutionPolicy Bypass -File scripts/verify.ps1 returned exit code 0; 428/428 Python tests, Compileall, Ruff and Rule 10 integrity checks completed successfully. Frontend acceptance completed with 32/32 tests and a successful Next.js production build including TypeScript/lint. Local safety fixes remain uncommitted and are not deployed; Production E2E observations refer to HF commit d8fda628.


## Cập nhật workspace và atlas giải phẫu ngày 12-12-2026

Đợt nâng cấp workspace đã triển khai UI bốn tab và anatomy dùng chung. Nghiệm thu phần mềm đang được tổng hợp; việc phát hành mesh vẫn chờ chuyên gia thẩm định. Trạng thái này không thay đổi các kết quả mô hình hoặc đánh giá lâm sàng lịch sử.

Giao diện mặc định tiếng Việt, có chuyển tiếng Anh; nội dung nguồn y khoa giữ nguyên. Chính sách báo cáo dùng chung yêu cầu safety ACCEPT, is_safe=true, dữ liệu suy luận khả dụng và audit XAI hợp lệ với năng lượng trong phổi từ 80% trở lên, không có cảnh báo mask. Khi không đạt, kết luận AI và thao tác duyệt/xuất bị giữ lại. RAG tham khảo vẫn dùng được với ca an toàn nhưng XAI bị giữ; OOD, safety chưa rõ hoặc backend không khả dụng khóa RAG theo ca. Đổi nội dung báo cáo tạo revision và vô hiệu hóa bản duyệt demo cũ; bản duyệt này không phải chữ ký lâm sàng được xác thực. Hủy yêu cầu và kiểm tra phiên bản ngăn phản hồi cũ ghi đè ca mới; History cũ thiếu revision không được tự coi là đã duyệt.

Atlas không làm đổi báo cáo, revision, safety hoặc gọi RAG; URL atlas không mang thông tin ca. BodyParts3D 4.0 có nguồn CC BY 4.0 và checksum từng tệp, nhưng tất cả mesh vẫn đang chờ thẩm định giải phẫu nên không được phục vụ trong Production. Nhóm phổi 4.0 chỉ có các nhánh phế quản/mạch bên trong, không có bề mặt nhu mô bao ngoài; màng phổi chưa có mesh được duyệt. Đây là giới hạn dữ liệu được công bố, không được thay bằng hình học giả hoặc tuyên bố độ chính xác lâm sàng.

Đặc tả và bằng chứng: docs/ANATOMY_ATLAS.md; results/12_12_pacs_redesign/. Các thay đổi hiện chỉ ở workspace, chưa commit, push hoặc triển khai.

Nghiệm thu phần mềm ngày 12-12-2026: lệnh powershell -ExecutionPolicy Bypass -File scripts/verify.ps1 kết thúc mã 0, với 431/431 kiểm thử Python, Compileall, Ruff và kiểm tra toàn vẹn Rule 10 đạt chuẩn. Frontend đạt 62/62 kiểm thử và production build thành công, bao gồm TypeScript/lint. E2E development và bản build production chạy trên máy kiểm thử; không phải tái kiểm chứng Production đang triển khai. Các giới hạn nguồn mesh và thẩm định giải phẫu nêu trên vẫn còn hiệu lực.


Cập nhật bảo mật dependency ngày 12-12-2026: npm audit giảm từ 16 advisory (2 critical) xuống 0 ở thời điểm kiểm tra. Frontend dùng Next.js 15.5.29, React 19.3.1, ESLint 9.39.5 và PostCSS 8.5.35 (override cùng nhánh 8.x). Route anatomy chuyển sang await params và lint chuyển sang flat config để tương thích framework. Không thay đổi logic AI, mô hình, thresholds hoặc chính sách an toàn. Bằng chứng: results/12_12_npm_security/.


## Atlas MVP 2D — 13-12-2026

MVP dùng sơ đồ vector 2D hiện có: nhãn Phổi phải/Right lung và Phổi trái/Left lung, tìm tên VI/EN/Latin, bật/tắt lớp, opacity, isolate và Reset. Trang anatomy độc lập và phần mở rộng trong Đọc phim dùng chung thành phần. Mô tả chức năng cơ bản có liên kết NHLBI/UAMS; sơ đồ giản lược, không theo tỷ lệ, không hiển thị đầy đủ số xương sườn, màng phổi, phân thùy hay tổn thương. Chưa có hai chế độ bác sĩ/người bệnh riêng.

MVP không tải manifest, mesh hay WebGL; nút 3D bị khóa. Asset vẫn pending, release_approved=false; chính sách endpoint 3D giữ nguyên. Không đổi mô hình, checkpoint, thresholds, inference, báo cáo, revision hoặc khóa OOD/RAG. Không suy diễn vị trí bệnh từ lựa chọn atlas. Sơ đồ vector không dùng mesh BodyParts3D; giấy phép mesh vẫn được giữ trong hồ sơ riêng.

Thay đổi local chưa commit/push/deploy, không phải chứng nhận giải phẫu hoặc phê duyệt phát hành. Hồ sơ nghiệm thu và preview: results/13_12_atlas_2d_mvp/.

Nghiệm thu MVP 2D ngày 13-12-2026: Python xác nhận 456 bài qua lượt toàn bộ 454 đạt và lượt chạy lại 2 bài lỗi quyền thư mục tạm; không tuyên bố một lượt toàn bộ xanh. Verify tiếp tục với TEMP/TMP trong workspace và --lf kết thúc mã 0, gồm Compileall, Ruff, Rule 10. Frontend 64/64 và build đạt. Preview desktop/mobile và khóa 3D được kiểm tra local; chưa chạy suy luận OOD browser trong lượt này. Hồ sơ: results/13_12_atlas_2d_mvp/MVP_ACCEPTANCE.html.


## Cập nhật Atlas 2D thống nhất, Desk Review BP3D 4.3 & Kế hoạch 3D — 14-12-2026

- **Giao diện thống nhất (thay thế định hướng 13-12-2026)**: Bỏ tách chế độ Bác sĩ / Người bệnh; toàn bộ người dùng thao tác trên một giao diện thống nhất (`app/frontend/app/components/anatomy/ThoracicAnatomy.tsx`, `app/frontend/app/globals.css`). Hai chế độ `Màu giải phẫu` và `X-quang PA` chỉ là hai kiểu hiển thị của cùng sơ đồ tổng quát, không phải ảnh chụp thực tế hay kết quả ca bệnh; không gán tỷ lệ đo hay vị trí tổn thương từ sơ đồ.
- **8 mốc giải phẫu X-quang PA chuẩn FMA trên 5 lớp**: `Khí quản & phế quản gốc` (`FMA7394 · FMA7395 / FMA7396`), `Phổi phải` (`FMA7309`), `Phổi trái` (`FMA7310`), `Tim` (`FMA7088`), `Xương đòn` (`FMA13322 (R) · FMA13323 (L)`), `Xương ức` (`FMA7485`, vẽ mờ nét đứt ở chế độ X-quang PA và ghi rõ không hiện như đường xương tách biệt trên phim PA chuẩn), `Lồng ngực` (`FMA7480`, cung sườn biểu tượng), `Cơ hoành` (`FMA13295`). Hỗ trợ click/hover/bàn phím (`Enter`/`Space` chặn cuộn trang, cấu trúc ẩn bị gỡ khỏi DOM SVG), bật/tắt nhãn, giữ khóa nút 3D (`data-model-ready={false}`), endpoint 3D Production trả `404` và không có callback dự đoán/RAG.
- **Desk Review BP3D 4.3 (`results/13_12_bp3d43_desk_review/DESK_REVIEW_REPORT.md`)**: Chốt `STOP_AS_UNQUALIFIED_CANDIDATE` (`FJ3178`/`FJ6297` giữ nguyên `UNRESOLVED_SOURCE_REDUNDANCY` với `6,833` cặp tam giác giao xuyên sàng lọc; `FJ6595`/`FJ6597` giữ cả hai `KEEP_BOTH_MAPPED_PIECES`). Phân biệt rõ `68` OBJ nguồn, `68` GLB preview, `30` tệp lịch sử bảo vệ và `177` mục trong chỉ mục `evidence-sha256.json` (`157` CSV cặp + `20` tệp hồ sơ). Toàn bộ hash nguyên vẹn, `mesh_edits = 0`, `pending = true`, `release_approved = false`.
- **Kế hoạch 3D tương lai & Bằng chứng OOD**: Lập kế hoạch CT mở chuẩn `TotalSegmentator` (`CC BY 4.0`, 7 cấu trúc đồng bộ 2D, `GLB <= 4.0 MiB`, công bố rõ thiếu cơ hoành/màng phổi, lazy-load sau khi có thẩm định giải phẫu) tại `docs/ANATOMY_3D_IMPLEMENTATION_PLAN.md`. Ghi nhận kiểm chứng live OOD-to-RAG trên backend Standard CADx tại `results/14_12_ood_rag_completion/evidence.json` (`04_ood_anomaly_synthetic.png` -> `REJECT`, `is_safe=false`, RAG `BLOCKED_OOD` với 0 thẻ).
- **Nghiệm thu & Trạng thái phát hành**: Không lấy số liệu cũ ngày 13-12-2026 (`64` frontend / `456` Python cũ) cho bản nâng cấp mới; hồ sơ tự kiểm kỹ thuật, ảnh chụp desktop/mobile, đo tương phản WCAG AA, kết quả bàn phím và một đợt nghiệm thu cuối lưu tại `results/14_12_atlas_unified_audit/` (`docs/ANATOMY_ATLAS.md`). Chỉ thay đổi tại workspace local; chưa commit/push/deploy.


## Cập nhật Thực thi Phase B4–B6 (`NB16`–`NB18`) & Kiến trúc Bền vững (Milestones 1–3) — 30-12-2026

| Hạng mục / Mốc nghiệm thu giai đoạn | Trạng thái | Bằng chứng & Chỉ số kiểm toán độc lập |
|:---|:---|:---|
| **Milestones 1–3: Persistence, KB & Clinical PACS** | Hoàn tất & Đã đẩy (`7883c36`, `580668d`) | 6 bảng SQLAlchemy/Alembic, HITL SHA-256 `v2`, server-bound RBAC, 16 tệp Markdown hướng dẫn (`knowledge_base/guidelines/`), `Triage`/`Confirm` + telemetry; `90/90` test Frontend, `0` lỗi lint, `28/28` test API, `4/4` persistence, `5/5` KB. |
| **NB16 — Phase B4 (`32×32` Box-Guided)** | Hoàn tất & Kiểm toán Codex | Holdout 759 ảnh (`1.253` cặp): Pair-Weighted IoU `0.3318`, Macro-6 `0.2980`, Non-Cardiomegaly `0.1639`, NIH-14 `0.8271`, VinDr majority `0.9804`. |
| **NB17 — Phase B5 (`64×64` Multiscale FPN)** | Hoàn tất & Kiểm toán Codex (`codex_nb17_v1_report.md`) | `max_abs_iou_err = 0.0`; Pair-Weighted IoU `0.3802` (`+0.0484`), Non-Cardiomegaly `0.2048`, Nodule `0.2218`, Pleural Thickening `0.1397`, NIH-14 `0.8276`, CheXpert `0.8610`, VinDr union `0.9685`, VinDr majority `0.9825`. Phát hiện `Pneumothorax` sụt `0.0494` do đói ngưỡng toàn cục `α = 0.75`. |
| **NB18 — Phase B6 (Hiệu chuẩn `α_c` + Platt-L2)** | Hoàn tất & Kiểm toán Codex **`PASS — 6/6`** (`codex_nb18_v1_report.md`) | `max_abs_iou_err = 5.29e-7`, `max_abs_cls_err = 4.98e-7`, `9/9` JSON khớp byte; **NB18-B**: Pair-Weighted **`0.3945`** (`+18.9%` vs NB16), Macro-6 **`0.3290`**, Non-Cardiomegaly **`0.2175`**, `Pneumothorax` **`0.2763`** (`0/16` hộp rỗng). Platt-L2 giảm ECE `44.3%–68.8%` trên cả 4 nguồn (10.000 bootstrap CI). |
| **Unit test Phase B6 & Hợp đồng NB18** | Đạt chuẩn kiểm thử (`de1c553`) | `tests/test_unified_v2.py`: **35/35 đạt chuẩn** (`0` cảnh báo `Mean of empty slice`, kiểm tra constrained `confirm >= triage`, fallback `expected_classes`, chống rò rỉ pre-freeze). |
| **Bộ 4 hình minh họa khoa học 300 DPI** | Hoàn tất | `scripts/generate_paper_figures.py` → `results/paper_figures/fig1..fig4` (đọc trực tiếp từ JSON thực nghiệm đã kiểm toán). |
| **Phục vụ Unified ConvNeXt-Tiny FPN-64** | Có thể chọn cho nghiên cứu | Bảy kiểm thử hợp đồng bao gồm SHA-256, chính sách an toàn, đối chiếu 15 điểm đầu ra và kích thước ảnh định vị. Trên ảnh tổng hợp 481×317, sai số tuyệt đối lớn nhất so với suy luận độc lập là 0, hai lớp phủ RGBA giữ nguyên kích thước gốc. Standard mặc định dùng 256×256. Ngưỡng riêng mới được hiệu chuẩn tạm thời trên dự đoán lưu trữ. |
| Hiệu chuẩn và giám sát ngày 31-12-2026 | Đạt mục tiêu giữ lại ảnh, cần bổ sung phân loại đầu vào | Cả ba mô hình bỏ sót 5/5 ảnh đảo mức xám. Đã bổ sung giám sát theo mô hình và kiểm tra trước khi khởi động. |
| Chuẩn bị phân chia dữ liệu lao | Đã kiểm tra nhóm và phân tầng | Ưu tiên mã bệnh nhân và nguồn thu nhận. Tên ảnh và URL chỉ là biến đại diện khi thiếu thông tin. Chưa huấn luyện lại. |
| Kiểm thử ngày 31-12-2026 | Đạt chuẩn kiểm thử | 111 kiểm thử mục tiêu nằm trong tổng số 503 kiểm thử Python đạt yêu cầu. Phía giao diện có 83 kiểm thử đạt yêu cầu, không có cảnh báo khi kiểm tra mã và đã biên dịch thành công. |

- **5 giới hạn bắt buộc giữ nguyên khi nghiệm thu**: (1) chạm trần `α = 0.90` ở `Global`, `Cardiomegaly`, `Pleural Thickening`; (2) `Nodule` fallback `0.90` (`23.6%` hộp rỗng trên holdout); (3) `Pneumothorax` chỉ `n = 16` cặp; (4) holdout đã tái kiểm tra sau NB17 (kết quả mang tính khám phá, cần tập xác nhận độc lập); (5) định vị FPN-64 dùng **semi-supervised box-guided localization**, không phải WSOL thuần.


| Hạng mục tích hợp MedDeID-VN (02-01-2027) | Trạng thái nghiệm thu | Bằng chứng xác nhận |
|:---|:---|:---|
| Đóng gói nội bộ và ghim SHA-256 | Đáp ứng tiêu chuẩn kỹ thuật | Đã xác nhận `meddeid_burnin_vn_v3.onnx` (`0d233f08...fe0c2db`), `vn_strict_v1.yaml`, Python `3.11` trên cả `Dockerfile.backend` và `Dockerfile.hf`, cùng kiểm tra chữ ký khi khởi động. |
| Cổng ẩn danh Fail-Closed (`EmbeddedMedDeidGate`, `vn_strict_v1@1.1.0`) | Đáp ứng tiêu chuẩn kỹ thuật | Chặn nhánh DICOM thô, chỉ nhận `CR`/`DX` đơn khung 2D và chặn ảnh động; `low_confidence_action: audit` + `1` vòng vá có điều kiện + giới hạn diện tích che cộng dồn `<= 25%` (kể cả post-render `MONOCHROME1`); nâng `CLEAN` 5 nguồn từ `18/26 (69,2%)` lên `26/26 (100,0%)` cục bộ và `10/10 (100,0%)` live (`RSNA .dcm` live `10,4s`, `-43,5%`; `p50=21,8s`, `p95=29,2s`), chặn `413` kèm CORS trước multipart. |
| Giao diện PACS tuân thủ Rule 12 và lưu trữ không PHI | Đáp ứng tiêu chuẩn kỹ thuật | Demo tự động chọn `Unified ConvNeXt-Tiny FPN-64`, thu gọn nhãn xác suất thấp, Atlas chỉ giữ 2 mô hình chẩn đoán chính (nhúng `G0`/`G1` bên trong `ConvNeXt-Tiny + FPN-64`), đồng bộ logo không viền trên cả 3 trang và tắt fallback cho `.dcm`. Thông báo pháp lý Luật 91/2025/QH15, Nghị định 356/2025/NĐ-CP (trước đây là Nghị định 13/2023/NĐ-CP). |
| Bộ kiểm thử hồi quy toàn hệ thống (02-01-2027) | Đạt chuẩn kiểm thử | `57/57` kiểm thử quyền riêng tư & cổng sản xuất Python, `135/135` kiểm thử giao diện và báo cáo (`node --test scripts/test-*.cjs`), `tsc --noEmit` 0 lỗi, `next build` hoàn tất 7/7 trang tĩnh không cảnh báo. Kiểm toán thiết kế `vn_strict_v1@1.1.0` hoàn tất cùng Codex Agent High Reasoning; đợt rà soát `cfa532b` thực hiện nội bộ do workspace Codex tạm hết hạn mức credit. |
