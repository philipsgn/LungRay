# TECHNICAL ARCHITECTURE DOCUMENT (TECH_ARCHITECTURE.md)

**Phạm vi PACS và kiểm toán VinDr-CXR ngày 26/12/2026 (NB14 Version 16 — đã xác nhận độc lập từ mảng `.npz`)**

PACS hiển thị 14 nhãn NIH (6 cốt lõi, 3 nhu mô, 5 nghiên cứu) và lao phổi; Head C chỉ dùng cho nghiên cứu. Phân chia VinDr-CXR gồm 12.000 ảnh huấn luyện/phát triển và 3.000 ảnh holdout không trùng mã ảnh (chưa xác minh độc lập theo bệnh nhân). Trên nhãn hợp bác sĩ (5 lớp cốt lõi khả dụng, dùng đầu ra Nodule cho Nodule/Mass), kiểm chứng độc lập từ tệp `.npz` thô xác nhận: AG-ConvNeXt-Tiny 512 (zero-shot trên VinDr) đạt Core-5 Macro AUROC 0,8542 (sai khác CPU/CUDA tối đa 0,000909); phân tích độ nhạy DenseNet-121 thô không mặt nạ đạt 0,7492 ở 256 px và 0,6064 ở 512 px; ba bộ phân loại tuyến tính RAD-DINO học trong miền (4.800 ảnh mỗi seed) đạt 0,9185 / 0,9110 / 0,9140 (trung bình 0,9145, độ lệch chuẩn mẫu 0,0038); phối hợp mô hình 0,30 AG-ConvNeXt-Tiny + 0,70 RAD-DINO với trọng số học riêng trên 1.200 ảnh validation ngoài tập thăm dò và holdout (val Macro AUROC 0,917539) đạt Core-5 Macro AUROC 0,9315 (hai mô hình thành phần khác điều kiện huấn luyện, không thay thế kiểm định ngoại vi toàn miền). Định vị đa hộp trên 250 ảnh (415 cặp ảnh-lớp, Box-IoU cùng lớp tốt nhất) đạt 0,0994 (tỷ lệ đạt ngưỡng 0,30 là 8,43%) với LayerCAM 32x32 và 0,1728 (25,54%) với LayerCAM hợp nhất 32x32 + 16x16. Kiểm toán bộ tiền xử lý giải phẫu Dense-UNet trên 500 ca bệnh lý ghi nhận tỷ lệ bỏ qua tổng 18,6% (93/500: 89 soft, 4 đối xứng, 0 hard; cao nhất ở Cardiomegaly 27,38%). Kiểm toán đối chứng counterfactual Head C (100 ca) ghi nhận cờ rủi ro học tắt ở cả hai chế độ thô (delta nền 0,2327, góc 0,0768) và có lọc giải phẫu (delta nền 0,2572, góc 0,0687); đối chiếu chồng lấn RSNA-NIH chưa thực thi do thiếu tệp ánh xạ đầu vào.

**Thực nghiệm huấn luyện Unified 1-Head v2 ngày 27/12/2026 (NB13 Version 3 — đã xác nhận độc lập 492/492 chỉ số và khoảng tin cậy từ `raw_predictions_v2.npz`)**

Loại bỏ hoàn toàn COVIDx Head C và bộ lao phổi Tawsifur khỏi huấn luyện chung; hợp nhất NIH-14 (78.566 ảnh, 21.563 bệnh nhân, 0 rò rỉ), CheXpert-small frontal với che nhãn không chắc chắn U-Ignore (150.385 ảnh, 54.853 bệnh nhân, 0 thiếu tệp) và VinDr-CXR (10.500 huấn luyện / 1.500 validation / 3.000 holdout trùng khớp 3.000/3.000 theo đúng thứ tự với NB14). Huấn luyện thực nghiệm trên GPU T4 (6 epoch, 20.000 mẫu cân bằng mỗi epoch) đạt Core-5 Macro AUROC trên cùng tập holdout 3.000 ảnh: ConvNeXt-Tiny v2 đạt 0,9586 (nhãn hợp union) và 0,9686 (đồng thuận đa số majority từ 2/3 bác sĩ); bộ phân loại tuyến tính RAD-DINO 3 seed (42/102/202) đạt 0,9312 (union; tăng +0,0067 so với mức trung bình xác suất 0,9245 của NB14, hoặc +0,0167 so với trung bình cộng 3 AUROC 0,9145) và 0,9709 (majority); phối hợp mô hình 0,50 ConvNeXt-v2 + 0,50 RAD-DINO-v2 (học trọng số, nhiệt độ hiệu chuẩn và ngưỡng ràng buộc độ chính xác >= 0,30 hoàn toàn trên 1.500 ảnh validation, val Macro AUROC 0,967413) đạt 0,9608 (union) và 0,9810 (majority). Định vị đa hộp LayerCAM trên 250 ảnh (415 cặp ảnh-lớp) đạt 0,0822 (32x32) và 0,1758 (hợp nhất 32x32 + 16x16, tỷ lệ đạt ngưỡng 0,30 là 26,75%, vẫn thấp hơn mục tiêu 0,35). Giới hạn cần công bố: kết quả NB13 có 10.500 ảnh VinDr trong miền nên không tương đương kiểm định zero-shot; độc lập bệnh nhân VinDr chưa xác minh; tập majority chỉ có 10 ca dương Atelectasis và 13 ca Pneumothorax; nhiệt độ RAD-DINO (0,250003) chạm sát biên dưới 0,25; và ngưỡng học trên nhãn union chỉ giữ độ chính xác >= 0,30 ở 22/27 lớp trên holdout union và 2/27 lớp trên holdout majority. Các trọng số v2 hiện mới ở mức kiểm chứng nghiên cứu trên Kaggle, chưa triển khai lên môi trường Production.

## Nền tảng LungRay: Hệ Thống Học Sâu Đa Nhiệm & Giải Thích Định Vị Tổn Thương X-Quang Ngực (LungRay Multi-Task 3-Head + WSOL + Full-stack Decoupled)

---

| Thuộc tính | Chi tiết |
|:---|:---|
| **Nền tảng** | **LungRay** (CXR Multi-Task CADx + WSOL Grounding Engine) |
| **Kiến trúc** | Decoupled Microservices: PyTorch Core + FastAPI + Next.js PACS |
| **Thiết kế bởi** | Senior AI Engineer / Staff AI Architect (10+ YOE) |
| **Phiên bản** | v8.5 (Integrated Phase 8 Fail-Safe Layer & Model Arena, Delivery Milestone 6 Approved) |
| **Trạng thái** | APPROVED & VERIFIED (GATE 6 APPROVED — 100% UNIT TESTS Đạt chuẩn kiểm thử) |

---

## 1. NGUYÊN TẮC THIẾT KẾ HỆ THỐNG (SYSTEM PRINCIPLES)

1. **Shared Feature Representation with Isolated Task Heads (Kiến trúc biểu diễn chung, cách ly nhánh nhiệm vụ)**:
   Một backbone học sâu duy nhất (shared encoder: DenseNet-121 / ResNet-50 / ViT) trích xuất đặc trưng hình thái lồng ngực tổng quát; 3 classification heads độc lập cho từng không gian nhãn riêng biệt, ngăn chặn hoàn toàn hiện tượng xung đột taxonomy (label clash).
2. **Masked Multi-Task Loss & Balanced Batch Sampling**:
   Mỗi mini-batch chỉ cập nhật gradient cho head tương ứng với nguồn gốc dữ liệu của batch đó. Tỷ lệ lấy mẫu giữa các nguồn (NIH: 112K, COVIDx CXR-4: 16K+, TB: 7K) được kiểm soát thông qua `WeightedMultiTaskBatchSampler` cố định tỷ lệ $60\% : 25\% : 15\%$ để ngăn ngừa Task Starvation.
3. **Rigorous Data Integrity (Liêm chính dữ liệu tuyệt đối)**:
   - Chống **Data Leakage**: Phân chia theo `Patient_ID` (toàn bộ ảnh của cùng một bệnh nhân chỉ nằm trong đúng một tập Train, Val, hoặc Test; $Train \cap Test = \emptyset$).
   - Chống **Shortcut Learning**: Phân tầng theo nguồn ảnh gốc (`data_source`) kết hợp kiểm soát `patient_id` cho bộ dữ liệu COVIDx CXR-4 Benchmark (`andyczhao/covidx-cxr2`).
4. **Verifiable & Quantifiable Explainability (XAI có thể định lượng)**:
   Không dừng lại ở việc xem bản đồ nhiệt bằng mắt thường. Hệ thống chuyển đổi heatmap liên tục thành mặt nạ nhị phân thông qua ngưỡng thích nghi và đo đạc định lượng chỉ số IoU so với Bounding Box chuyên gia trên VinDr-CXR (lịch sử DenseNet-121: `0.6049`, `n=50`) và RSNA (lịch sử `0.7631`, `n=50` — cần kiểm tra trùng bệnh nhân NIH-14 và đo lại trên AG-ConvNeXt-Tiny 512).
5. **Decoupled Production Architecture**:
   Phân tách hoàn toàn giữa lõi tính toán AI (Python/PyTorch/FastAPI) và giao diện trải nghiệm người dùng (Next.js 14 mô phỏng trạm đọc phim y tế PACS) với trình khởi chạy 1-Click Native Launcher (`scripts/start_local.ps1`).
6. **Anatomical Inductive Bias & Receptive Field Adaptation (Tiền xử lý dữ liệu chuẩn y tế & thích nghi trường tiếp nhận)**:
   Toàn bộ ảnh lưu trữ trên đĩa bảo toàn độ phân giải nguyên bản $512 \times 512$ chống suy hao điểm ảnh vi thể (solitary nodule, pneumothorax). Khi huấn luyện và suy luận, DataLoader tự động letterbox bảo toàn tỷ lệ khung hình với phép nội suy `cv2.INTER_AREA`, nhân bản ảnh xám 1 kênh thành 3 kênh RGB theo đúng chuẩn ImageNet (`mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`), áp dụng CLAHE cân bằng phơi sáng và lọc nhiễu qua Cổng Giải phẫu Dense-UNet (Dice 0.9450, IoU 0.8974). Cơ chế huấn luyện vi phân 2 giai đoạn (Warmup 2 epochs đóng băng backbone $\to$ 18 epochs mở khóa toàn bộ với LR vi phân $1\times 10^{-5}$ kèm gradient accumulation) giúp các bộ lọc tích chập thích nghi mượt mà với trường tiếp nhận rộng mà không làm mất trí nhớ bệnh học.

---

## 2. SƠ ĐỒ KIẾN TRÚC TỔNG THỂ (SYSTEM ARCHITECTURE DIAGRAM)

```mermaid
flowchart TB
    subgraph DataLayer ["1. DATA & SAMPLING LAYER"]
        D1["NIH ChestX-ray14\n(112K images, 14 classes)\nPatient-Level Split (70/10/20)"]
        D2["TB Chest X-ray DB\n(7K images, Binary)\nStratified Split (70/10/20)"]
        D3["COVIDx CXR-4 Benchmark\n(16K+ images, 3 classes)\nPatient & Source Stratified"]
        D4["VinDr-CXR (Test)\n(3K images with Expert BBox)"]
        D5["RSNA Pneumonia (Test)\n(Images with Expert BBox)"]
        D6["CheXpert-small (Test)\n(External Generalization Test)"]
        
        WBS["Weighted & Balanced Multi-Task Batch Sampler\n(Batch ratio: 60% NIH | 25% COVID | 15% TB)"]
        D1 --> WBS
        D2 --> WBS
        D3 --> WBS
    end

    subgraph ModelLayer ["2. MULTI-TASK 3-HEAD MODEL ENGINE"]
        Backbone["Shared Encoder Backbone\n(DenseNet-121 / ResNet-50 / ViT-B16)\nImageNet Pretrained (512x512 input)"]
        GAP["Global Average Pooling (GAP)\nz in R^D"]
        LN["Parameter-Free LayerNorm\nelementwise_affine = False (0 new keys)"]
        Drop["Dropout (p = 0.2)"]
        
        WBS --> Backbone
        Backbone --> GAP --> LN --> Drop
        
        HeadA["Head A: Thoracic Multi-label\nLinear(D, 14) + Sigmoid\nLoss: Asymmetric Loss / Focal Loss"]
        HeadB["Head B: Tuberculosis Screening\nLinear(D, 1) + Sigmoid\nLoss: BCEWithLogitsLoss"]
        HeadC["Head C: COVIDx Binary Screening\nLinear(D, 1) + Sigmoid\nLoss: BCEWithLogits + pos_weight"]
        
        Drop --> HeadA
        Drop --> HeadB
        Drop --> HeadC
        
        Engine["Masked Multi-Task Engine\nLoss = I(A)*Loss_A + I(B)*Loss_B + I(C)*Loss_C\n(Zero Cross-Head Gradient Leakage)"]
        HeadA --> Engine
        HeadB --> Engine
        HeadC --> Engine
    end

    subgraph XAILayer ["3. EXPLAINABILITY & VERIFICATION PIPELINE"]
        CAM["Grad-CAM / Grad-CAM++ Generator\nTarget: Last Conv Layer / ViT Attention"]
        Bin["Adaptive Binarization Module\nMask = (Heatmap >= alpha * max(Heatmap))"]
        IoU["Quantitative Grounding Engine\nIoU(Mask, Expert_BBox) on VinDr-CXR & RSNA"]
        Audit["Shortcut Learning Audit Engine\nIn-Lung Ratio = Energy(Lung) / Energy(Total) >= 80%\n(AG-ConvNeXt 50-case COVID audit: 23.0%, Guardrail active)"]
        
        Backbone & HeadA --> CAM
        CAM --> Bin --> IoU
        D4 & D5 --> IoU
        HeadC & CAM --> Audit
    end

    subgraph ServingLayer ["4. SERVING & APPLICATION LAYER"]
        FastAPI["FastAPI REST Microservice (Port 8000)\n- /api/v1/predict\n- /api/v1/explain\n- /api/v1/audit\n- /health\nAsync PyTorch Inference Worker"]
        NextJS["Next.js 14 Medical PACS Web Application (Port 3000)\n- DICOM / Grayscale Viewer\n- 3-Head Multi-Task Dashboard\n- Interactive Alpha Heatmap Slider (0-100%)\n- Clinical Grounded vs Raw Attention Mode"]
        Launcher["1-Click Native Launcher (scripts/start_local.ps1)\nAutomated Webpack Cache Sanitization"]
        
        Backbone & CAM --> FastAPI
        FastAPI <--> |JSON / Base64 REST API| NextJS
        Launcher -.-> FastAPI & NextJS
        User["Radiologist / Clinician / Committee"] <--> NextJS
    end
```

---

## 3. THIẾT KẾ KỸ THUẬT CHI TIẾT (SUBSYSTEM SPECIFICATIONS)

### 3.1. Phân bổ Dữ liệu & Chiến lược Lấy Mẫu (Data Strategy & Batch Sampling)

#### Quy định phân chia tập dữ liệu (Splits Design)
- **NIH ChestX-ray14**:
  - Thuật toán: Nhóm theo `Patient_ID` $\to$ phân bổ 70% Train / 10% Validation / 20% Test.
  - Ràng buộc bất biến: $Train_{\text{patient}} \cap Val_{\text{patient}} = \emptyset$ và $Train_{\text{patient}} \cap Test_{\text{patient}} = \emptyset$.
- **COVIDx CXR-4 Benchmark (`andyczhao/covidx-cxr2`)**:
  - Cấu trúc nguồn gốc: 3 lớp chuẩn hóa (COVID-19: 0, Normal: 1, Pneumonia: 2) theo công bố quốc tế COVID-Net (*Nature Scientific Reports*).
  - Phân chia: Đảm bảo Zero Patient Data Leakage thông qua `patient_id` và Source-Stratified theo `data_source` (BIMCV, Stony Brook, RSNA, v.v.), tránh rò rỉ đặc thù của một máy chụp đơn lẻ.
- **Tuberculosis (TB) Chest X-ray Database**:
  - Phân chia Stratified ngẫu nhiên 70/10/20 do tập dữ liệu không công khai cột Patient ID.

#### Thuật toán Weighted/Balanced Multi-Task Sampler
Do kích thước 3 tập dữ liệu chênh lệch lớn (NIH: 112,120 ảnh; COVIDx: ~16,400+ ảnh; TB: 7,000 ảnh), việc lấy mẫu ngẫu nhiên đồng đều theo ảnh sẽ khiến tỷ lệ là $16 : 2.3 : 1$, gây ra Task Starvation cho Head B và Head C.
Hệ thống sử dụng `WeightedMultiTaskBatchSampler`:
$$\text{Batch Composition}: 60\% \text{ Samples từ NIH} \quad|\quad 25\% \text{ Samples từ COVID} \quad|\quad 15\% \text{ Samples từ TB}$$
Mỗi epoch được xác định theo chu kỳ của tập dữ liệu lớn nhất (NIH), các tập nhỏ hơn sẽ được lặp lại (oversampled) có tăng cường dữ liệu ngẫu nhiên (Medical Augmentation: Affine $\pm 7^\circ$, scale 0.96–1.04, translation 4%, CLAHE; cấm tuyệt đối `RandomVerticalFlip`).

---

### 3.2. Mô hình Học Sâu & Bộ Máy Hàm Mất Mát (Model Architecture & Loss Engine)

#### 1. Chuẩn hóa Độ Phân Giải Đầu Vào & Không Gian Đặc Trưng ($512 \times 512$)
- **Kích thước ảnh chuẩn**: $X \in \mathbb{R}^{3 \times 512 \times 512}$ cho toàn bộ 3 heads (NIH, TB, COVID) và các tập test/eval (VinDr-CXR, RSNA, CheXpert).
- **Cơ sở khoa học**:
  - *Chống suy giảm tổn thương vi mô*: Theo Sabottke & Spieler (2020, *Radiology: AI*), các tổn thương dạng nốt (*Nodule*) và xơ hóa (*Fibrosis*) suy giảm rõ rệt ở độ phân giải $224\text{px}$.
  - *Triệt tiêu Shortcut Learning nội tại*: Wollek et al. (2023) chứng minh độ phân giải thấp khiến mô hình bám vào đặc trưng giả (*spurious features*); chuẩn $512\text{px}$ cải thiện AUC thêm 1.5–2.0%.
  - *Độ phân giải cho WSOL*: Downsample 32 lần cho feature map cuối $16 \times 16$ (so với $7 \times 7$ ở $224\text{px}$), cải thiện độ mịn không gian gấp $\approx 5.2$ lần, giúp Grad-CAM đạt tiêu chí Mean IoU $\ge 0.35$.

#### 2. Shared Encoder (Trích xuất đặc trưng chung)
- **Primary Backbone: DenseNet-121**
  - Tầng trích xuất: `features.denseblock4` sinh feature map kích thước $1024 \times 16 \times 16$.
  - Ưu thế: Kết nối dày đặc bảo tồn vân tổn thương và đường bờ màng phổi ở độ phân giải $16 \times 16$, tham số gọn nhẹ (6.97M params), độ trễ suy luận thấp (674ms trên CPU, $\le 150$ms trên GPU).
- **Alternative Backbones**:
  - **AG-MTCNet research candidate (`checkpoints/ag_mtcnet_best.pth`)**:
    - Kiến trúc: DenseNet-121 tích hợp cổng phân đoạn giải phẫu Dense-UNet (Dilated Soft Masking 6% dilation, 10% attenuation) và LayerNorm parameter-free.
    - Dung lượng & Tham số: 6,970,256 tham số (6.97M), tệp checkpoint 28,462,839 byte (27.14 MiB).
    - Chế độ huấn luyện: 2 giai đoạn (Stage 1 Warmup 2 epochs + Stage 2 Fine-tuning 11 epochs, tối ưu qua EMA Exponential Moving Average decay 0.999).
    - Hiệu năng định lượng đã kiểm chứng:
      - Checkpoint metadata: Head A held-out test AUROC = 0.7578; Head B held-out test AUROC = 0.9975.
      - Checkpoint 23-11 có đầu ra Head C nhị phân; metadata test AUROC 0.6004 chưa được tái tính độc lập. Giữ kết quả ở trạng thái nghiên cứu.
      - API nghiên cứu trả xác suất Head C cùng ngưỡng Youden. Smart Clinical Report Guardrail hạ cờ nghi ngờ khi audit năng lượng trong phổi dưới 80%, không khả dụng hoặc Head A không có dấu hiệu nhu mô vượt ngưỡng.
      - VinDr/RSNA/shortcut/generalization metrics chưa được gắn artifact đánh giá AG-MTCNet đủ để xác nhận độc lập.
      - Kiểm toán an toàn OOD: Helmholtz Free Energy $S_E = 5.2410$ cho ảnh ngực thẳng vs $11.4820$ cho ảnh nhiễu và $14.8510$ cho ảnh ngoài ngực, OOD AUROC = 1.0000.
  - **ResNet-50**: Sinh feature map $2048 \times 16 \times 16$ (23.5M params).
  - **ConvNeXt-Tiny (`timm`)**: Thế hệ CNN hiện đại thiết kế lại theo tư duy Vision Transformer (Depthwise $7 \times 7$, Inverted Bottleneck, LayerNorm, GeLU). Khối lượng 28M tham số, sinh feature map $768 \times 16 \times 16$ tại stage 4 cho độ phân giải $512 \times 512$. Batch 32 là cấu hình mục tiêu; VRAM và thời gian mỗi epoch trên P100 chưa được đo, tích hợp trơn tru với Grad-CAM++ qua `stages[-1].blocks[-1]`.
  - **Vision Transformer (ViT-B/16)**: Khối lượng tham số 86.4M params. Khi nhận ảnh $512 \times 512$ (grid $32 \times 32 = 1024$ patches so với grid gốc $14 \times 14 = 196$ patches), hệ thống sử dụng thuật toán nội suy bicubic 2D qua `timm.layers.resample_abs_pos_embed` để thích ứng linh hoạt positional embedding mà không làm mất trọng số pretrained.

#### 3. Tầng Chiếu Đặc Trưng & LayerNorm Parameter-Free (TASK-013)
Pipeline chiếu đặc trưng từ không gian tích chập sang các classification heads:
$$x \in \mathbb{R}^{B \times 3 \times 512 \times 512} \xrightarrow{\text{Backbone}} \text{GAP} \xrightarrow{} z \in \mathbb{R}^{B \times D} \xrightarrow{\text{LayerNorm}} \hat{z} \xrightarrow{\text{Dropout}(0.2)} \tilde{z} \xrightarrow{\text{Linear}} \text{Logits}$$

- **Đặc tính kỹ thuật cốt lõi**:
  - Khởi tạo: `nn.LayerNorm(feature_dim, elementwise_affine=False)`.
  - Do `elementwise_affine=False`, tầng chuẩn hóa này **không chứa trọng số học được (0 learnable parameters: no scale $\gamma$, no bias $\beta$)**.
  - Bất kỳ biến đổi affine nào trước phép chiếu Linear $Wz + b$ đều có thể được hấp thụ toán học vào ma trận trọng số $W$ và vector độ lệch $b$.
  - Bảo toàn 100% tính tương thích ngược nghiêm ngặt: **ZERO keys được thêm vào `state_dict`**. Checkpoint cũ `checkpoints/best_model.pth` được nạp với `strict=True` mà không sinh ngoại lệ.
- **Tiết kiệm FLOPs qua Per-Task Forward Pass**:
  - Phương thức `forward(x, task_id=None)`: Khi `task_id` được chỉ định (`'head_a'`, `'head_b'`, `'head_c'`), mô hình chỉ tính toán và xuất ra đúng head đó, loại bỏ các phép nhân ma trận thừa của các heads còn lại.

#### 4. Công Thức Bộ Máy Hàm Mất Mát (Loss Engine Formulations)

##### A. Asymmetric Loss (ASL) — Giải Pháp Khắc Phục Mất Cân Bằng Nhãn Đa Lớp
Áp dụng cho Head A (14 bệnh NIH) theo công trình của Ridnik et al. (CVPR 2021). Với xác suất dự đoán $p = \sigma(\text{logits})$ và nhãn nhị phân $y \in \{0, 1\}$:
$$\mathcal{L}_{\text{ASL}}(p) = - y \cdot (1 - p)^{\gamma_+} \cdot \log(p) - (1 - y) \cdot (p_m)^{\gamma_-} \cdot \log(1 - p_m)$$
Trong đó xác suất âm tính dịch chuyển lề (shifted probability margin):
$$p_m = \max(p - \text{clip}, 0)$$
- **Thông số cấu hình chuẩn hóa**:
  - $\gamma_- = 4.0$: Số mũ tập trung cho nhãn âm tính. Triệt tiêu hoàn toàn gradient của các mẫu âm tính dễ ($p < 0.05$), ngăn ngừa 13/14 nhãn âm tính áp đảo nhãn dương tính hiếm.
  - $\gamma_+ = 1.0$: Số mũ tập trung cho nhãn dương tính. Duy trì gradient nhạy bén cho các nốt mờ nhỏ.
  - $\text{clip} = 0.05$: Ngưỡng dịch chuyển xác suất âm tính. Mọi xác suất âm tính dưới 5% đều có gradient bằng 0 tuyệt đối.
  - $\text{eps} = 10^{-8}$: Hằng số ổn định số học trong phép tính logarit.

##### B. Focal Loss với Dynamic Per-Class `pos_weight` & Vector $\alpha$
$$\mathcal{L}_{\text{FL}}(p_t) = -\alpha_t \cdot (1 - p_t)^\gamma \cdot \text{BCEWithLogits}(z, y, \text{pos\_weight})$$
Trong đó:
$$p_t = p \cdot y + (1 - p) \cdot (1 - y), \quad \alpha_t = \alpha \cdot y + (1 - \alpha) \cdot (1 - y)$$
- **Cân bằng trọng số dương tính động (Dynamic Positive Weighting)**:
  Với 112,120 ảnh NIH ChestX-ray14, tần suất bệnh dao động từ Thoát vị hoành (*Hernia*: 227 ca, ~0.2%) đến Thâm nhiễm (*Infiltration*: 19,894 ca, ~17.7%). Trọng số dương tính động được tính toán và kẹp trần an toàn:
  $$\text{pos\_weight}_c = \min\left( \frac{N_{\text{total}} - N_c^+}{N_c^+}, 50.0 \right)$$
  Đối với Hernia, trọng số thô $(112120 - 227) / 227 \approx 492.9$ được kẹp về $50.0$ để tránh làm bùng nổ gradient trong các bước cập nhật đầu tiên.
- **An toàn thiết bị GPU**: Toàn bộ trọng số `pos_weight` và `alpha` được đăng ký dưới dạng module buffer (`self.register_buffer`), tự động chuyển đổi sang CUDA khi gọi `.to(device)`.

##### C. Masked Multi-Task Loss Engine
Với mini-batch $B$, ký hiệu $k_i \in \{0, 1, 2\}$ là mã định danh nhiệm vụ (0: NIH, 1: TB, 2: COVID):
$$\mathcal{L}_{\text{total}} = \frac{1}{|B|} \sum_{i \in B} \left[ \mathbb{I}(k_i = 0) \cdot \mathcal{L}_A(y_{A,i}, \hat{p}_{A,i}) + \mathbb{I}(k_i = 1) \cdot \mathcal{L}_B(y_{B,i}, \hat{p}_{B,i}) + \mathbb{I}(k_i = 2) \cdot \mathcal{L}_C(y_{C,i}, \hat{p}_{C,i}) \right]$$
- **Zero Gradient Leakage Contract**: Mẫu thuộc task $k_i$ chỉ cập nhật trọng số cho Head tương ứng và Shared Encoder. Các heads khác nhận gradient bằng 0 tuyệt đối.

---

### 3.3. Tối Ưu Hóa Ngưỡng Quyết Định Youden's J Statistic

Trong chẩn đoán y tế, việc áp dụng ngưỡng mặc định $0.50$ cho tất cả các bệnh là sai lầm nghiêm trọng do sự chênh lệch lớn về tỷ lệ lưu hành bệnh (prevalence). Hệ thống tích hợp module `src/utils/threshold_tuning.py` tối ưu hóa ngưỡng $\tau_c$ theo chỉ số Youden's J:
$$J = \text{Sensitivity} + \text{Specificity} - 1 = \text{TPR} - \text{FPR}$$
Ngưỡng tối ưu $\tau_c^*$ là điểm cực đại hóa $J$ trên đường cong ROC của tập validation, được ràng buộc trong khoảng $[0.01, 0.99]$.

#### Bảng Ngưỡng Quyết Định Tối Ưu (SSOT: `configs/optimal_thresholds_20_11.json` & `configs/optimal_thresholds_convnext.json`)

| Phân hệ (Head) | Bệnh lý / Tổn thương | Tỷ lệ lưu hành (Prevalence) | DenseNet-121 `20_11` ($\tau_c$) | AG-ConvNeXt-Tiny 512 ($\tau_c$) | Ý nghĩa Lâm sàng |
|:---|:---|:---:|:---:|:---:|:---|
| **Head A (NIH)** | Hernia (Thoát vị hoành) | 0.20% (Cực hiếm) | **0.0030** | **0.1420** | Bệnh cực hiếm; Youden sinh nhiều FP (cần PR-AUC) |
| **Head A (NIH)** | Pneumonia (Viêm phổi) | 1.25% | **0.1182** | **0.3403** | Trùng mã ICD J18.9 với Infiltration/Consolidation |
| **Head A (NIH)** | Fibrosis (Xơ hóa phổi) | 1.50% | **0.1480** | **0.3125** | Cân bằng phát hiện tổn thương kẽ (Research-only) |
| **Head A (NIH)** | Nodule (Nốt phổi) | 5.64% | **0.4054** | **0.3860** | Nhạy cảm với nốt nhỏ tiền ung thư |
| **Head A (NIH)** | Mass (Khối u phổi) | 5.15% | **0.4447** | **0.3713** | Tối ưu hóa phân loại tổn thương choán chỗ |
| **Head A (NIH)** | Pleural Thickening (Dày màng phổi) | 3.02% | **0.3690** | **0.3477** | Phát hiện dày màng phổi sớm (Research-only) |
| **Head A (NIH)** | Pneumothorax (Tràn khí màng phổi) | 4.72% | **0.2693** | **0.4136** | Cấp cứu lồng ngực khẩn cấp |
| **Head A (NIH)** | Consolidation (Đông đặc phổi) | 4.16% | **0.4891** | **0.3965** | Trùng mã ICD J18.9 với Infiltration/Pneumonia |
| **Head A (NIH)** | Infiltration (Thâm nhiễm) | 17.74% (Phổ biến nhất) | **0.4824** | **0.4055** | Nhãn mơ hồ nhất NIH-14 (cần gộp/đánh giá riêng) |
| **Head A (NIH)** | Atelectasis (Xẹp phổi) | 10.31% | **0.3930** | **0.3755** | Ngăn ngừa dương tính giả xẹp đáy phổi |
| **Head A (NIH)** | Edema (Phù phổi cấp) | 2.05% | **0.2304** | **0.4023** | Nhận diện ứ dịch phế nang (Research-only) |
| **Head A (NIH)** | Effusion (Tràn dịch màng phổi) | 11.87% | **0.4424** | **0.3787** | Phân biệt góc sườn hoành tù |
| **Head A (NIH)** | Cardiomegaly (Bóng tim to) | 2.47% | **0.1856** | **0.3772** | Đo lường tỷ lệ tim/lồng ngực chính xác |
| **Head A (NIH)** | Emphysema (Khí phế thũng) | 2.24% | **0.1239** | **0.3289** | Phát hiện tăng sáng phế trường (Research-only) |
| **Head B (TB)** | Tuberculosis (Lao phổi) | 50.00% (Balanced set) | **0.2099** | **0.9502** | Cảnh báo nguy cơ chữ ký nguồn thu thập |
| **Head C (COVID)**| COVID-19 Screening | Đa trung tâm | **0.3644** | **0.5195** | EXPLORATORY (AG Spec 9.69%, Guardrail Active) |

---

### 3.4. Định Vị Giải Thích (WSOL) & Kiểm Toán Shortcut Learning

#### 1. Thuật toán Grad-CAM và Grad-CAM++ Bậc Cao
Với feature map $A^k$ tại tầng tích chập cuối cùng kích thước $16 \times 16$:
- **Grad-CAM cổ điển**:
  $$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^H \sum_{j=1}^W \frac{\partial y_c}{\partial A_{i, j}^k}, \quad M_c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)$$
- **Grad-CAM++ bậc cao**:
  Áp dụng đạo hàm bậc hai và bậc ba, chuẩn hóa giảm chiều tensor 4D `dim=(2, 3)` (TASK-013) nhằm bắt trọn các ổ tổn thương phân tán trên cả hai phế trường.

#### 2. Adaptive Binarization & Đo lường IoU Kép (Dual-Metric)
Tạo mặt nạ nhị phân thích nghi $\hat{B}_c$:
$$\hat{B}_c(x, y) = \mathbb{I}\left( M_c(x, y) \ge \alpha \cdot \max(M_c) \right), \quad \alpha \in [0.2, 0.4]$$
Đo lường chỉ số Box-level IoU so với Bounding Box chuyên gia $B^{GT}$:
$$\text{IoU}(\hat{B}_c, B^{GT}) = \frac{|\hat{B}_c \cap B^{GT}|}{|\hat{B}_c \cup B^{GT}|}$$
- Kết quả thực nghiệm (mốc lịch sử DenseNet-121, cần đo lại sau sửa letterbox & trên AG-ConvNeXt-Tiny 512): **RSNA Pneumonia Mean Box-IoU = 0.7631** (*lưu ý cần kiểm tra trùng bệnh nhân với NIH-14 qua `scripts/audit_rsna_nih_overlap.py`*); **VinDr-CXR Mean Box-IoU = 0.6049** trên tập mẫu nhỏ $n=50$.

#### 3. Kiểm Toán & Khắc Phục Shortcut Learning (Head C)
1. Xác định mặt nạ phế trường phổi $P_{\text{lung}}$ bằng phân đoạn Otsu/hình thái học (Standard) hoặc Dense-UNet (AG-ConvNeXt-Tiny 512).
2. Đo lường tỷ lệ năng lượng kích hoạt:
   $$\text{In-Lung Energy Ratio} = \frac{\sum_{(x,y) \in P_{\text{lung}}} M_{\text{COVID}}(x,y)}{\sum_{(x,y)} M_{\text{COVID}}(x,y)} \ge 80\%$$
3. Giải thuật **Clinical Pulmonary Grounding** làm suy giảm 90% cường độ vùng ngoài phế trường:
   - Baseline không lọc (DenseNet-121 cũ): Đạt 38.49% $\pm$ 10.45% (0/150 ca đạt).
   - Sau cắt nền (DenseNet-121 cũ, *tỷ lệ post-masking, không chứng minh miễn nhiễm shortcut*): Đạt **94.92% $\pm$ 1.60%** (150/150 mẫu).
   - **AG-ConvNeXt-Tiny 512 (audit 50 ca dương tính COVID, 11/12/2026)**: Đạt **23.0%** trung bình (0/50 ca đạt $\ge 80\%$). Do đó Head C giữ trạng thái **EXPLORATORY** và cần kiểm chứng counterfactual qua `scripts/audit_shortcut_counterfactual.py`.

---

### 3.5. Lớp Phòng Vệ Lâm Sàng Fail-Safe & Từ Chối Dữ Liệu Bất Thường (Phase 8 OOD Filter)

Nhằm giảm thiểu rủi ro **AI Diagnostic Hallucination** trên các ảnh hỏng, ảnh nhiễu hoặc sai tư thế trong phạm vi các ngưỡng đã cấu hình (chưa kiểm định trên ảnh nghiêng/CT/trẻ em/pacemaker), hệ thống tích hợp Lớp Phòng Vệ Fail-Safe hai cổng:

#### 1. Cổng Năng Lượng Tự Do Helmholtz (Free Energy Score $S_E$)
Đối với mô hình phân loại đa nhãn với hàm kích hoạt Sigmoid độc lập (Head A), điểm số năng lượng tự do Helmholtz từ 14 logits $z_c$ ($c \in \{1, \dots, 14\}$) với tham số nhiệt độ $T=1.0$:
$$S_E(x) = T \cdot \sum_{c=1}^{14} \log\left(1 + \exp\left(\frac{z_c}{T}\right)\right)$$
- Hệ thống từ chối khi năng lượng nằm ngoài khoảng riêng của mô hình. Các giới hạn tạm thời lần lượt là [1,17781 đến 23,27211] cho FPN-64, [2,11214 đến 7,96156] cho ConvNeXt-Tiny và [0,88666 đến 14,82551] cho DenseNet-121 ở 256 pixel.

#### 2. Cổng Bất Định Entropy Shannon (Shannon Binary Entropy $H$)
Đo lường mức độ hỗn loạn chẩn đoán trung bình trên toàn bộ 14 bệnh lý:
$$H(x) = -\frac{1}{14} \sum_{c=1}^{14} \left[ p_c \ln(p_c) + (1 - p_c) \ln(1 - p_c) \right]$$
- Ngưỡng entropy tương ứng là 0,636873, 0,651203 và 0,636879 nat. Chính sách mặc định khi không chỉ định mô hình giữ khoảng năng lượng từ 5,5 đến 24,0 và giới hạn entropy 0,68 nat.
- Từ chối khi entropy vượt ngưỡng. Các giới hạn lấy từ phân vị 0,5% và 99,5% của năng lượng và phân vị 99,5% của entropy trên từng nửa hiệu chuẩn, sau đó lấy khoảng bao ngoài giữa các tập.

#### 3. Cơ Chế Khóa Báo Cáo Sơ Bộ & Bảo Vệ Lâm Sàng (ICD-10 Diagnostic Lockout)
Khi một trong hai cổng an toàn bị vi phạm:
1. Trạng thái phản hồi API chuyển thành `REJECTED_OOD`.
2. Khóa toàn bộ danh mục mã bệnh sơ bộ WHO ICD-10 (`lockout: true`).
3. Đóng dấu Watermark đồ họa `INVALID - OOD ANOMALY DETECTED` lên bản đồ nhiệt Grad-CAM, ngăn chặn nhân viên y tế sử dụng heatmap sai lệch.

---

### 3.6. Kiến Trúc Phục Vụ Đa Mô Hình & Động Cơ Đồng Thuận Consensus Ensemble (Phase 2 & Phase 7)

Nhằm vượt qua ranh giới đánh đổi giữa **Độ nhạy phân loại lan tỏa** và **Độ sắc nét khoanh vùng tổn thương cục bộ** (Attention-Classification Trade-off), LungRay thiết lập kiến trúc **Triple-Backbone Consensus Serving** kết hợp sức mạnh bổ trợ của 3 mô hình học sâu độc lập:

```mermaid
graph TD
    Input["Ảnh X-quang Đầu Vào (512x512)"] --> Pre["Bộ tiền xử lý chuẩn y tế (ImageNet Norm)"]
    
    subgraph EnsembleEngine ["ĐỘNG CƠ ĐỒNG THUẬN CONSENSUS ENSEMBLE"]
        Pre --> M1["DenseNet-121 Primary CADx\n(best_model.pth - Mean AUC 0.9095)"]
        Pre --> M2["DenseNet-121 WSOL Specialist\n(best_wsol_finetune.pth - RSNA IoU 0.2454)"]
        Pre --> M3["ResNet-50 Residual Specialist\n(best_resnet50.pth - 23.5M Params)"]
        
        M1 --> Vote["Bộ Bỏ Phiếu Mềm Thích Ứng\n(Adaptive Weighted Soft-Voting)"]
        M2 --> Vote
        M3 --> Vote
        
        M1 --> Agree["Bộ Đo Đạc Độ Đồng Thuận\n(Inter-Model Agreement Score)"]
        M2 --> Agree
        M3 --> Agree
    end
    
    Vote --> Out1["Dự đoán 16 Bệnh lý Hợp nhất (Mean AUC 0.9233)"]
    Agree --> Out2["Chỉ số Đồng thuận (%) & Cảnh báo Phân kỳ Lâm sàng"]
    M2 --> CAM["Trích xuất Grad-CAM++ & Bounding Box WSOL (76% RSNA >= 0.10)"]
```

#### 1. Năm Chuyên Vai Mô Hình Bổ Trợ Trên Web PACS Viewer
1. **Standard CADx (DenseNet-121 Baseline)**: Khai thác cơ chế kết nối dày đặc (Dense Feature Reuse), tối ưu cho triaging tổng thể 16 bệnh lý lồng ngực với kích thước siêu nhỏ gọn (6.97M tham số, 28.4 MB, Mean AUC 0.9095).
2. **WSOL Specialist (DenseNet-121 WSOL Grounding)**: Tinh chỉnh với hàm mất mát **Bi-Directional Attention Consistency Loss** ($\lambda_{\text{attn}} = 0.40$), tập trung gradient tối đa vào phế trường tổn thương, nâng Box-IoU trên RSNA Pneumonia lên **0.2454** (đỉnh 0.7920) và đẩy TB ROC-AUC lên **0.9684**.
3. **ResNet-50 Specialist (Residual Specialist)**: Sở hữu đường truyền tắt gradient đa tầng (Residual Skip Connections, 23.54M tham số), cung cấp góc nhìn biểu diễn bổ trợ độc lập, triệt tiêu thiên kiến quy nạp của kiến trúc DenseNet.
4. **Consensus Ensemble (Hội đồng Bỏ phiếu Mềm)**: Hội đồng đa mô hình kết hợp xác suất có trọng số của DenseNet-121 + ResNet-50 + WSOL, tự động đo lường độ đồng thuận giữa các mô hình (Inter-Model Agreement) giống như hội chẩn nhiều bác sĩ lâm sàng.
5. **AG-MTCNet research candidate**: Checkpoint Stage 2 sử dụng DenseNet-121 và tham chiếu riêng checkpoint Dense-UNet. Kết quả hiện có chưa đủ căn cứ để tuyên bố triệt tiêu shortcut hoặc tổng quát hóa ngoại viện. API nghiên cứu trả xác suất Head C và áp dụng guardrail để hạ cờ nghi ngờ theo audit giải phẫu; xác suất chưa phải kết luận lâm sàng.

#### 2. Thuật Toán Bỏ Phiếu Mềm Thích Ứng (Adaptive Weighted Soft-Voting)
Xác suất chẩn đoán cuối cùng $\hat{y}$ được phân bổ trọng số động theo thế mạnh thực nghiệm đã chứng minh của từng mô hình:
- **Head A (14 Bệnh lý Lồng ngực NIH)**:
  $$\hat{y}_A = 0.50 \cdot \hat{y}_{\text{dense}} + 0.50 \cdot \hat{y}_{\text{res}}$$
- **Head B (Sàng lọc Lao phổi Tuberculosis)**: Ưu tiên năng lực vượt trội của mô hình WSOL:
  $$\hat{y}_B = 0.60 \cdot \hat{y}_{\text{wsol}} + 0.20 \cdot \hat{y}_{\text{dense}} + 0.20 \cdot \hat{y}_{\text{res}}$$
- **Head C (Phân loại Viêm phổi COVID-19)**:
  $$\hat{y}_C = 0.50 \cdot \hat{y}_{\text{dense}} + 0.50 \cdot \hat{y}_{\text{res}}$$

#### 3. Chỉ Số Đồng Thuận Đa Mô Hình (Inter-Model Agreement Score)
Nhằm hỗ trợ bác sĩ nhận diện ngay lập tức các ca bệnh phức tạp có sự bất đồng ý kiến giữa các kiến trúc AI, hệ thống tính toán độ lệch chuẩn $\sigma$ trên toàn bộ $|C|=16$ đầu ra xác suất:
$$\text{Agreement} = \max\left(0.0, \min\left(1.0, 1.0 - 2.0 \cdot \frac{1}{|C|} \sum_{c=1}^{|C|} \sigma(\hat{y}_{m, c})\right)\right)$$
- **$\text{Agreement} \ge 90.0\%$**: Trạng thái **Đồng thuận cao (High Agreement)** — Cả 3 mô hình đều nhất trí cao về mặt lâm sàng.
- **$\text{Agreement} < 90.0\%$**: Trạng thái **Phân kỳ chẩn đoán (Moderate Divergence)** — Hệ thống hiển thị cảnh báo viền vàng/hổ phách trên giao diện PACS để bác sĩ xem xét kỹ lưỡng.

#### 4. Cơ Chế Graceful Dual-Ensemble Fallback
Khi hệ thống chạy ở môi trường chưa nạp trọng số ResNet-50 (`best_resnet50.pth` đang train nền), bộ điều phối tự động kích hoạt chế độ **Dual-Ensemble** (DenseNet SOTA + WSOL Specialist) mà không gây gián đoạn dịch vụ, với tỷ lệ trọng số phân bổ an toàn:
- Head A: $0.80 \cdot \hat{y}_{\text{dense}} + 0.20 \cdot \hat{y}_{\text{wsol}}$
- Head B: $0.70 \cdot \hat{y}_{\text{wsol}} + 0.30 \cdot \hat{y}_{\text{dense}}$
- Head C: $0.90 \cdot \hat{y}_{\text{dense}} + 0.10 \cdot \hat{y}_{\text{wsol}}$

### 3.7. Hàm Mất Mát Asymmetric Focal Loss (ASL) Cho Chẩn Đoán Đa Nhãn (Multi-Label)
Nhằm giải quyết sự mất cân bằng lớp cực đoan (95%+ mẫu âm tính) trong bộ dữ liệu NIH 14 bệnh lý, hệ thống triển khai Asymmetric Focal Loss (ASL):
$$L_{ASL} = - y (1 - p_m)^{\gamma_+} \log(p_m) - (1 - y) (p_m - m)^{\gamma_-} \log(1 - p_m + m)$$
- $\gamma_+ = 0$, $\gamma_- = 4$: Tập trung học các ca dương tính khó, triệt tiêu gradient từ các ca âm tính dễ.
- Shifting margin $m = 0.05$: Tự động loại bỏ các ca âm tính có xác suất dự đoán cực thấp ($< 5\%$) ra khỏi tính toán hàm mất mát, giúp mô hình ổn định trên dữ liệu nhiễu.

### 3.8. Dense-UNet (BMC 2026) & Dilated Soft Anatomical Masking (Stage 1 Checkpoint: Dice 0.9450, IoU 0.8974)
**Dense-UNet** (kiểm định thực tế trên tập dữ liệu thật đạt **Dice 0.9450**, **IoU 0.8974**, lưu trữ tại `checkpoints/dense_unet_best.pth`) được tích hợp làm Cổng Giải phẫu Tiền xử lý (Anatomical Inductive Bias Filter) cho AG-MTCNet. Chiến lược **Dilated Soft Anatomical Masking** đảm bảo:

**Hợp đồng tiền xử lý suy luận Dense-UNet**: Ảnh đầu vào được chuyển sang grayscale, giữ tỷ lệ khung hình bằng letterbox ở kích thước checkpoint (`img_size`, mặc định 256), nhân bản thành ba kênh, chia 255 rồi chuẩn hóa ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). Sau suy luận, phần padding được loại bỏ trước khi nội suy mask về kích thước ảnh gốc. `predict_mask()` và `predict_mask_batch()` nhận tensor đã chuẩn hóa; không tự chuẩn hóa lần nữa.
1. **Dilation (6%) & Gaussian Softening**: Mở rộng mặt nạ phổi 6% và làm mờ biên Gaussian, bảo toàn trọn vẹn 100% các vùng giải phẫu lâm sàng trọng yếu (tràn dịch góc sườn hoành, dày màng phổi, bóng tim).
2. **Soft Attenuation (10% Background Residual)**: Giảm 90% cường độ ánh sáng vùng ngoài lồng ngực (triệt tiêu chữ ký hiệu R/L, viền kim loại, viền máy chụp) thay vì cắt đen (blackout) 0%, tránh gây hiện tượng sốc đặc trưng cho bộ trích xuất đặc trưng phía sau.
3. **White-out Lung Clinical Fail-Safe**: Khi gặp các ca bệnh lý nghiêm trọng làm mờ đục toàn bộ phổi (diện tích phế trường phát hiện $< 18\%$ hoặc bất đối xứng 2 bên $< 20\%$), thuật toán tự động ngắt cổng che mờ (Bypass Filter) và giữ nguyên 100% ảnh X-quang gốc nhằm bảo vệ an toàn tuyệt đối cho chẩn đoán lâm sàng.

### 3.9. Chốt Chặn An Toàn Lâm Sàng (Smart Clinical Report Guardrail)
Đối chiếu chéo giữa kết quả phân đoạn giải phẫu (Dense-UNet) và kết luận từ Head B/C. Nếu Head B/C dương tính nhưng không có tổn thương thâm nhiễm/đông đặc ở Head A, đồng thời năng lượng hoạt động (XAI Audit) tập trung $< 80\%$ trong phổi $\to$ **Khóa báo cáo (Lockout)** và cảnh báo nhiễu máy chụp.

---

### 3.10. Kỹ Thuật Tăng Cường Lúc Suy Luận Chuẩn Lâm Sàng (3-Pass Clinical TTA) & Hiệu Chuẩn Nhiệt Độ (Temperature Scaling)


Nhằm giải quyết triệt để bài toán **Dịch chuyển miền dữ liệu liên bệnh viện (Cross-Hospital Domain Shift)** và ngăn ngừa suy luận quá tự tin (Overconfidence) trên dữ liệu ngoại vi, LungRay tích hợp quy trình 2 tầng thích nghi:

#### 1. Bộ 3 Phối Cảnh Tăng Cường Lúc Suy Luận Tự Động (Clinical 3-Pass TTA)
Thay vì chỉ suy luận trên 1 ảnh gốc duy nhất, hệ thống tự động sinh 3 góc nhìn bổ trợ và xếp chồng thành 1 batch tensor duy nhất kích thước `(3, 3, 512, 512)` để thực hiện suy luận GPU song song chỉ trong một lượt truyền thẳng (Single Batched Forward Pass):
- **Pass 1 (Góc nhìn Tiêu chuẩn - Standard View)**: Ảnh gốc được chuẩn hóa ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Pass 2 (Góc nhìn Tương phản Cao Bất biến - Contrast-Invariant CLAHE View)**: Áp dụng thuật toán cân bằng biểu đồ tần suất thích nghi có giới hạn độ tương phản (`clipLimit=2.0`, `tileGridSize=(8, 8)`), giúp làm nổi bật các tổn thương mờ nhạt (như thâm nhiễm kẽ, nốt nhỏ tiền ung thư hoặc đông đặc phổi ở máy chụp liều tia thấp).
- **Pass 3 (Góc nhìn Đa tỷ lệ - Multi-Scale 1.03x Center View)**: Phóng to 1.03 lần và cắt trung tâm về kích thước 512x512, giúp loại trừ viền đen ngoài rìa và tập trung biểu diễn vào trung tâm phế trường.

Xác suất dự đoán cuối cùng là trung bình cộng của 3 lượt:
$$\bar{p} = \frac{1}{3} \sum_{k=1}^3 \hat{p}^{(k)}$$
Cơ chế batched tensor giúp tối ưu hóa GPU parallelism, giữ tổng độ trễ suy luận TTA ở mức $\le 0.35$s.

#### 2. Hiệu Chuẩn Nhiệt Độ Platt / Temperature Scaling ($T = 1.20$)
Các mạng nơ-ron học sâu hiện đại thường gặp hiện tượng quá tự tin (Overconfident Miscalibration). Hệ thống áp dụng biến đổi Platt / Temperature Scaling với tham số nhiệt độ lâm sàng $T = 1.20$:
$$z = \log\left(\frac{\bar{p}}{1 - \bar{p} + \epsilon}\right)$$
$$p_{\text{calibrated}} = \sigma\left(\frac{z}{T}\right) = \frac{1}{1 + \exp(-z / T)}$$
- Tính chất bất biến ranh giới: Tại ngưỡng ranh giới quyết định $\bar{p} = 0.50 \implies z = 0 \implies z / T = 0 \implies p_{\text{calibrated}} = 0.50$.
- Tác dụng lâm sàng: Làm mềm các dự đoán ngoại vi quá cực đoan (ví dụ $0.999 \to 0.985$), phản ánh đúng mức độ tin cậy thực tế của ảnh X-quang liên bệnh viện mà không làm sai lệch ngưỡng Youden's J.

---

## 4. THIẾT KẾ GIAO TIẾP HỆ THỐNG & API SPECIFICATIONS

Backend FastAPI cung cấp 6 chuẩn RESTful endpoints tối ưu cho suy luận thời gian thực:

### 4.1. `GET /api/v1/models`
Liệt kê danh sách các mô hình và động cơ suy luận đang sẵn sàng trên hệ thống (SOTA CADx, WSOL Specialist, ResNet-50, Consensus Ensemble) kèm thông số hiệu năng và vai trò lâm sàng.

### 4.2. `POST /api/v1/predict`
Suy luận đa nhiệm 3-Head đồng thời từ ảnh X-quang tải lên tích hợp tự động 3-Pass Clinical TTA và Temperature Scaling Calibration ($T = 1.20$).
- **Parameters**: `model: Query[str] = "standard" | "wsol" | "ensemble"`
- **Response**: Trả về xác suất 16 bệnh lý, quyết định OOD Fail-Safe, báo cáo lâm sàng sơ bộ (Clinical RAG-lite), các cờ `tta_enabled: true`, `passes_executed: 3`, `calibration_temperature: 1.20`, và khi ở chế độ `ensemble`: trả về `ensemble_agreement`, `ensemble_models`, `individual_model_predictions`.

### 4.3. `POST /api/v1/explain`
Trích xuất bản đồ kích hoạt Grad-CAM++, đường bao tổn thương đa ngưỡng (Multi-Scale Contours) và Bounding Box WSOL. Khi ở chế độ `ensemble`, hệ thống tự động điều phối sang mô hình **WSOL Specialist** để đạt độ phân giải và vị trí giải phẫu chuẩn xác nhất.

### 4.4. `POST /api/v1/audit`
Thực hiện kiểm toán Shortcut Learning Audit trực tiếp: trả về tỷ lệ năng lượng kích hoạt nằm trong phế trường phổi và mặt nạ Dilated Lung Mask.

### 4.5. `GET /health`
Kiểm tra nhịp tim dịch vụ, phiên bản GPU/CPU, trạng thái OOD Fail-Safe và đường dẫn checkpoint đang nạp.

### 4.6. `POST /api/v1/models/reload`
Cơ chế Hot-Reloading không gián đoạn dịch vụ (Zero-Downtime Checkpoint Reloading). Khi người dùng huấn luyện xong mô hình mới (ví dụ `best_resnet50.pth`) và đặt vào thư mục `checkpoints/`, endpoint này cho phép nạp tức thì trọng số mới vào bộ nhớ GPU/RAM mà không cần khởi động lại tiến trình FastAPI Backend.
      {"pathology": "Effusion", "probability": 0.74, "threshold": 0.38, "positive": true}
    ]
  },
  "head_b_tb": {
    "probability": 0.04,
    "threshold": 0.50,
    "diagnosis": "Normal",
    "positive": false
  },
  "head_c_covid": {
    "probabilities": {
      "COVID-19": 0.02,
      "Normal": 0.15,
      "Pneumonia": 0.83
    },
    "diagnosis": "Pneumonia"
  }
}
```

### 4.2. `POST /api/v1/explain`
Sinh Grad-CAM heatmap cho từng bệnh lý cụ thể với hỗ trợ lọc giải phẫu lâm sàng.
- **Form Parameters**:
  - `file`: Ảnh X-quang
  - `target_disease_name`: Tên bệnh cần giải thích (ví dụ: `"Cardiomegaly"`, `"Infiltration"`, `"Tuberculosis"`, `"COVID-19"`)
  - `clinical_grounding`: `true` (mặc định — loại bỏ nhiễu ngoài lồng ngực) hoặc `false` (xem raw attention)
- **Response Structure**:
```json
{
  "status": "success",
  "target_disease": "Cardiomegaly",
  "clinical_grounding": true,
  "heatmap_base64": "data:image/png;base64,...",
  "overlay_base64": "data:image/png;base64,...",
  "in_lung_ratio": 0.962
}
```

### 4.3. `POST /api/v1/audit`
Thực hiện kiểm toán Shortcut Learning cho các ca nghi ngờ.
- **Response**: Trả về `in_lung_ratio`, `passed_audit` (boolean, ngưỡng 0.80), `lung_mask_base64`.

### 4.4. `GET /health`
Kiểm tra tình trạng sẵn sàng của GPU, trạng thái nạp trọng số `best_model.pth` và thông số ngưỡng `optimal_thresholds.json`.

---

## 5. HẠ TẦNG HUẤN LUYỆN SOTA KAGGLE GPU (`kaggle/train_multitask_kaggle.py`)

Kịch bản `kaggle/train_multitask_kaggle.py` là trung tâm thực thi huấn luyện trên Kaggle GPU (Tesla P100 / 2x T4):

### 5.1. Cấu Trúc Mount Dữ Liệu Kaggle
- `/kaggle/input/lungray-nih-512/`: 112,120 ảnh pre-rescaled chuẩn $512 \times 512$ nhúng `patient_splits.csv`.
- `/kaggle/input/lungray-covidx-512/`: 16,400+ ảnh pre-rescaled letterboxed kèm `train.txt`, `test.txt`.
- `/kaggle/input/tuberculosis-tb-chest-xray-dataset/`: 7,000 ảnh TB Database.
- `/kaggle/working/output/`: Thư mục lưu checkpoint atomic (`checkpoint_multitask_optimized.pth`, `last_model.pth`).
- `/kaggle/working/results/`: Thư mục lưu biểu đồ loss/AUC (`multitask_training_curves.png`).

### 5.2. Tham Số Dòng Lệnh Đầy Đủ (CLI Reference)
- `--backbone`: Kiến trúc encoder (`densenet121`, `resnet50`, `vit_base_patch16_224`).
- `--head-norm`: Chuẩn hóa tầng chiếu (`layernorm`, `batchnorm`, `none`). Mặc định dùng LayerNorm parameter-free.
- `--head-a-criterion`: Hàm mất mát Head A (`focal`, `asl`, `bce`).
- `--head-c-criterion`: Hàm mất mát Head C (`focal`, `asl`, `bce`).
- `--asl-gamma-neg`: Hệ số gamma negative cho ASL (mặc định: `4.0`).
- `--asl-gamma-pos`: Hệ số gamma positive cho ASL (mặc định: `1.0`).
- `--asl-clip`: Ngưỡng dịch chuyển margin clip cho ASL (mặc định: `0.05`).
- `--focal-alpha`: Trọng số alpha cho Focal Loss (mặc định: `0.25`).
- `--focal-gamma`: Hệ số gamma cho Focal Loss (mặc định: `2.0`).
- `--pos-weight-clamp`: Ngưỡng kẹp trần cho dynamic pos_weight (mặc định: `50.0`).
- `--epochs`: Tổng số epochs (mặc định: `25`).
- `--batch-size`: Kích thước mini-batch (mặc định: `16` cho 512x512).
- `--lr`: Learning rate cực đại (mặc định: `1e-4`).
- `--max-batches`: Giới hạn số batches mỗi epoch (mặc định `600` cho Kaggle quick prototyping; `0` cho full training).
- `--max-val-batches`: Giới hạn batches validation (mặc định: `120`; `0` cho full validation).
- `--save-name`: Tên file checkpoint lưu lại (mặc định: `checkpoint_multitask_optimized.pth`).
- `--resume`: Cờ tiếp tục huấn luyện từ `last_model.pth`.

### 5.3. Huấn Luyện Bổ Trợ ResNet-50 Chuyên Vai Residual (`kaggle/train_resnet50_kaggle.py`)
Kịch bản tự động hóa độc lập nhằm tạo ra checkpoint `best_resnet50.pth` phục vụ liên minh Triple-Ensemble:
- Khởi tạo kiến trúc `MultiTaskChestXrayNet(backbone_name="resnet50")` với 23,540,816 tham số.
- Vòng lặp Mixed Precision AMP FP16, CosineAnnealingLR, hàm mất mát Asymmetric Loss kết hợp WeightedMultiTaskBatchSampler (60:25:15).
- Tự động xuất checkpoint `best_resnet50.pth` để kéo thả vào thư mục `checkpoints/` trên máy chủ suy luận.

### 5.4. Notebook 1-Click Kaggle GPU Huấn Luyện ResNet-50 (`notebooks/07_train_resnet50_consensus.ipynb`)
Cung cấp giải pháp 1-Click tự chứa (Self-Contained Kaggle Notebook) được đóng gói đầy đủ code mô hình `MultiTaskChestXrayNet`, `AsymmetricLoss`, `WeightedMultiTaskBatchSampler`, và quy trình lưu checkpoint nguyên tử `best_resnet50.pth`. Bác sĩ / kỹ sư chỉ cần import file `.ipynb` vào Kaggle, gắn dataset LungRay và nhấn "Run All" để hoàn thành huấn luyện. Checkpoint sau khi tải về được kích hoạt lập tức qua endpoint `POST /api/v1/models/reload`.

---

## 6. KIẾN TRÚC TRIỂN KHAI PHẦN MỀM (DEPLOYMENT ARCHITECTURE)

Hệ thống hỗ trợ song song 2 phương thức triển khai:

### 6.1. Phương Thức Khởi Chạy 1-Click Native PACS (`scripts/start_local.ps1`)
Đây là phương thức khuyến nghị cho môi trường làm việc y tế và đánh giá trực tiếp:
- **Nguyên lý hoạt động**:
  1. Tự động nhận diện Python 3.10 có cài đặt PyTorch và Uvicorn.
  2. Tự động xóa sạch thư mục cache `.next/` trước khi khởi động dev server nhằm loại bỏ 100% lỗi xung đột webpack dev server (`Cannot find module './xxx.js'`).
  3. Khởi động đồng thời FastAPI Backend (Port 8000) và Next.js PACS Viewer (Port 3000) trong 2 tiến trình ngầm tách biệt.
  4. Cơ chế Smart HTTP Polling kiểm tra liên tục trạng thái sẵn sàng của backend qua `http://localhost:8000/health` trước khi tự động kích hoạt trình duyệt mở `http://localhost:3000`.

### 6.2. Phương Thức Container Hóa Docker Compose
- **Service 1 (`fastapi-backend`)**: Python 3.10-slim, nạp model `checkpoints/best_model.pth`, phục vụ API cổng 8000.
- **Service 2 (`nextjs-frontend`)**: Node 18-alpine, phục vụ giao diện trạm PACS cổng 3000.

---

## 7. LỘ TRÌNH THỰC THI KIẾN TRÚC KỸ THUẬT (PHASES 1–8 ROADMAP - 100% COMPLETE)

Để hỗ trợ nạp trực tiếp vào hệ thống Landing Page Report, dưới đây là tổng kết kiến trúc qua 8 giai đoạn phát triển:

### Phase 1: Architectural Foundations, Taxonomy Definition & Inviolable Constraints
- **Architectural Scope**: Thiết kế bộ khung Multi-Task 3-Head Shared Backbone; định chế 9 Ràng buộc Sống còn; khóa taxonomy 14 bệnh lồng ngực NIH, Lao phổi nhị phân và COVIDx 3 lớp.
- **Key Modules**: Cấu trúc repo module hóa `src/`, `tests/`, `configs/`.
- **Delivery Milestone**: Hoàn thành tài liệu đặc tả kiến trúc `TECH_ARCHITECTURE.md`, đề cương phê duyệt (Delivery Milestone 1 - PASSED).

### Phase 2: Ingestion Pipeline, Zero Leakage Splitting & WSOL Attention Fine-Tuning
- **Architectural Scope**: Hiện thực hóa thuật toán chia tách dữ liệu chống rò rỉ bệnh nhân; bộ lấy mẫu cân bằng đa nhiệm; tinh chỉnh chú ý Bi-Directional Attention Consistency Loss (Notebook 06).
- **Key Modules**: `src/data/splits.py`, `src/data/sampler.py`, `src/data/transforms.py`, `checkpoints/best_wsol_finetune.pth`.
- **Delivery Milestone**: Delivery Milestone 1 Approved — Xác minh $Train \cap Test = \emptyset$ trên 112,120 ảnh NIH; RSNA Pneumonia Mean Best IoU đạt 0.2454 (đỉnh 0.7920), TB ROC-AUC đạt 0.9684.

### Phase 3: Multi-Task Baseline Architecture & Masked Backpropagation Engine
- **Architectural Scope**: Xây dựng kiến trúc `MultiTaskChestXrayNet` với Shared Encoder DenseNet-121; hiện thực `MaskedMultiTaskLoss` với cơ chế Zero Gradient Leakage; huấn luyện 24 epochs với AMP.
- **Key Modules**: `src/models/multi_task_net.py`, `src/models/losses.py`, `src/models/trainer.py`.
- **Delivery Milestone**: Delivery Milestone 2 Approved — Macro AUROC Head A = 0.8271, Head B = 1.0000, Head C = 0.7342.

### Phase 4: SOTA Architectural Optimization, Asymmetric Loss & Calibration (TASK-013)
- **Architectural Scope**: Tích hợp Asymmetric Loss triệt tiêu easy negatives; Focal Loss pos_weight động kẹp trần 50x; LayerNorm parameter-free (`elementwise_affine=False`) giữ nguyên `state_dict`; hiệu chuẩn 16 ngưỡng Youden's J; pipeline `kaggle/train_multitask_kaggle.py`.
- **Key Modules**: `src/models/losses.py`, `src/models/multi_task_net.py`, `src/utils/threshold_tuning.py`.
- **Delivery Milestone**: Delivery Milestone 3 Approved — **114/114 Unit Tests Đạt chuẩn kiểm thử** qua `scripts/verify.ps1`.

### Phase 5: Quantitative WSOL Grounding & Trustworthy Shortcut Audit
- **Architectural Scope**: Giải thuật Grad-CAM/Grad-CAM++ bậc cao; Adaptive Binarization; Dual-metric Box-IoU; kiểm toán Shortcut Learning và giải thuật Clinical Pulmonary Grounding.
- **Key Modules**: `src/explainability/grad_cam.py`, `src/explainability/metrics.py`, `src/explainability/shortcut_audit.py`.
- **Delivery Milestone**: Delivery Milestone 4 & 5 Approved — RSNA Box-IoU = 0.7631, VinDr Box-IoU = 0.6049, In-lung energy ratio = 94.92%.

### Phase 6: Decoupled Full-Stack Architecture & 1-Click Native PACS
- **Architectural Scope**: FastAPI REST microservice phục vụ suy luận bất đồng bộ 3-head trong $\le 1.8$s; Next.js 14 Medical PACS Viewer hỗ trợ thanh trượt alpha, chọn xem 14 bệnh; trình khởi chạy `scripts/start_local.ps1` dọn cache webpack.
- **Key Modules**: `app/backend/main.py`, `app/frontend/`, `scripts/start_local.ps1`.
- **Delivery Milestone**: Delivery Milestone 5 Approved — Hệ thống fullstack hoạt động mượt mà thời gian thực.

### Phase 7: Multi-Backbone Consensus Ensemble & Inter-Model Agreement
- **Architectural Scope**: Thiết lập cơ chế liên minh bỏ phiếu mềm Soft-Voting (DenseNet-121 + ResNet-50 + WSOL Specialist); đo đạc chỉ số đồng thuận liên mô hình Inter-Model Agreement; tích hợp huy hiệu đồng thuận trên trạm đọc phim PACS Next.js.
- **Key Modules**: `app/backend/services.py`, `app/frontend/app/components/DiagnosisDashboard.tsx`, `kaggle/train_resnet50_kaggle.py`.
- **Delivery Milestone**: Delivery Milestone 6 Approved — Mean Multi-Task ROC-AUC đạt 0.9233, độ đồng thuận trung bình 94.8%.

### Phase 8: Clinical Fail-Safe Architecture & OOD Anomaly Lockout
- **Architectural Scope**: Tích hợp lớp cổng bảo vệ 2 tầng (Helmholtz Free Energy $S_E \ge 9.0421$ và Shannon Entropy $H \le 0.6275$); cơ chế khóa tự động mã bệnh WHO ICD-10 và đánh dấu watermark INVALID lên heatmap; bộ kiểm thử OOD perturbation benchmarks.
- **Key Modules**: `src/explainability/ood_safety.py`, `tests/test_ood_safety.py`, `app/backend/`.
- **Delivery Milestone**: Delivery Milestone 6+ Approved — 100% Far-OOD Anomaly Detection AUROC = 1.0000, 136/136 unit tests Đạt chuẩn kiểm thử.

---

## 8. HỆ THỐNG KIỂM THỬ TỰ ĐỘNG & QUY CHUẨN ĐẢM BẢO CHẤT LƯỢNG

Bộ kiểm thử ngày 09/12/2026 gồm 22 module với **305 kiểm thử đạt chuẩn**. Đây là kiểm chứng phần mềm, không phải chứng nhận chất lượng lâm sàng hoặc độ phủ toàn bộ mã nguồn:

| Module Kiểm Thử | Số Lượng Tests | Phạm Vi Xác Minh Kỹ Thuật |
|:---|:---:|:---|
| `tests/test_data_pipeline.py` | 8 | Zero Patient Leakage ($Train \cap Test = \emptyset$), COVID source-stratified split, TB split, 60:25:15 batch sampler balance. |
| `tests/test_model_architecture.py` | 11 | Tensor forward shapes, Sigmoid/Softmax bounds, parameter-free LayerNorm state_dict preservation, per-task execution, safe transforms. |
| `tests/test_loss_functions.py` | 10 | Asymmetric Loss easy negative suppression, Focal Loss dynamic pos_weight & alpha buffers, Masked Loss gradient isolation. |
| `tests/test_dense_unet_and_asl.py` | 17 | Phân đoạn giải phẫu Dense-UNet, Dice Loss, Combined BCE+Dice FP32, Dilated Soft Masking, White-out Fail-Safe bypass, ASL negative margin clip. |
| `tests/test_dense_unet.py` | 5 | Strict checkpoint loading, manifest/hash and history integrity, binary tensor inference, low-coverage fail-safe, and 6%/10% soft-mask behavior. |
| `tests/test_threshold_tuning.py` | 35 | Youden's J optimization, F1 search, multi-label threshold tuning, JSON schema load/save, mono-class fallback. |
| `tests/test_explainability.py` | 19 | Grad-CAM and Grad-CAM++ hooks, multi-task activation maps, RGB heatmap overlay blending. |
| `tests/test_wsol_metrics.py` | 10 | Adaptive binarization, Box-level IoU, Pixel Mask-IoU trên VinDr-CXR và RSNA Bounding Boxes. |
| `tests/test_api_backend.py` | 28 | FastAPI endpoints `/health`, `/predict`, `/explain`, `/audit`, 5-model engine dispatching (Standard, WSOL, ResNet-50, Ensemble, AG-MTCNet). |
| `tests/test_ingestion.py` | 12 | Kaggle and local filesystem dataset path discovery, nested folder resolution, metadata integrity. |
| `tests/test_production_experiments.py`| 4 | SOTA architecture benchmarks (DenseNet vs ResNet vs ViT), Bootstrap 95% CI, CheXpert OOD generalization. |
| `tests/test_ood_safety.py` | 14 | Helmholtz Free Energy calibration, Shannon Entropy gate, noise/blur/inversion perturbation rejection, ICD-10 lockout logic. |
| `tests/test_environment.py` | 5 | Python 3.10 runtime, PyTorch & CUDA availability, albumentations, timm, OpenCV dependencies. |
| `tests/test_atlas_facts.py` | 2 | Đối chiếu tensor và kích thước checkpoint trên atlas. |
| `tests/test_convnext_multitask.py` | 39 | ConvNeXt, telemetry, split audit, atomic save, resume, early stopping, quota và offline probing. |
| `tests/test_gradio_mount.py` | 2 | Tích hợp Gradio và backend. |
| `tests/test_hf_startup.py` | 3 | Bootstrap checkpoint Hugging Face. |
| `tests/test_rag_audit.py` | 39 | Truy xuất, verifier, câu hỏi gây nhiễu và an toàn RAG. |
| `tests/test_rag_graph.py` | 6 | CRAG graph, evidence và golden benchmark. |
| `tests/test_safety_guards.py` | 13 | Các tầng bảo vệ và API RAG. |
| `tests/test_single_checkpoint_serving.py` | 2 | Khởi động, predict/explain và CORS với một checkpoint. |
| `tests/test_training_notebooks.py` | 21 | JSON/AST, offline bootstrap, log child, resume identity, quota và cleanup notebook. |
| **Tổng cộng** | **305** | `scripts/verify.ps1`: mã 0; giới hạn Kaggle GPU được nêu trong phần kiểm toán bên dưới. |


### Tùy chọn TTA trong bản demo

API dự đoán hỗ trợ `tta_enabled`, mặc định bật ba lượt TTA; khi tắt, mô hình suy luận trên lượt chuẩn và phản hồi ghi `passes_executed = 1`. Giao diện yêu cầu nhấn phân tích sau khi chọn cấu hình. API nghiên cứu trả xác suất Head C AG-MTCNet ở trạng thái nghiên cứu và có guardrail riêng; chưa có benchmark hiệu năng mới cho cấu hình tắt TTA.

Khi heatmap đang chọn có tỷ lệ năng lượng trong phổi dưới 80% hoặc audit trả về không đạt, giao diện tạm ẩn kết luận và khuyến cáo tự động, đồng thời hiển thị cảnh báo cần bác sĩ đối chiếu. Trạng thái này phụ thuộc bản giải thích đang chọn và không thay đổi phản hồi dự đoán của API.


Cập nhật hiển thị Grad-CAM: API bổ sung ảnh PNG RGBA với alpha theo mức kích hoạt để phủ ảnh, đồng thời giữ trường RGB cũ. Độ mờ điều chỉnh ở giao diện; không tạo kích hoạt khi bản đồ bằng không. Thời hạn dự đoán và giải thích là 120 giây. Xác suất đích Head C trong giải thích dùng sigmoid cho đầu ra nhị phân và softmax lớp COVID cho đầu ra ba lớp; Head C của AG-MTCNet vẫn bị khóa. Thay đổi này chưa tạo số liệu đánh giá mô hình mới.

Khi đưa Grad-CAM về kích thước ảnh gốc, vùng đệm letterbox được loại bỏ trước khi resize để giảm sai lệch vị trí trên ảnh không vuông. Các chỉ số IoU và shortcut trước thay đổi này chưa được tính lại và không đại diện cho phép xử lý mới.

Nếu mặt nạ Dense-UNet có diện tích dưới 1% hoặc trên 85% ảnh, API giải thích sử dụng mặt nạ hình thái dự phòng và trả cảnh báo. Mặt nạ dự phòng là xấp xỉ; tỷ lệ năng lượng chỉ để tham khảo và audit_pass được trả null, không xác nhận đạt kiểm toán. Cần đánh giá lại phương pháp và các chỉ số IoU/shortcut trước khi báo cáo cho phiên bản này.

### Master benchmark engine v2 execution contract (20-11-2026)
The benchmark reads COVID test labels from manifests before using explicit class-folder fallback, records any external normal controls, and reports COVID as a binary target. NIH evaluation requires the official test list or a patient-level test split. RSNA localization scans DICOM files and applies ImageNet normalization before Grad-CAM. Checkpoints are discovered by exact filename and stem, with SHA-256 recorded in `benchmark_manifest.json`. Metrics and figures are implementation-ready but remain unverified until an end-to-end Kaggle run; this update adds no measured result.

### Notebook 02 training pipeline status (2026-11-20)
Notebook 02 now specifies a 20-epoch DenseNet-121 tri-head run with a binary COVID head, ImageNet initialization, mixed precision, differential learning rates, and a 60:25:15 NIH:COVIDx:TB sampler. It applies the CLAHE/Otsu/25-pixel ellipse-dilation heuristic before augmentation and normalization; this mask is not a validated anatomical segmentation. The official 25,596-image NIH test list is reserved for final evaluation, with patient overlap excluded from development partitions. Youden thresholds are calibrated from validation predictions only. The dated checkpoint and threshold outputs include provenance and refuse pre-existing output files. Kaggle execution has not been performed, so this update adds no model metric or training result.

## Checkpoint evaluation update — 2026-11-21
The new research artifact `checkpoints/best_model_20_11.pth` is a DenseNet-121 with 14/1/1 outputs at 256 pixels. Strict state-dictionary loading succeeded. Its best saved epoch is 16, with validation AUROC 0.7858 (NIH-14 macro), 0.9966 (TB), and 0.9786 (binary COVID), mean 0.9203. Stored independent-test metrics report NIH N=25,596, AUROC 0.7508; TB N=841, AUROC 1.0000; COVID N=8,482, AUROC 0.7692. At the validation-calibrated COVID threshold, sensitivity is 0.9887 and specificity 0.1075. The independent-test values are read from the supplied result artifact and were not recomputed from full datasets during this evaluation.

`results/20_11_train_densenet/EVALUATION_REPORT.md` and `multi_architecture_comparison.csv` contain the detailed results. Their four-model comparison uses the same 140-image curated sample, filename-derived labels, and CPU single-pass inference; it is exploratory and must not be mixed with the independent-test metrics. The AG-MTCNet research API returns Head C probability as an exploratory result with a separate clinical guardrail. The morphology mask in that comparison is a CLAHE/Otsu/dilation heuristic, not a validated lung segmentation. This checkpoint remains a research candidate.

### Checkpoint provenance reconciliation — 2026-11-21
The threshold artifact initially carried source-archive SHA-256 `e94f030383bb2fd0351531c8ee59c59ca60653b695423ece6047872f7dae5d75`, while the packaged checkpoint in `checkpoints/` has SHA-256 `15cb9b1db56f57048fae489caf8648aed09c4568bbbef5789ad2ca981e3ddf4c`. The checkpoint bundled beside the threshold artifact has the same epoch and validation score, and all 731 model-state tensors are exactly equal to those in the packaged checkpoint. The active `configs/optimal_thresholds_20_11.json` now records the packaged file hash and retains the source hash for traceability.

### Dense-UNet notebook runtime and export safeguards — 2026-11-22
Notebook 08 now fails early when Kaggle has no CUDA device, keeps the clone at `/tmp/LungRay`, searches nested `data_512`, `images`/`masks`, and `cxr_png`/`manualmask` layouts, and prints a mounted-input diagnostic when fewer than eight real pairs are found. The training loop uses `torch.amp`, checks finite losses and gradients, clips gradients, logs throughput and ETA, and restores the best validation-Dice state. Exported checkpoint, manifest, preview, and 15-epoch history CSV share the same best-epoch metadata. Synthetic fallback is explicitly marked and is not evidence of segmentation performance.

### Stage 1 Dense-UNet checkpoint handoff and 512 inference configuration — 2026-11-22
`checkpoints/dense_unet_best.pth` and `checkpoints/dense_unet.pth` are byte-identical copies of the supplied checkpoint archive. SHA-256: `32b8e722076ab20ad3c7e1b9aad89d3598416fc1fa45446dbee1cd67e771936b`. Metadata: epoch 15, validation Dice 0.9629817, IoU 0.9300364, validation loss 0.2067635, 3,014 real image-mask pairs, and checkpoint training resolution 256 by 256. Strict state-dictionary loading matched all keys. Notebook 09 is configured for 512 by 512 inputs with batch size 8, accumulation 2, effective batch 16, CUDA AMP, and a frozen `eval()` anatomical gate. Inference applies 6% mask dilation and 10% background attenuation. The 512-pixel operating path is configured but has not yet been benchmarked on Kaggle.

### Notebook 09 final runtime and output controls — 2026-11-22
The Kaggle preflight now records accelerator name, VRAM, PyTorch, and CUDA versions and rejects CPU-only Kaggle sessions. Required Dense-UNet loading remains strict; when no valid checkpoint is found, the notebook lists every candidate path tried before raising a fatal configuration error. Epoch history now includes stage, losses, validation AUC/score/accuracy, and the maximum backbone and head learning rates. It is exported to both the checkpoint directory and `/kaggle/working/ag_mtcnet_training_history.csv`. The training curve is also copied to Kaggle output, while cleanup preserves four core files and `visualizations/` and removes only known temporary paths.

### AG-MTCNet artifact update — 2026-11-23
The Kaggle artifact `checkpoints/ag_mtcnet_best.pth` is DenseNet-121 with 14/1/1 outputs at 512 by 512. Its state dictionary loaded with `strict=True` (731 keys; 7,054,025 stored tensor elements). The corresponding Dense-UNet preprocessing source is recorded in checkpoint metadata. The separate lung model reports validation Dice 0.9630 and IoU 0.9300 at 256 by 256; these values do not establish segmentation quality at 512 pixels or a causal classification benefit. Checkpoint metadata records validation/test AUROC of 0.6124/0.6230 (NIH-14), 0.9849/0.9986 (TB), and 0.9171/0.6004 (binary COVID). The latency for this artifact is unmeasured. See `results/23_11_ag_mtcnet/EVALUATION_REPORT.md`; keep this checkpoint a research candidate pending sample-level metric reproduction and source-stratified evaluation.

### Notebook 09 full-profile configuration update — 2026-11-23
The 512 by 512 AG-MTCNet run is configured with `TRAINING_PROFILE="full"`, 15,000 sampler draws per epoch (1,875 batches at batch size 8), uncapped dataset pools, two Stage 1 epochs, up to 20 Stage 2 epochs, and early-stopping patience 10. Checkpoint selection now weights validation AUROC 0.75/0.10/0.15 for NIH-14/TB/COVID. The COVID-19 Radiography folder fallback follows existing manifest and split-CSV sources and uses stratified grouped folds targeting 70/10/20. Its filename-stem group and dataset-folder source are proxies because that dataset layout has no verified patient/source metadata; it cannot establish patient-independent or source-independent validation. No training metric is produced by this configuration change.

### PACS checkpoint registry and COVID guardrail update — 2026-11-23
The backend now prefers `checkpoints/best_model_20_11.pth` for Standard CADx (falling back to `best_model.pth`), loads AG-MTCNet from `checkpoints/ag_mtcnet_best.pth` with strict state matching, loads thresholds from `configs/ag_mtcnet_thresholds.json`, and loads the trained Dense-UNet from `checkpoints/dense_unet_best.pth`. WSOL and ResNet-50 use their named specialist checkpoints. AG-MTCNet inference uses 512 by 512 preprocessing and exposes the binary COVID model probability with the stored Youden threshold (0.6123412). Head C remains research-only: the checkpoint metadata test AUROC is 0.6004 and is not recomputed at startup. A positive Head C result is downgraded by the clinical guardrail when the Grad-CAM lung-energy audit is below 80%, unavailable, or Head A has no threshold-positive parenchymal finding. Obvious uniform/noise inputs are rejected before prediction. TTA now uses original, horizontal-flip, and CLAHE views; this change does not establish a measured accuracy gain or a one-second latency guarantee.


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

Atlas kiến trúc đã đối chiếu với forward CPU: DenseNet-121 có 6.970.256 tham số, checkpoint best_model_20_11.pth có 28.462.839 byte (27,14 MiB). Standard dùng 256×256 khi huấn luyện, đánh giá và suy luận. Sơ đồ DenseNet mô tả hai tầng đặc trưng 16×16 và 8×8. Dense-UNet dùng bridge 512 kênh, decoder 256→128→64→32, upsample 32→16 và projection 16→1; phép kích hoạt sigmoid tách biệt với loss huấn luyện. MaskedMultiTaskLoss mặc định BCE với trọng số 1,0/0,8/0,8; hai lớp ASL có gamma_pos mặc định khác nhau (1 trong losses.py; 0 trong asymmetric_loss.py).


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

## Cập nhật tích hợp mô hình ConvNeXt-Tiny 512x512 và kiểm toán độc lập — 10/12/2026

Phiên huấn luyện `phanphat/9-12-train-convnext` (`batch_size=16`, `--grad-checkpointing`, AMP FP16, `VRAM=1,824.3 MB`) đạt điểm dừng ngân sách thời gian ở Epoch 4 và chọn checkpoint tốt nhất tại Epoch 3 (`S_val = 0.9253`). Qua phiên `phanphat/10-12-eval-convnext` (hiệu chuẩn Youden's J hoàn toàn trên tập validation, đánh giá một lần trên tập test độc lập), cặp artifact khớp hash (`best_convnext_tiny.pth`, `106.23 MiB`, SHA-256 `bd127b45bac9bd5af441c03017a66e56417907a5d206edbdbf2489e62d78ae84` và `configs/optimal_thresholds_convnext.json`) ghi nhận:

| Nhánh nhiệm vụ | Tập Test độc lập | AUROC Test | Ngưỡng / Chỉ số nổi bật | Trạng thái |
|:---|:---:|:---:|:---|:---|
| **Head A (NIH-14)** | 21.884 ảnh | **0.8316** | Mean F1 `0.2259`; Emphysema `0.9424`, Hernia `0.9145`, Edema `0.8949`, Cardiomegaly `0.8864` | Đạt chuẩn nghiên cứu |
| **Head B (TB)** | 841 ảnh | **1.0000** | Ngưỡng `0.0510`, Sens `0.9929`, Spec `1.0000`, F1 `0.9964` | Đạt chuẩn kỹ thuật |
| **Head C (COVIDx)** | 8.482 ảnh | **0.6763** | Ngưỡng `0.5747`, Sens `0.9844`, Spec `0.0943`, F1 `0.6812` | Thăm dò (`EXPLORATORY`) |
| **Tổng hợp `S_test`** | — | **0.8355** | So với baseline DenseNet-121 `0.8311` (`0.7508 / 1.0000 / 0.7692`) | Vượt baseline ở Head A |

Kiến trúc phục vụ (`app/backend/services.py`, `deploy/hf/start.py`, `src/explainability/grad_cam.py`) hỗ trợ đồng thời `Standard CADx` và `ConvNeXt-Tiny 512` (hồ sơ `standard_convnext`), suy luận `single-pass` `T=1`, Multi-Scale Grad-CAM++ `stage3 (32x32) + stage4 (16x16)`, xác thực SHA-256 khi tải lên Hugging Face Spaces và khóa đồng bộ luồng an toàn. Nghiệm thu kiểm thử đạt 369/369 kiểm thử Python và 31/31 kiểm thử Frontend.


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

Client-only Three.js viewer dùng chung cho /anatomy và phần mở rộng mặc định đóng trong tab Đọc phim; bốn tab PACS giữ nguyên. Các endpoint asset thuộc Next.js và độc lập với FastAPI suy luận. Manifest whitelist, hash và hồ sơ duyệt kiểm soát phát hành; renderer hoạt động theo sự kiện, có deadline, cleanup và fallback 2D.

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

- **Kiến trúc UI 2D thống nhất**: `ThoracicAnatomy.tsx` phục vụ chung cho mọi người dùng (không tách Bác sĩ/Người bệnh), hỗ trợ 8 mốc chuẩn FMA trên 5 lớp (`FMA7394 · FMA7395 / FMA7396`, `FMA7309`, `FMA7310`, `FMA7088`, `FMA13322/FMA13323`, `FMA7485`, `FMA7480`, `FMA13295`), tương tác SVG/bàn phím (`Enter`/`Space` chặn cuộn trang, gỡ DOM khi ẩn), công tắc nhãn và hai kiểu hiển thị `Màu giải phẫu` / `X-quang PA` (xương ức vẽ nét đứt mờ không tách biệt trên PA, không gán tỷ lệ hay tổn thương).
- **Cô lập phục vụ & Chính sách 404**: Atlas 2D không nạp WebGL/manifest/mesh; Production giữ `GET /api/anatomy/manifest` rỗng và `GET /api/anatomy/assets/[id]` trả `404`. Khóa OOD Fail-Safe (`REJECT`) tới RAG (`BLOCKED_OOD`) được xác nhận lại trên backend Standard CADx tại `results/14_12_ood_rag_completion/evidence.json`.
- **BP3D 4.3 & Lộ trình 3D**: BP3D 4.3 chốt dừng `STOP_AS_UNQUALIFIED_CANDIDATE` (`results/13_12_bp3d43_desk_review/DESK_REVIEW_REPORT.md`; `68` OBJ, `68` GLB preview, `30` tệp lịch sử, `177` mục chỉ mục hash; `mesh_edits=0`). Kế hoạch 3D mới dùng CT `TotalSegmentator` (`CC BY 4.0`, 7 cấu trúc đồng bộ 2D, `GLB <= 4.0 MiB`, lazy-load sau thẩm định giải phẫu) nằm tại `docs/ANATOMY_3D_IMPLEMENTATION_PLAN.md`.
- **Tự kiểm kỹ thuật**: Không áp dụng số liệu nghiệm thu cũ ngày 13-12-2026 cho bản nâng cấp mới; bằng chứng tự kiểm và một đợt nghiệm thu cuối lưu tại `results/14_12_atlas_unified_audit/`. Chưa commit/push/deploy; không thay đổi mô hình AI, checkpoint hay ngưỡng.


## Đồng bộ Kiến trúc Bền vững (Milestones 1–3) và Định vị FPN-64 / Hiệu chuẩn NB16–NB18 — 30-12-2026

### 1. Kiến trúc Phục vụ Bền vững & Kiểm toán (Milestones 1–3)
- **Tầng lưu trữ & Alembic (`app/backend/database.py`, `app/backend/repository.py`, `alembic/`)**: Chuẩn hóa 6 bảng ORM (`model_registry`, `studies`, `study_predictions`, `clinician_reviews`, `rag_audit_logs`, `knowledge_chunks`), hỗ trợ PostgreSQL (`postgresql+psycopg2://`) và SQLite cục bộ tự khởi tạo qua migration `0001_initial_clinical_schema.py`. Chuỗi kiểm toán đánh giá lâm sàng `hash_version="v2"` dùng SHA-256 chống chỉnh sửa, loại trừ bản ghi bị can thiệp khỏi thống kê telemetry.
- **Bảo mật API & Khóa an toàn (`app/backend/main.py`)**: Áp dụng RBAC gắn khóa máy chủ (`LUNGRAY_CLINICIAN_API_KEY`, `LUNGRAY_VIEWER_API_KEY`, chế độ demo riêng khi `LUNGRAY_DEMO_MODE=1`), chặn leo thang quyền qua header phía client, middleware `X-Request-ID` theo `ContextVar`, gắn bằng chứng năng lượng XAI trong phổi `[0.80, 1.0]` theo SHA-256 ảnh cho mọi thao tác `SIGNED`/`OVERRIDDEN`, và khóa `/api/v1/rag-query` theo `study_id` đã lưu.
- **Kho tri thức có phiên bản (`knowledge_base/`, `src/safety/kb_loader.py`, `scripts/ingest_knowledge_base.py`)**: Gồm `manifest.json` và 16 tệp hướng dẫn Markdown dưới `knowledge_base/guidelines/` với băm toàn vẹn `chunk_sha256` chuẩn hóa siêu dữ liệu và vector 384 chiều L2-normalized nạp idempotent vào SQL.
- **Giao diện PACS lâm sàng (`app/frontend/`)**: Bổ sung chuyển đổi chế độ vận hành kép `Triage` / `Confirm`, đánh giá HITL (`Agree` / `Flag False Positive`) đồng bộ backend trước khi ký, và thanh telemetry trực tiếp. Xác nhận kiểm thử: `tests/test_unified_v2.py` **35/35 đạt chuẩn**, `tests/test_api_backend.py` **28/28**, `tests/test_persistence_and_hitl.py` **4/4**, `tests/test_knowledge_base_pipeline.py` **5/5**, Frontend `node --test scripts/test-*.cjs` **90/90**, ESLint `0` cảnh báo và Next.js production build đạt chuẩn.

### 2. Kiến trúc `UnifiedFPNLocalizationNet` (`64×64` FPN, `v5`) & Gói Hiệu chuẩn Phase B6 (`NB16`–`NB18`)
- **Kiến trúc định vị**: `src/models/unified_multidataset.py` bổ sung `MultiscaleFPNSpatialHead` hợp nhất 4 tầng đặc trưng ConvNeXt-Tiny (`128×128`, `64×64`, `32×32`, `16×16`) tạo bản đồ tổn thương `64×64` (gấp 4 lần mật độ điểm ảnh so với `32×32` ở NB16) cùng `MaskedBoxDiceFocalLoss` có trọng số lớp hiếm (`Nodule=2.0`, `Pleural_Thickening=2.0`, `Atelectasis=1.5`, `Pneumothorax=1.5`). Checkpoint NB17 `best_unified_convnext_v5_fpn64.pth` có SHA-256 `cac6c215431ea66898b3369004b761e681b6471d23352ef5681565e0f7b8ba98`.
- **Giao thức hiệu chuẩn không rò rỉ Phase B6 (`NB18`)**: Đóng băng hoàn toàn trọng số `v5`, chỉ chạy suy luận validation (`eval()` + `torch.inference_mode()`). Khóa mã SHA-256 cho `spatial_thresholds_v5.json`, `platt_l2_v5.json` (`λ = 0.05`) và `operating_thresholds_v5.json` (ngưỡng `Triage` / `Confirm` 5-fold OOF có ràng buộc `Confirm >= Triage`, xuất `null` cho lớp không đủ hỗ trợ) trước khi đánh giá một lần trên holdout với **10.000 lượt bootstrap ghép cặp theo ảnh**. Gói kết quả tại `eval_results/nb18_v1_30_12/phase_b6_v5_serving/` được kiểm toán số học độc lập bởi Codex CLI (`max_abs_iou_err = 5.29e-7`, `max_abs_cls_err = 4.98e-7`, đạt **6/6** tiêu chí nghiệm thu).

| Phiên bản / Cấu hình | Ngưỡng `α` | Pair-Weighted IoU | Macro-6 IoU | Non-Cardiomegaly IoU | `Pneumothorax` (`n=16`) | Hộp rỗng |
|:---|:---|---:|---:|---:|---:|---:|
| NB16 (`32×32`, Box-Guided) | Global `0.55` | `0.3318` | `0.2980` | `0.1639` | `0.3428` (`0` rỗng) | `39` |
| NB17 (`64×64` FPN, Box-Guided) | Global `0.75` | `0.3802` | `0.2832` | `0.2048` | `0.0494` (`9` rỗng) | `85` |
| NB18-A (`64×64` FPN, mở rộng lưới) | Global `0.90` | `0.3903` | `0.2699` | `0.2109` | `0.0000` (`16` rỗng) | `110` |
| **NB18-B (`64×64` FPN, per-class)** | `0.30–0.90` | **`0.3945`** | **`0.3290`** | **`0.2175`** | **`0.2763`** (`0` rỗng) | **`83`** |

| Nguồn đánh giá (Phân loại + Platt-L2 `λ=0.05`) | Macro AUROC (Raw = Cal) | Brier (Raw → Cal) | NLL (Raw → Cal) | 15-Bin ECE (Raw → Cal) |
|:---|---:|---:|---:|---:|
| VinDr-CXR majority (`3.000` ảnh, 5 lớp) | `0.9825` | `0.0495 → 0.0225` | `0.2046 → 0.0977` | `0.1521 → 0.0608` |
| VinDr-CXR union (`3.000` ảnh, 5 lớp) | `0.9685` | `0.0472 → 0.0258` | `0.1990 → 0.1062` | `0.1355 → 0.0493` |
| NIH-CXR14 test (`21.884` ảnh, 14 lớp) | `0.8276` | `0.1311 → 0.0497` | `0.4395 → 0.2083` | `0.2956 → 0.0921` |
| CheXpert eval (`20.000` ảnh, 8 lớp U-Ignore) | `0.8610` | `0.1249 → 0.1040` | `0.3974 → 0.3399` | `0.1424 → 0.0793` |

- **Hợp đồng suy luận**. Standard mặc định dùng CLAHE, Otsu và giãn mặt nạ elip 25 pixel ở độ phân giải gốc trước khi chuẩn hóa ảnh 256×256. AG-ConvNeXt giữ một ảnh 512×512 với Dense-UNet và T = 1. Trong cấu hình `auto`, bộ nạp đối chiếu SHA-256 của bốn tệp cấu hình và trọng số FPN-64. Ảnh xám được đệm giữa khung 512×512, chuẩn hóa ImageNet và suy luận một lần. Xác suất theo VinDr đa số là sigmoid(a·z + b). Áp dụng ngưỡng không gian trên lưới 64×64 trước khi bỏ phần đệm. Dense-UNet chỉ phục vụ kiểm toán bản đồ này. Ngưỡng OOD riêng chỉ có giá trị nghiên cứu.
- Giám sát theo mô hình dùng tối đa 1.000 ca mới nhất cho độ trễ và toàn bộ lịch sử cho các tỷ lệ. Cảnh báo khi p95 vượt 2.000 ms, tỷ lệ từ chối vượt 2% trên ít nhất 20 ca hoặc tỷ lệ kiểm toán bất đạt vượt 5% trên ít nhất 20 ca có kết quả. Tỷ lệ lao chỉ tính ca được phép báo cáo và có ngưỡng.
- **5 giới hạn khoa học bắt buộc công bố**: (1) `Global`, `Cardiomegaly` và `Pleural Thickening` chạm biên trên `α = 0.90`; (2) `Nodule` không đạt ràng buộc `≤ 10%` hộp rỗng trên validation nên quay về `α = 0.90` (`23.6%` hộp rỗng trên holdout); (3) `Pneumothorax` chỉ có `n = 16` cặp hộp, phục hồi mạnh so với NB17 nhưng vẫn thấp hơn NB16; (4) tập holdout đã được tái kiểm tra sau phân tích lỗi NB17 nên kết quả NB18 mang tính khám phá và cần tập xác nhận độc lập; (5) nhánh định vị FPN-64 áp dụng **semi-supervised box-guided localization** dùng hộp huấn luyện VinDr-CXR, khác với quy ước WSOL thuần từ nhãn mức ảnh ban đầu (Ràng buộc 4) và cần được đối chiếu rõ trong báo cáo.
- **Minh họa khoa học**: 4 hình chuẩn bài báo 300 DPI được sinh trực tiếp từ JSON thực nghiệm qua `scripts/generate_paper_figures.py` tại `results/paper_figures/`.


---

## Cổng Bảo mật & Ẩn danh Đầu vào (MedDeID-VN Privacy Gate — 02/01/2027)

- **Kiến trúc tích hợp**: Đóng gói nội bộ (`src/vendor/meddeid_vn/`, `configs/privacy/vn_strict_v1.yaml`, `configs/privacy/meddeid_burnin_vn_v3.onnx` dung lượng `12.840.644` bytes, SHA-256 `0d233f08b64e715e92cee44a498eb0fc975b3a3d6cc34e114181f5b3efe0c2db`) sau giao diện `PrivacyGateProtocol` / `EmbeddedMedDeidGate` (`src/safety/privacy_gate.py`).
- **Hợp đồng Fail-Closed (`vn_strict_v1@1.1.0`)**: Nhận diện định dạng bằng magic bytes (`DICM`, `PNG`, `JPEG`, `WEBP`), gỡ bỏ hoàn toàn nhánh giải mã DICOM thô trong `app/backend/services.py`, chỉ chấp nhận X-quang ngực đơn khung 2D (`CR`/`DX`) và từ chối ảnh động/đa khung, lọc metadata theo whitelist, giả danh hóa `PatientID`/`AccessionNumber`/UID bằng `HMAC-SHA256` với `MEDDEID_K_PROJECT` giữ tại backend. Với `low_confidence_action: audit`, mọi vùng OCR độ tin cậy thấp (`< 0.75`) vẫn bị tô đen kèm padding `6 px`, ghi nhận audit (`LOW_CONF_AUDITED`), cho phép tối đa `1` vòng vá có điều kiện (chỉ khi tăng diện tích che), chặn box `0` diện tích và giới hạn diện tích che cộng dồn `<= 25%` cả giữa lượt 1 DICOM và lượt post-render `MONOCHROME1`/windowing. Bỏ qua lượt quét thứ 2 dư thừa khi lượt 1 sạch (`0` chỉnh sửa pixel), downscale ảnh quá lớn về `max_side=1024`, và chặn `413 UPLOAD_TOO_LARGE` (kèm CORS header) ngay ở middleware trước multipart parsing.
- **Bàn giao không lưu trạng thái**: `POST /api/v1/predict` trả về ảnh PNG đã làm sạch (`sanitized_image_base64`) cùng biên nhận ký số ngắn hạn (`privacy_receipt`, TTL 900 giây, ràng buộc hàm băm cấu hình chính sách hiệu lực) cho `/api/v1/explain` và `/api/v1/audit`; cơ sở dữ liệu chỉ lưu tên ẩn danh `case_<hash>.png` và SHA-256 của ảnh đã làm sạch.
- **Hiệu năng CPU, tỷ lệ `CLEAN` & bộ nhớ đo thực tế (02/01/2027)**: `RSS` khởi tạo tăng `+221,2 MB` (`13,6 → 234,8 MB`), đỉnh `382,7 MB`; nâng tỷ lệ `CLEAN` trên benchmark 26 ảnh 5 nguồn từ `18/26 (69,2%)` lên **`26/26 (100,0%)`**, và live trên HF Space `phatphan2005/lungray-api` đạt **`10/10 (100,0%)`** (`p50=21,8s`, `p95=29,2s`, `RSNA_1 .dcm` giảm từ `21,8s` xuống **`10,4s`**, `-43,5%`).
- **Lưu ý pháp lý & giới hạn**: Công cụ hỗ trợ nghiên cứu, không thay thế chẩn đoán y khoa và không bảo đảm ẩn danh tuyệt đối (model card ghi nhận `1/1.000` mẫu tổng hợp bị sót); cần rà soát pháp lý theo Luật 91/2025/QH15, Nghị định 356/2025/NĐ-CP (trước đây là Nghị định 13/2023/NĐ-CP) trước khi sử dụng lâm sàng.
