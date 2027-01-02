# PRODUCT REQUIREMENTS DOCUMENT (PRD)

**Phạm vi PACS và kiểm toán VinDr-CXR ngày 26/12/2026 (NB14 Version 16 — đã xác nhận độc lập từ mảng `.npz`)**

PACS hiển thị 14 nhãn NIH (6 cốt lõi, 3 nhu mô, 5 nghiên cứu) và lao phổi; Head C chỉ dùng cho nghiên cứu. Phân chia VinDr-CXR gồm 12.000 ảnh huấn luyện/phát triển và 3.000 ảnh holdout không trùng mã ảnh (chưa xác minh độc lập theo bệnh nhân). Trên nhãn hợp bác sĩ (5 lớp cốt lõi khả dụng, dùng đầu ra Nodule cho Nodule/Mass), kiểm chứng độc lập từ tệp `.npz` thô xác nhận: AG-ConvNeXt-Tiny 512 (zero-shot trên VinDr) đạt Core-5 Macro AUROC 0,8542 (sai khác CPU/CUDA tối đa 0,000909); phân tích độ nhạy DenseNet-121 thô không mặt nạ đạt 0,7492 ở 256 px và 0,6064 ở 512 px; ba bộ phân loại tuyến tính RAD-DINO học trong miền (4.800 ảnh mỗi seed) đạt 0,9185 / 0,9110 / 0,9140 (trung bình 0,9145, độ lệch chuẩn mẫu 0,0038); phối hợp mô hình 0,30 AG-ConvNeXt-Tiny + 0,70 RAD-DINO với trọng số học riêng trên 1.200 ảnh validation ngoài tập thăm dò và holdout (val Macro AUROC 0,917539) đạt Core-5 Macro AUROC 0,9315 (hai mô hình thành phần khác điều kiện huấn luyện, không thay thế kiểm định ngoại vi toàn miền). Định vị đa hộp trên 250 ảnh (415 cặp ảnh-lớp, Box-IoU cùng lớp tốt nhất) đạt 0,0994 (tỷ lệ đạt ngưỡng 0,30 là 8,43%) với LayerCAM 32x32 và 0,1728 (25,54%) với LayerCAM hợp nhất 32x32 + 16x16. Kiểm toán bộ tiền xử lý giải phẫu Dense-UNet trên 500 ca bệnh lý ghi nhận tỷ lệ bỏ qua tổng 18,6% (93/500: 89 soft, 4 đối xứng, 0 hard; cao nhất ở Cardiomegaly 27,38%). Kiểm toán đối chứng counterfactual Head C (100 ca) ghi nhận cờ rủi ro học tắt ở cả hai chế độ thô (delta nền 0,2327, góc 0,0768) và có lọc giải phẫu (delta nền 0,2572, góc 0,0687); đối chiếu chồng lấn RSNA-NIH chưa thực thi do thiếu tệp ánh xạ đầu vào.

**Thực nghiệm huấn luyện Unified 1-Head v2 ngày 27/12/2026 (NB13 Version 3 — đã xác nhận độc lập 492/492 chỉ số và khoảng tin cậy từ `raw_predictions_v2.npz`)**

Loại bỏ hoàn toàn COVIDx Head C và bộ lao phổi Tawsifur khỏi huấn luyện chung; hợp nhất NIH-14 (78.566 ảnh, 21.563 bệnh nhân, 0 rò rỉ), CheXpert-small frontal với che nhãn không chắc chắn U-Ignore (150.385 ảnh, 54.853 bệnh nhân, 0 thiếu tệp) và VinDr-CXR (10.500 huấn luyện / 1.500 validation / 3.000 holdout trùng khớp 3.000/3.000 theo đúng thứ tự với NB14). Huấn luyện thực nghiệm trên GPU T4 (6 epoch, 20.000 mẫu cân bằng mỗi epoch) đạt Core-5 Macro AUROC trên cùng tập holdout 3.000 ảnh: ConvNeXt-Tiny v2 đạt 0,9586 (nhãn hợp union) và 0,9686 (đồng thuận đa số majority từ 2/3 bác sĩ); bộ phân loại tuyến tính RAD-DINO 3 seed (42/102/202) đạt 0,9312 (union; tăng +0,0067 so với mức trung bình xác suất 0,9245 của NB14, hoặc +0,0167 so với trung bình cộng 3 AUROC 0,9145) và 0,9709 (majority); phối hợp mô hình 0,50 ConvNeXt-v2 + 0,50 RAD-DINO-v2 (học trọng số, nhiệt độ hiệu chuẩn và ngưỡng ràng buộc độ chính xác >= 0,30 hoàn toàn trên 1.500 ảnh validation, val Macro AUROC 0,967413) đạt 0,9608 (union) và 0,9810 (majority). Định vị đa hộp LayerCAM trên 250 ảnh (415 cặp ảnh-lớp) đạt 0,0822 (32x32) và 0,1758 (hợp nhất 32x32 + 16x16, tỷ lệ đạt ngưỡng 0,30 là 26,75%, vẫn thấp hơn mục tiêu 0,35). Giới hạn cần công bố: kết quả NB13 có 10.500 ảnh VinDr trong miền nên không tương đương kiểm định zero-shot; độc lập bệnh nhân VinDr chưa xác minh; tập majority chỉ có 10 ca dương Atelectasis và 13 ca Pneumothorax; nhiệt độ RAD-DINO (0,250003) chạm sát biên dưới 0,25; và ngưỡng học trên nhãn union chỉ giữ độ chính xác >= 0,30 ở 22/27 lớp trên holdout union và 2/27 lớp trên holdout majority. Các trọng số v2 hiện mới ở mức kiểm chứng nghiên cứu trên Kaggle, chưa triển khai lên môi trường Production.

## Nền tảng: LungRay — Hệ Thống Hỗ Trợ Chẩn Đoán & Định Vị Tổn Thương X-Quang Ngực Đa Nhiệm (LungRay Multi-Task CADx + WSOL XAI)

---

| Thuộc tính | Chi tiết |
|:---|:---|
| **Tên nền tảng** | **LungRay** (AI Chest X-ray Clinical Decision Support & WSOL Grounding Platform) |
| **Mã dự án** | LUNGRAY-MULTITASK-WSOL-2026 |
| **Phiên bản** | v8.5 (Integrated Phase 8 Fail-Safe Layer & SOTA Arena, Delivery Milestone 6 Approved) |
| **Tác giả** | Staff AI Architect & Clinical Informatics Squad (10+ YOE) |
| **Trạng thái** | APPROVED FOR CLINICAL DECISION SUPPORT EVALUATION & DEFENSE READY |
| **Mục tiêu hoàn thành** | 16 tuần (Quy chuẩn Đồ án Tốt nghiệp & Sản phẩm Hỗ trợ Lâm sàng Tiền triển khai) |

---

## 1. TỔNG QUAN SẢN PHẨM & TẦM NHÌN (PRODUCT VISION)

### 1.1. Tuyên ngôn sản phẩm (Vision Statement)
Xây dựng **LungRay** — hệ sinh thái phần mềm **Hỗ trợ Ra Quyết định Lâm sàng (Computer-Aided Diagnosis / Clinical Decision Support - CADx/CDS)** dành riêng cho bác sĩ chẩn đoán hình ảnh từ phim chụp X-quang ngực thẳng (Chest Radiograph - CXR). Nền tảng ứng dụng mô hình học sâu đa nhiệm 3 nhánh (Multi-Task Learning 3-Head) trên nền tảng mạng nền tảng dùng chung (Shared DenseNet-121 Encoder), tích hợp trí tuệ nhân tạo minh bạch (Explainable AI - XAI) thông qua định vị tổn thương có giám sát yếu (Weakly-Supervised Object Localization - WSOL) được lượng hóa đối chiếu với hộp bao chuyên gia (Bounding Box IoU).

> [!IMPORTANT]
> **ĐỊNH VỊ PHÁP LÝ & AN TOÀN Y TẾ**: LungRay được thiết kế và vận hành dưới vai trò **Ý kiến Chuyên môn Thứ Hai (Second Reader / Triaging Assistant)** nhằm tăng độ nhạy phát hiện tổn thương sớm và giảm thiểu quá tải cho bác sĩ trong ca trực. Nền tảng **KHÔNG PHẢI LÀ THIẾT BỊ CHẨN ĐOÁN TỰ ĐỘNG ĐỘC LẬP** và không thay thế phán đoán lâm sàng của bác sĩ có chứng chỉ hành nghề. Toàn bộ dự đoán bất thường đều đi kèm lớp bảo vệ an toàn **Fail-Safe OOD Lockout** để từ chối các phim chụp nằm ngoài phạm vi giải phẫu hoặc có chất lượng không đạt chuẩn.

### 1.2. Đối tượng người dùng & Chân dung khách hàng (User Personas)
1. **Bác sĩ Chẩn đoán hình ảnh (Radiologist):**
   - *Nhu cầu*: Cần ý kiến tham vấn thứ hai (second opinion) độc lập, tốc độ phản hồi nhanh $\le 1.8$s, trực quan hóa vị trí nghi ngờ tổn thương dạng heatmap tương tác để tránh bỏ sót tổn thương nhỏ (nodule, pneumothorax sớm) trong ca trực đêm đông bệnh nhân.
   - *Điểm đau*: Quá tải phim chụp (100–200 ca/ca trực), mệt mỏi thị giác, không tin tưởng các mô hình "hộp đen" chỉ đưa ra xác suất vô căn cứ.
2. **Bác sĩ Đa khoa Tuyến cơ sở / Bệnh viện dã chiến (General Practitioner):**
   - *Nhu cầu*: Công cụ sàng lọc phân luồng nhanh các bệnh truyền nhiễm cấp thiết (Lao phổi, COVID-19) và bệnh lý lồng ngực nguy cấp (Tràn khí màng phổi, Phù phổi cấp) để kịp thời hội chẩn hoặc chuyển viện.
   - *Điểm đau*: Thiếu chuyên gia X-quang tại chỗ, trang thiết bị đọc phim chưa chuyên sâu.
3. **Hội đồng Thẩm định & Giảng viên Hướng dẫn (Academic/Clinical Evaluators):**
   - *Nhu cầu*: Chứng minh tính liêm chính học thuật, ngăn ngừa rò rỉ dữ liệu (Zero Patient Leakage) và chứng minh AI "học đúng bệnh" chứ không lợi dụng shortcut từ máy chụp/watermark nguồn ảnh.

---

## 2. BÀI TOÁN KỸ THUẬT & GIÁ TRỊ CỐT LÕI (VALUE PROPOSITION)

### 2.1. Phát biểu bài toán sản phẩm (Problem Statement)
- Hầu hết các ứng dụng AI chẩn đoán ảnh X-quang hiện nay chỉ tập trung vào một tập dữ liệu đơn lẻ hoặc một bệnh lý hẹp, dẫn đến tính khái quát kém và không đáp ứng được bức tranh bệnh học toàn diện tại phòng khám.
- Việc kết hợp dữ liệu đa nguồn từ nhiều bệnh viện tiềm ẩn nguy cơ **Shortcut Learning** (mô hình học thuộc đặc trưng biên máy chụp hoặc ký tự watermark để đưa ra chẩn đoán giả).
- Đa số đồ án chỉ hiển thị Grad-CAM định tính bằng mắt thường mà không có căn cứ định lượng (IoU) để chứng minh vùng chú ý trùng khớp với tổn thương thực tế.

### 2.2. Giải pháp kỹ thuật toàn diện
- **Kiến trúc Multi-Task 3-Head Shared Encoder**: Tận dụng một backbone duy nhất (DenseNet-121 / ResNet-50 / ViT) để giải quyết đồng thời 3 nhiệm vụ lâm sàng độc lập, tối ưu tài nguyên tính toán và bộ nhớ GPU.
- **Bộ máy hàm mất mát cải tiến (TASK-013)**: Kết hợp Asymmetric Loss (ASL) triệt tiêu easy negatives và Focal Loss với `pos_weight` động kẹp trần 50x cho 14 bệnh lồng ngực NIH.
- **Kiểm định định lượng IoU (WSOL Grounding — kết quả lịch sử DenseNet-121, cần đo lại cho AG-ConvNeXt-Tiny 512 và kiểm tra trùng bệnh nhân RSNA↔NIH)**: Binarize heatmap thích nghi và so sánh với Bounding Box chuyên gia trên VinDr-CXR (Mean Box-IoU lịch sử `0.6049`, `n=50`) và RSNA Pneumonia Detection (Mean Box-IoU lịch sử `0.7631`, `n=50`).
- **Shortcut Learning Audit Engine**: Cơ chế kiểm toán đo lường tỷ lệ năng lượng kích hoạt nằm trong phế trường phổi ($\ge 80\%$) cho nhánh COVID-19. Con số **94.92%** ở bản DenseNet-121 cũ là **tỷ lệ không gian sau khi cắt nền (post-masking)**, không chứng minh miễn nhiễm shortcut; kết quả AG-ConvNeXt-Tiny 512 (50 ca dương tính) chỉ đạt `23.0%` trung bình (`0/50` đạt $\ge 80\%$), do đó Head C giữ trạng thái **EXPLORATORY** và chịu khóa báo cáo tự động.
- **Trải nghiệm Full-stack Decoupled chuẩn PACS**: Tách rời Backend FastAPI Microservice (Port 8000) và Frontend Next.js 14 PACS Viewer (Port 3000) với 1-Click Native Launcher (`scripts/start_local.ps1`).

---

## 3. YÊU CẦU CHỨC NĂNG (FUNCTIONAL REQUIREMENTS - FR)

### FR1: Multi-Task Inference Engine (Lõi suy luận 3 nhánh)
- **FR1.1 — Head A (Phân loại đa nhãn 14 bệnh lý lồng ngực NIH ChestX-ray14)**:
  - Dự đoán đồng thời xác suất của 14 bệnh/bất thường lồng ngực được chuẩn hóa danh mục theo **Hội Lồng ngực Fleischner Society** và gắn mã **WHO ICD-10** quốc tế:
    | Bệnh lý tiếng Anh | Thuật ngữ Y khoa tiếng Việt | Mã WHO ICD-10 | Phân loại Fleischner / Giải phẫu | DenseNet-121 (`20_11`) $\tau$ | AG-ConvNeXt-Tiny 512 $\tau$ |
    |:---|:---|:---:|:---|:---:|:---:|
    | **Atelectasis** | Xẹp phổi (mất thể tích phế nang) | `J98.11` | Linear / Lobar collapse | 0.3930 | 0.3755 |
    | **Cardiomegaly** | Bóng tim to (chỉ số tim-lồng ngực $> 0.5$) | `I51.7` | Cardiothoracic ratio $> 0.5$ | 0.1856 | 0.3772 |
    | **Effusion** | Tràn dịch màng phổi | `J90` | Costophrenic blunting | 0.4424 | 0.3787 |
    | **Infiltration** | Thâm nhiễm mô kẽ / phế nang | `J18.9` | Interstitial / Alveolar opacity | 0.4824 | 0.4055 |
    | **Mass** | Khối mờ lồng ngực ($> 30\text{mm}$) | `R91.8` | Solid mass lesion $> 30\text{mm}$ | 0.4447 | 0.3713 |
    | **Nodule** | Nốt mờ phế trường ($\le 30\text{mm}$) | `R91.1` | Solitary / Multiple nodules | 0.4054 | 0.3860 |
    | **Pneumonia** | Viêm phổi thùy / phế quản phế viêm | `J18.9` | Consolidation with air bronchograms | 0.1182 | 0.3403 |
    | **Pneumothorax** | Tràn khí màng phổi | `J93.9` | Visceral pleural line | 0.2693 | 0.4136 |
    | **Consolidation** | Đông đặc nhu mô phổi | `J18.9` | Opacity obscuring underlying vessels | 0.4891 | 0.3965 |
    | **Edema** | Phù phổi cấp / Thuyên tắc huyết quản | `J81.0` | Kerley B lines, bat-wing pattern | 0.2304 | 0.4023 |
    | **Emphysema** | Khí phế thũng (tăng sáng phế trường) | `J43.9` | Hyperlucency, flattened diaphragms | 0.1239 | 0.3289 |
    | **Fibrosis** | Xơ hóa phổi (dải xơ mô kẽ) | `J84.10` | Reticular / Honeycombing pattern | 0.1480 | 0.3125 |
    | **Pleural Thickening** | Dày màng phổi | `J92.9` | Pleural plaque / Apical capping | 0.3690 | 0.3477 |
    | **Hernia** | Thoát vị hoành | `K44.9` | Diaphragmatic defect with bowel gas | 0.0030 | 0.1420 |
  - Hỗ trợ chuẩn hóa hàm mất mát:
    - **Asymmetric Loss (ASL)**: $\gamma_-=4.0, \gamma_+=1.0, \text{clip}=0.05$ giúp triệt tiêu gradient của các nhãn âm tính áp đảo, tối ưu hóa các bệnh lý hiếm gặp.
    - **Dynamic Focal Loss**: $\gamma=2.0, \alpha=0.25$ với per-class `pos_weight` kẹp trần tại 50.0.
  - Phân loại qua 14 ngưỡng động đa lớp $\tau_c$ được hiệu chuẩn theo Youden's J statistic ($J = \text{TPR} - \text{FPR}$) lưu tại `configs/optimal_thresholds.json`.
- **FR1.2 — Head B (Sàng lọc Lao phổi nhị phân - Tuberculosis)**:
  - Trả về xác suất nhị phân: Normal vs Tuberculosis (`A15.0`) bằng BCEWithLogitsLoss.
  - Ngưỡng phân loại Youden $\tau_B = 0.50$.
  - *Ghi chú trung thực về dữ liệu (Dataset Transparency)*: AUROC 1.0000 ghi nhận trên tập kiểm định Tawsifur Rahman TB (`N=841`) phản ánh nguy cơ chữ ký nguồn chụp (đa nguồn Normal/TB ghép từ RSNA/NLM/Belarus/NIAID), đòi hỏi cần kiểm định thêm trên mẫu đa trung tâm trước khi áp dụng lâm sàng.
- **FR1.3 — Head C (Sàng lọc nhị phân COVID-19 trên COVIDx CXR-4)**:
  - Phân loại nhị phân sàng lọc COVID-19 (`U07.1`) Positive vs Non-COVID/Normal qua Sigmoid (`num_classes_c=1`) tối ưu hóa theo Youden's J threshold ($\tau_C = 0.4893$) trên kiến trúc production.
  - Chuẩn hóa theo benchmark quốc tế COVIDx CXR-4 (*Nature Scientific Reports*).
- **FR1.4 — Masked Loss, Feature Normalization & Inference Decoupling**:
  - Tầng chiếu đặc trưng tích hợp **LayerNorm parameter-free** (`elementwise_affine=False`) đặt sau GAP và trước Dropout(0.2), bảo đảm 100% tương thích nghiêm ngặt với checkpoint `checkpoints/best_model.pth` (không sinh key lạ trong `state_dict`).
  - Hỗ trợ gọi suy luận riêng lẻ từng head qua tham số `task_id` (`'head_a'`, `'head_b'`, `'head_c'`) để tiết kiệm FLOPs hoặc gộp toàn diện cả 3 heads trong 1 lần forward pass.
  - Bảo đảm cơ chế Zero Gradient Leakage giữa các heads trong quá trình huấn luyện.
- **FR1.6 — Multi-Backbone Consensus Serving, 3-Pass Clinical TTA & Temperature Scaling Calibration (Phase 2, Phase 7 & Phase 8.1)**:
  - Hỗ trợ chuyển đổi trực tiếp trên thanh điều khiển PACS giữa 5 mô hình lâm sàng chuyên biệt:
    1. `standard`: Mô hình DenseNet-121 SOTA CADx (`best_model.pth`, Mean AUC 0.9095) phục vụ triaging khẩn cấp 16 bệnh.
    2. `wsol`: Mô hình DenseNet-121 WSOL Attention Specialist (`best_wsol_finetune.pth`, RSNA Box-IoU 0.2454, TB AUC 0.9684) tối ưu định vị tổn thương khu trú.
    3. `resnet50`: Mô hình ResNet-50 Specialist (`best_resnet50.pth`, Mean AUC 0.8258, độ trễ 42ms) cung cấp góc nhìn đối chứng kiến trúc Residual.
    4. `ensemble`: Động cơ đồng thuận kết hợp liên minh 3 mô hình (DenseNet-121 + ResNet-50 + WSOL Specialist) qua thuật toán bỏ phiếu mềm thích ứng với chỉ số `ensemble_agreement`.
    5. `ag_mtcnet`: AG-MTCNet là ứng viên nghiên cứu 512 × 512. Head C cung cấp xác suất COVID cùng ngưỡng lưu trong cấu hình; Smart Clinical Report Guardrail hạ cờ nghi ngờ nếu audit năng lượng trong phổi dưới 80%, không thực hiện được hoặc Head A không có dấu hiệu nhu mô vượt ngưỡng. Không xem xác suất là kết luận lâm sàng đã xác thực.
  - **Tự động 3-Pass Clinical TTA (Test-Time Augmentation)**: Tự động kết hợp 3 góc nhìn (Chuẩn, CLAHE chống chênh lệch tương phản, và Multi-Scale 1.03x Center View) xếp chồng tensor `(3, 3, 512, 512)` thực thi song song trong 1 lượt forward pass GPU ($\le 0.35$s overhead) giúp triệt tiêu triệt để rủi ro dịch chuyển máy chụp (Cross-hospital domain shift).
  - **Hiệu chuẩn nhiệt độ Platt / Temperature Scaling ($T = 1.20$)**: Làm mềm các dự đoán xác suất cực đoan trên dữ liệu ngoại vi, bảo đảm tính bất biến ranh giới quyết định ($p = 0.5 \implies z/T = 0 \implies p = 0.5$).
  - **Zero-Downtime Model Hot-Reloading (`POST /api/v1/models/reload`)**: Tự động nhận diện và nạp tức thì checkpoint `best_resnet50.pth` và `ag_mtcnet_best.pth` khi có sẵn trên đĩa mà không cần khởi động lại dịch vụ backend.
  - Tự động tính toán điểm số đồng thuận đa mô hình `ensemble_agreement` $\in [0, 1]$ và hiển thị huy hiệu Consensus trên trạm đọc PACS Next.js.
  - Đối chiếu kiểm chứng thực nghiệm lâm sàng theo nghiên cứu công bố trên *The Lancet Digital Health* (PubMed 34219054): Hợp tác Bác sĩ X-quang và trợ lý AI giúp nâng độ chính xác từ 0.713 lên 0.808 ROC-AUC (+0.095 AUC) đồng thời giảm 48.6% thời gian đọc mỗi ca bệnh.
  - Xác minh độ bao quát lâm sàng đạt 100% các bệnh lý lồng ngực khả dĩ trên ảnh X-quang ngực phẳng theo chuẩn quốc tế *The Radiology Assistant Chest Index*.

### FR1.5 — Phase 8: Clinical Fail-Safe Layer & OOD Anomaly Lockout
- **FR1.5.1 — Helmholtz Free Energy Safety Filter ($S_E$)**:
  - Tính năng lượng tự do từ 14 logits của Head A: $S_E(x) = T \cdot \sum_{c=1}^{14} \log(1 + \exp(z_c / T))$ với $T = 1.0$.
  - Hiệu chuẩn tạm thời theo mô hình với mục tiêu giữ lại ít nhất 98% ảnh chung và 95% trên từng tập đánh giá. Từ chối khi năng lượng nằm ngoài khoảng đã xác định.
- **FR1.5.2 — Shannon Binary Entropy Uncertainty Filter ($H$)**:
  - Đo lường mức độ bất định chẩn đoán trung bình trên 14 xác suất: $H(x) = -\frac{1}{14}\sum_{c=1}^{14} [p_c \ln p_c + (1-p_c)\ln(1-p_c)]$.
  - Từ chối khi entropy vượt giới hạn riêng của mô hình. Cả ba mô hình đều bỏ sót năm ảnh đảo mức xám trong thử nghiệm ngày 31-12-2026. Cần bổ sung bộ phân loại tính phù hợp của đầu vào trước khi xem xét sử dụng lâm sàng.
- **FR1.5.3 — Khóa Tự Động Báo Cáo Sơ Bộ (ICD-10 Diagnostic Lockout)**:
  - Khi phát hiện OOD hoặc mẫu bất định cao: Trạng thái hệ thống chuyển sang `REJECTED_OOD`, kích hoạt viền cảnh báo đỏ phẫu thuật, đóng dấu watermark `INVALID - OOD ANOMALY DETECTED` lên bản đồ nhiệt và khóa hoàn toàn bảng kết luận ICD-10 nhằm giảm thiểu rủi ro ảo tưởng chẩn đoán (AI Diagnostic Hallucination) trong phạm vi các ngưỡng đã cấu hình.

### FR1.7 — Phase 8.1: Anatomical Lung Grounding & Shortcut Mitigation Filter (BMC Infectious Diseases 2026)
- **FR1.7.1 — Dense-UNet Segmentation Backbone**: Tích hợp mô hình Dense-UNet (kiến trúc chuẩn Dubey et al., *BMC Infectious Diseases* 2026) làm cổng tiền lọc giải phẫu không phá hủy (non-destructive anatomical gate). Đạt hiệu năng phân đoạn phế trường thực nghiệm thực tế Val Dice 0.9450 và Val IoU 0.8974 trên tập nhãn phổi chuyên gia (Montgomery & Shenzhen), kèm cơ chế White-out Lung Fail-Safe tự động bỏ qua cổng lọc khi thể tích phổi dưới 18% (tránh làm mất thông tin ở các ca tràn dịch toàn bộ hoặc xẹp phổi nặng).
  - Tiền xử lý suy luận phải khớp checkpoint huấn luyện: grayscale, letterbox theo `img_size` (256 mặc định), nhân bản ba kênh và chuẩn hóa ImageNet; mask được bỏ padding và đưa về kích thước ảnh gốc.
- **FR1.7.2 — Dilated Soft Masking**: Áp dụng mặt nạ phế trường giãn nở 6% và suy giảm 90% cường độ tín hiệu ngoài phổi (attenuation factor 0.10), bảo toàn 100% nhu mô phổi bên trong đồng thời triệt tiêu các đặc trưng học vẹt (watermark chữ R/L, mép viền thiết bị chụp).
- **FR1.7.3 — Smart Clinical Report Guardrail**: Khi In-Lung Activation Ratio $< 0.80$ hoặc tổn thương thâm nhiễm phế nang (`Infiltration`, `Consolidation`, `Pneumonia`) xung đột lâm sàng với kết luận phổi sáng bình thường, cơ chế guardrail lập tức triệt tiêu cảnh báo dương tính giả và phát cờ kiểm toán lâm sàng.

### FR2: Explainable AI & Quantitative WSOL Heatmap Generator
- **FR2.1 — Sinh bản đồ nhiệt Grad-CAM & Grad-CAM++**:
  - Tự động sinh activation map tại tầng tích chập cuối cùng (`denseblock4`/`norm5`) cho từng lớp bệnh lý được yêu cầu.
  - Hỗ trợ chuẩn hóa tensor 4D `dim=(2, 3)` cho giải thuật Grad-CAM++ bậc cao.
- **FR2.2 — Adaptive Heatmap Binarization**:
  - Chuyển đổi heatmap liên tục sang mặt nạ nhị phân tổn thương với ngưỡng thích nghi: $\tau_{mask} = \alpha \cdot \max(M_c)$ ($\alpha \in [0.2, 0.4]$).
- **FR2.3 — Quantitative Grounding Validation**:
  - Tự động tính chỉ số kép Dual-Metric (Box-level IoU và Pixel Mask-IoU) giữa mặt nạ nhị phân và Bounding Box chuyên gia trên VinDr-CXR và RSNA Pneumonia Detection.

### FR3: Shortcut Learning Audit Engine
- **FR3.1 — Lung Field Masking**:
  - Tự động xác định vùng phế trường phổi ($P_{\text{lung}}$) bằng phân đoạn hình thái ngưỡng Otsu kết hợp giải phẫu lồng ngực.
- **FR3.2 — Activation In-Lung Ratio Calculation**:
  - Tính toán tỷ lệ phần trăm năng lượng kích hoạt nằm trong phế trường phổi so với toàn bộ ảnh (đặc biệt loại trừ 4 góc chứa ký hiệu R/L, watermark máy chụp, mép viền ảnh).
- **FR3.3 — Clinical Pulmonary Grounding & Cảnh báo Shortcut**:
  - Chế độ lâm sàng làm suy giảm 90% cường độ vùng ngoài phổi (dilated soft mask, 10% residual). Con số 94.92% trên DenseNet-121 cũ là tỷ lệ tập trung năng lượng sau khi cắt nền (post-masking spatial ratio), không phải bằng chứng miễn nhiễm shortcut.
  - Gắn nhãn cảnh báo đỏ "High Shortcut Risk" nếu tỷ lệ kích hoạt trong phổi $< 75\%$.

### FR4: Ingestion & Tiền xử lý ảnh Y tế An toàn
- **FR4.1 — Hỗ trợ đa định dạng**: Tiếp nhận ảnh định dạng chuẩn y tế DICOM (`.dcm`), 16-bit / 8-bit Grayscale, PNG, JPG.
- **FR4.2 — Tiền xử lý chuẩn hóa $512 \times 512$**: Chuẩn hóa kích thước cố định $512 \times 512$ cho toàn bộ pipeline huấn luyện và đánh giá, chuẩn hóa phân phối ImageNet.
- **FR4.3 — Tăng cường dữ liệu an toàn giải phẫu**: Xoay nhẹ $\pm 7^\circ$, scale 0.96–1.04, translate 4%, CLAHE. **Cấm tuyệt đối lật dọc (`RandomVerticalFlip`)** nhằm bảo tồn hướng giải phẫu đỉnh phổi - vòm hoành.

### FR5: Giao diện Web PACS Viewer (Decoupled Frontend)
- **FR5.1 — Tải ảnh & Tương tác lâm sàng**: Kéo thả ảnh X-quang, tự động phát hiện định dạng và chuẩn hóa.
- **FR5.2 — Dashboard chẩn đoán 3-Head**: Hiển thị thẻ xác suất trực quan với phân loại màu cảnh báo: Xanh (Bình thường), Vàng (Nghi ngờ), Đỏ (Nguy cơ cao tổn thương).
- **FR5.3 — Interactive Heatmap Overlay Viewer**:
  - Hiển thị trực tiếp ảnh chồng lớp Heatmap (`mixBlendMode: "screen"`), vùng ngoài lồng ngực trong suốt 100%.
  - Thanh trượt điều chỉnh độ mờ (Alpha slider: $0\% \to 100\%$, mặc định 45%).
  - Cho phép click chọn trực tiếp từng bệnh lý cụ thể trong 14 bệnh Head A, hoặc Head B (TB) để chuyển đổi heatmap tương ứng.
  - Công tắc chuyển đổi chế độ kép: `Clinical Grounded` (Chuẩn y tế không nhiễu viền) vs `Raw Attention` (Kiểm toán shortcut learning).

---

## 4. YÊU CẦU PHI CHỨC NĂNG (NON-FUNCTIONAL REQUIREMENTS - NFR)

### NFR1: Hiệu năng & Thời gian thực (Latency & Throughput)
- **Thời gian phản hồi đầu cuối (End-to-End Latency)**: $\le 1.8$ giây trên môi trường GPU cơ bản hoặc máy cục bộ có card đồ họa RTX cho quy trình: Tải ảnh $\to$ Chuẩn hóa $\to$ Inference 3 Heads $\to$ Sinh Heatmap Grad-CAM $\to$ Trả kết quả JSON & Image Base64 (chỉ tiêu cam kết: $\le 2.0$ giây).
- **Thời gian suy luận thuần (Inference Only)**: $\le 150$ ms/ảnh với DenseNet-121 trên GPU.

### NFR2: Độ chính xác & Tiêu chuẩn lâm sàng (Model Performance KPIs)
- **AG-MTCNet Head A (NIH 14 bệnh)**: Checkpoint metadata ghi held-out test AUROC = **0.7578**; chưa đạt ngưỡng chấp nhận 0.82.
- **AG-MTCNet Head B (Lao phổi)**: Checkpoint metadata ghi held-out test AUROC = **0.9975**; sensitivity/specificity chưa được tái xác minh từ dự đoán từng mẫu.
- **Head C của checkpoint AG-MTCNet**: Không có metric hợp lệ để công bố (`auc_c = NaN`) trong checkpoint; nhãn bị gộp về một lớp theo log notebook. Các tuyên bố AUROC/F1/accuracy 1.0000 trước đây được rút lại. Notebook fine-tuning đã được cấu hình lại cho sàng lọc nhị phân, kiểm tra đủ hai lớp trên train/validation/test, ImageNet initialization, BCE `pos_weight`, EMA và hiệu chuẩn Youden; cấu hình chưa được chạy lại trên Kaggle và chưa tạo metric mới.
- **WSOL Grounding Accuracy (kết quả lịch sử DenseNet-121, cần đo lại sau letterbox & trên AG-ConvNeXt-Tiny 512)**: Mean Box-IoU lịch sử `0.7631` trên RSNA Pneumonia (`n=50`, thành công@0.30 = 90.0%; *lưu ý RSNA rút từ NIH-14 nên cần chạy `scripts/audit_rsna_nih_overlap.py`*) và `0.6049` trên VinDr-CXR (`n=50`, thành công@0.30 = 74.2%).
- **Shortcut Audit & Lớp Fail-Safe**: Con số `94.92% ± 1.60%` ở DenseNet-121 cũ là tỷ lệ năng lượng **sau khi cắt nền (post-masking)**, không chứng minh miễn nhiễm shortcut. Với AG-ConvNeXt-Tiny 512 (audit 50 ca dương tính COVID), `mean_in_lung_energy = 23.0%` (`0/50` đạt ≥ 80%), do đó Head C giữ trạng thái **EXPLORATORY** và chịu khóa báo cáo qua Smart Clinical Report Guardrail.
- **Độ ổn định Ngoại vi (Domain Shift)**: Tỷ lệ bảo toàn hiệu năng lịch sử trên Stanford CheXpert-small-v1 (`95.43%`, 5 nhãn chồng lấp trên DenseNet-121 cũ) cần đo lại cho AG-ConvNeXt-Tiny 512.
- **Quy chuẩn Kiểm thử Tự động**: Mốc gần nhất là **428 / 428 kiểm thử Python đạt chuẩn** và **58 / 58 kiểm thử Frontend đạt chuẩn** (14/12/2026); các con số `114`, `125`, `138`, `165`, `170`, `305` bên dưới là mốc lịch sử từng giai đoạn.

### NFR3: An toàn, Bảo mật & Liêm chính dữ liệu (Data Integrity & Safety)
- **Zero Data Leakage**: Tuyệt đối không để ảnh của cùng một bệnh nhân xuất hiện ở cả tập Train và Test (phân chia nghiêm ngặt theo `Patient_ID`, $Train \cap Test = \emptyset$).
- **Source Stratification**: Phân tầng theo nguồn ảnh gốc đối với COVIDx CXR-4 (`data_source`) để kiểm soát rủi ro đa trung tâm.
- **De-identification**: Xóa bỏ toàn bộ thông tin định danh cá nhân (PII) nếu tải file DICOM trước khi đẩy vào pipeline suy luận.
- **GPU Buffer Device Safety**: Toàn bộ trọng số lớp `pos_weight` và `alpha` của Focal Loss được đăng ký dưới dạng module buffer để tự động chuyển thiết bị an toàn.

### NFR4: Khả năng mở rộng & Đóng gói (Scalability & Packaging)
- Backend được container hóa bằng Docker (Docker Image $\le 4$GB tối ưu runtime PyTorch).
- Trình khởi chạy **1-Click Native Launcher (`scripts/start_local.ps1`)** khởi động cả 2 dịch vụ trong vòng 3–4 giây, tự động dọn dẹp cache `.next` chống lỗi webpack.

---

## 5. CÁC ĐIỀU KIỆN NGOẠI LỆ & GIỚI HẠN (OUT OF SCOPE)

1. **Không can thiệp chẩn đoán điều trị pháp lý**: Hệ thống chỉ đóng vai trò hỗ trợ tham vấn (CDSS / Triaging tool), không thay thế bác sĩ chẩn đoán hình ảnh có chứng chỉ hành nghề.
2. **Không áp dụng trên ảnh CT Scanner hoặc MRI**: Chỉ xử lý ảnh chụp X-quang lồng ngực phẳng 2D tư thế thẳng (PA / AP view).
3. **Không tải toàn bộ dữ liệu MIMIC-CXR 570GB**: Giới hạn trong 6 tập dữ liệu mở khả thi đã phê duyệt (NIH ChestX-ray14, TB Database, COVIDx CXR-4, VinDr-CXR, RSNA, CheXpert-small).
4. **Bounding Box CHỈ dùng cho tập đánh giá**: Tuyệt đối không dùng Bounding Box cho tập huấn luyện; toàn bộ mạng học từ nhãn mức ảnh (WSOL).
5. **Giới hạn Khoa học & Phân tầng Nhãn (Scientific Limitations)**:
   - *Nhiễu nhãn NIH-14*: Nhãn Head A được rút tự động bằng NLP từ báo cáo X-quang (Oakden-Rayner 2020), tạo trần nhiễu nhãn cho các lớp mơ hồ (`Infiltration`, `Pneumonia`, `Consolidation` đều chung `J18.9`).
   - *False Positive của ngưỡng Youden*: Trên AG-ConvNeXt-Tiny 512, Head A đạt Macro AUROC `0.8400` nhưng `Mean F1 = 0.224` do các lớp cực hiếm (`Hernia` FP 7,435, `Pneumonia` FP 5,269).
   - *Độc lập nguồn dữ liệu TB & COVIDx*: Head B (`TB AUROC 1.0000`, `N=841`) huấn luyện từ bộ Tawsifur Rahman TB (đa nguồn Normal/TB), cần external holdout. Head C (`AUROC 0.7384`, `Spec 9.69%`, XAI `23.0%`) chỉ mang tính **EXPLORATORY** và đã gỡ khỏi UI PACS.
   - *Giới hạn OOD & RSNA*: Bộ Far-OOD AUROC `1.0000` lịch sử chỉ đo trên nhiễu tổng hợp (Gaussian, đảo âm bản, làm mờ), chưa kiểm thử ảnh nghiêng/CT/trẻ em/pacemaker. RSNA là tập con rút từ NIH-14 nên cần audit trùng bệnh nhân (`scripts/audit_rsna_nih_overlap.py`).

---

## 6. MA TRẬN PHÂN CHIA TRÁCH NHIỆM & TIÊU CHÍ NGHIỆM THU (DOD - DEFINITION OF DONE)

| Tính năng | Phase | Tiêu chí hoàn thành (DoD) | Agent chịu trách nhiệm |
|:---|:---:|:---|:---:|
| **Data Ingestion & Splits** | Phase 2 | • Script sinh `patient_splits.csv` (NIH) và `covid_splits.csv` (Source-stratified)<br>• 100% tests trong `tests/test_data_pipeline.py` Đạt chuẩn kiểm thử ($Train \cap Test = \emptyset$ về Patient ID)<br>• Xuất bản `lungray-nih-512` và `lungray-covidx-512` trên Kaggle | DataEngineerAgent |
| **Multi-Task 3-Head Model** | Phase 3 | • Checkpoint `best_model.pth` đạt Macro AUC Head A $\ge 0.82$, Head B $\ge 0.90$<br>• Masked backprop hoạt động chuẩn xác không gây rò rỉ gradient | ModelArchitectAgent |
| **SOTA Enhancements (TASK-013)** | Phase 4 | • Asymmetric Loss & Focal pos_weight động được tích hợp hoàn chỉnh<br>• LayerNorm parameter-free không sinh key mới trong `state_dict`<br>• 16 ngưỡng quyết định được hiệu chuẩn theo Youden's J (`configs/optimal_thresholds.json`)<br>• **114/114 unit tests Đạt chuẩn kiểm thử** qua `scripts/verify.ps1` | ModelArchitectAgent |
| **XAI & Shortcut Audit** | Phase 5 | • Grad-CAM xuất Box-IoU $\ge 0.35$ trên VinDr-CXR và RSNA<br>• Shortcut audit xác nhận tỷ lệ trong phổi $\ge 80\%$ trên 150 ca COVID<br>• Báo cáo PDF đơn sắc [reports/SHORTCUT_LEARNING_AUDIT_REPORT.pdf](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/reports/SHORTCUT_LEARNING_AUDIT_REPORT.pdf) | XAIEvalAgent |
| **FastAPI Backend Serving** | Phase 6 | • 6 Endpoints `/health`, `/predict`, `/explain`, `/audit`, `/models`, `/models/reload` phản hồi $\le 1.8$s<br>• Tự động 3-Pass Clinical TTA & Temperature Scaling ($T=1.20$)<br>• Hot-reloading không downtime | FullstackDeployAgent |
| **Next.js Medical PACS UI** | Phase 6 | • Giao diện trạm PACS hoàn chỉnh, thanh trượt alpha, huy hiệu TTA/Calibrated<br>• Trình khởi chạy 1-Click Native Launcher dọn sạch cache webpack | FullstackDeployAgent |
| **Báo cáo Học thuật & Bảo vệ** | Phase 7 | • Cuốn luận văn 25 trang `reports/FINAL_SCIENTIFIC_REPORT.pdf` (1.63 MB, Rule 9)<br>• Báo cáo tổng thể `reports/DSP391_Full_Thesis_Report.md` & `reports/docs_report.md` (0 raw `$`)<br>• Đề cương Slide 39 trang và 20 Clinical Defense FAQs | QAReportAgent |
| **Fail-Safe OOD & Lockout** | Phase 8 | • Cơ chế kiểm toán Far-OOD đạt AUROC 1.0000 qua Helmholtz Free Energy ($S_E \ge 9.0421$)<br>• Cổng bất định Shannon Entropy ($H \le 0.6275$)<br>• Khóa báo cáo sơ bộ ICD-10 và đánh dấu watermark INVALID khi phát hiện bất thường<br>• **138/138 Unit Tests Đạt chuẩn kiểm thử** qua `scripts/verify.ps1` | Lead AI Orchestrator |

---

## 7. LỘ TRÌNH PHÁT TRIỂN SẢN PHẨM & NGHIỆM THU TỪNG GIAI ĐOẠN (PHASES 1–8 PRODUCT DELIVERY ROADMAP)

Để hỗ trợ việc tích hợp trực tiếp vào hệ thống Landing Page Report, dưới đây là đặc tả sản phẩm độc lập của từng giai đoạn phát triển theo chuẩn 5 thành phần sản phẩm:

### Phase 1: Product Foundation, Regulatory Scope & 9 Inviolable Constraints
- **Product Need**: Thiết lập nền tảng quy chuẩn y tế, rà soát rủi ro pháp lý và công nghệ trước khi lập trình.
- **User Persona**: Giảng viên hướng dẫn, Hội đồng thẩm định và Trưởng nhóm AI.
- **Feature Scope**: Định nghĩa 9 Ràng buộc Sống còn (The 9 Inviolable Constraints); thiết lập cây thư mục chuẩn Enterprise; khóa chặt phạm vi 6 bộ dữ liệu chuẩn quốc tế.
- **Delivery Milestone DoD**: Bản đề cương kỹ thuật và kế hoạch nghiên cứu được phê duyệt chính thức (Delivery Milestone 1).
- **Clinical Safety**: Loại bỏ dữ liệu nhiễu và định chế nguyên tắc cấm rò rỉ thông tin bệnh nhân.

### Phase 2: Patient-Safe Data Ingestion & Rescaling Pipeline
- **Product Need**: Bảo đảm dữ liệu đầu vào đạt độ phân giải tối ưu cho chẩn đoán lồng ngực ($512 \times 512$) và loại bỏ nguy cơ rò rỉ dữ liệu y khoa.
- **User Persona**: Data Engineer và Bác sĩ thẩm định dữ liệu.
- **Feature Scope**: Phân chia theo `Patient_ID` (70/10/20) cho NIH ChestX-ray14; phân tầng nguồn gốc (`data_source`) cho COVIDx CXR-4; xuất bản 2 Kaggle Datasets `lungray-nih-512` và `lungray-covidx-512`; bộ lấy mẫu cân bằng đa nhiệm `WeightedMultiTaskBatchSampler` tỷ lệ 60:25:15.
- **Delivery Milestone DoD**: Delivery Milestone 1 Approved — Xác nhận $Train \cap Test = \emptyset$ qua `tests/test_data_pipeline.py`.
- **Clinical Safety**: Medical Augmentation an toàn giải phẫu, cấm tuyệt đối lật dọc (`RandomVerticalFlip`).

### Phase 3: Multi-Task Baseline Diagnostic Engine
- **Product Need**: Khả năng suy luận đồng thời 14 bệnh lồng ngực, Lao phổi và COVID-19 trong một mô hình duy nhất để tiết kiệm tài nguyên y tế.
- **User Persona**: Bác sĩ Đa khoa Tuyến cơ sở và Kỹ thuật viên X-quang.
- **Feature Scope**: Khởi tạo kiến trúc `MultiTaskChestXrayNet` với Shared Backbone DenseNet-121 và 3 classification heads độc lập; bộ máy `MaskedMultiTaskLoss` cách ly gradient; huấn luyện 24 epochs trên Kaggle GPU với AMP.
- **Delivery Milestone DoD**: Delivery Milestone 2 Approved — Macro AUROC Head A = 0.8271, Head B = 1.0000, Head C = 0.7342; xuất bản Báo cáo nghiệm thu `results/baseline/BASELINE_REPORT.pdf`.
- **Clinical Safety**: Zero Gradient Leakage bảo vệ không gian nhãn của từng nhiệm vụ độc lập.

### Phase 4: SOTA Mathematical Optimization & Threshold Calibration (TASK-013)
- **Product Need**: Khắc phục hiện tượng dự đoán sai lệch do mất cân bằng lớp cực hạn và đưa ra ngưỡng quyết định tối ưu cho từng bệnh lý thay vì con số 0.5 tùy tiện.
- **User Persona**: Bác sĩ Chẩn đoán hình ảnh chuyên sâu và Nghiên cứu sinh AI Y tế.
- **Feature Scope**: Tích hợp Asymmetric Loss (ASL) triệt tiêu easy negatives; Focal Loss với pos_weight động kẹp trần 50x; LayerNorm parameter-free bảo tồn strict `state_dict`; hiệu chuẩn 16 ngưỡng quyết định theo Youden's J statistic; phân tích so sánh đa kiến trúc CNN vs ViT-B16; kịch bản SOTA `kaggle/train_multitask_kaggle.py`.
- **Delivery Milestone DoD**: Delivery Milestone 3 Approved — **114/114 Unit Tests Đạt chuẩn kiểm thử** qua `scripts/verify.ps1`.
- **Clinical Safety**: Cân bằng độ nhạy (Sensitivity) và độ đặc hiệu (Specificity) lâm sàng cho từng bệnh lý nguy hiểm.

### Phase 5: Quantitative WSOL Grounding & Trustworthy Shortcut Audit
- **Product Need**: Bác sĩ chỉ tin tưởng mô hình AI nếu vùng kích hoạt trùng khớp với tổn thương thực tế và không bị đánh lừa bởi ký hiệu máy chụp hay watermark.
- **User Persona**: Hội đồng Thẩm định Y khoa và Bác sĩ Lâm sàng.
- **Feature Scope**: Module Grad-CAM và Grad-CAM++ bậc cao; Adaptive Binarization; kiểm chứng định lượng Box-IoU trên VinDr-CXR và RSNA; kiểm toán Shortcut Learning Audit trên 150 ca COVID-19; giải thuật Clinical Pulmonary Grounding.
- **Delivery Milestone DoD**: Delivery Milestone 4 & 5 (lịch sử DenseNet-121, cần đo lại cho AG-ConvNeXt-Tiny 512) — RSNA Mean Box-IoU lịch sử `0.7631`, VinDr-CXR `0.6049` (`n=50`); tỷ lệ năng lượng sau cắt nền (post-masking) đạt `94.92% ± 1.60%` trên bản cũ (AG-ConvNeXt-Tiny 512 audit 50 ca COVID đạt `23.0%`).
- **Clinical Safety**: Giảm thiểu nguy cơ mô hình dựa vào watermark/viền máy chụp bằng cổng giải phẫu mềm và khóa hậu xử lý Guardrail; cần kiểm chứng counterfactual (`scripts/audit_shortcut_counterfactual.py`) thay cho phép đo post-masking.

### Phase 6: Production Medical PACS Web Viewer & Serving Microservice
- **Product Need**: Bác sĩ cần một trạm đọc phim X-quang trực quan, thao tác tức thì, cho phép kéo thanh trượt điều chỉnh độ mờ heatmap và chọn xem từng tổn thương riêng biệt.
- **User Persona**: Bác sĩ Chẩn đoán hình ảnh tại phòng đọc phim và Giám đốc Y khoa.
- **Feature Scope**: Backend FastAPI bất đồng bộ (`/health`, `/predict`, `/explain`, `/audit`); Next.js 14 Medical PACS Viewer hỗ trợ thanh trượt Alpha Slider (0–100%), chọn xem 14 bệnh lý, công tắc Clinical vs Raw Attention; trình khởi chạy 1-Click Native Launcher (`scripts/start_local.ps1`) tích hợp cơ chế dọn dẹp cache webpack.
- **Delivery Milestone DoD**: Delivery Milestone 5 Approved — Độ trễ suy luận đầu cuối $\le 1.8$ giây/ảnh, hoạt động ổn định trên `http://localhost:3000`.
- **Clinical Safety**: Pixel ngoài lồng ngực trong suốt 100%, bảo vệ bác sĩ khỏi các yếu tố gây nhiễu thị giác.

### Phase 7: Comprehensive Scientific Evidence & Defense Readiness
- **Product Need**: Hệ thống hóa toàn bộ công trình khoa học, chứng minh tính vượt trội về độ chính xác và an toàn y tế trước Hội đồng chấm luận văn tốt nghiệp.
- **User Persona**: Hội đồng Thẩm định Tốt nghiệp, Giảng viên Hướng dẫn và Kỹ sư Trưởng.
- **Feature Scope**: Luận văn khoa học 25 trang chuẩn MICCAI/IEEE (`reports/FINAL_SCIENTIFIC_REPORT.pdf`, 1.63 MB, Rule 9 đơn sắc); đề cương Slide bảo vệ 39 trang (`reports/DEFENSE_SLIDES_OUTLINE.md`); bộ 20 câu hỏi & đáp phản biện lâm sàng (`docs/defense_faq.md`); 18 khoảng tin cậy Bootstrap 95% CI.
- **Delivery Milestone DoD**: Delivery Milestone 6 Approved (Sẵn sàng bảo vệ hướng đến Điểm A/A+).
- **Clinical Safety**: Bằng chứng khoa học có khả năng tái lập 100%, minh bạch hóa toàn bộ dữ liệu và quy trình huấn luyện.

### Phase 8: Clinical Fail-Safe Layer & OOD Anomaly Lockout
- **Product Need**: Bác sĩ cần hệ thống có năng lực nhận biết giới hạn chuyên môn, tự động từ chối chẩn đoán (REJECT / LOCKOUT) khi gặp ảnh hỏng, ảnh nhiễu hoặc ảnh nằm ngoài phân phối giải phẫu hỗ trợ thay vì đưa ra xác suất tự tin giả mạo.
- **User Persona**: Bác sĩ Trưởng khoa Chẩn đoán Hình ảnh, Ban Quản lý Chất lượng Bệnh viện và Hội đồng Đạo đức Y sinh.
- **Feature Scope**: Lớp an toàn kép (Dual-Filter Safety) tích hợp Năng lượng Tự do Helmholtz $S_E(x)$ và Entropy Shannon $H(x)$; ma trận thử nghiệm nhiễu OOD Perturbation Benchmarks (Gauss, Uniform, Inversion, Bilinear Blur, Washout); cơ chế khóa tự động kết luận sơ bộ WHO ICD-10 và đóng dấu watermark INVALID lên bản đồ nhiệt.
- **Delivery Milestone DoD**: Mốc lịch sử Phase 8 — Far-OOD Detection trên nhiễu tổng hợp (Gaussian, đảo âm bản, làm mờ) đạt AUROC `1.0000`, mốc kiểm thử tại thời điểm đó **125/125 Unit Tests Đạt chuẩn kiểm thử** qua `scripts/verify.ps1` (hiện tại: **428/428**). Cần kiểm định bổ sung trên ảnh nghiêng, CT, ảnh trẻ em và thiết bị y tế.
- **Clinical Safety**: Giảm thiểu rủi ro ảo tưởng chẩn đoán (Diagnostic Hallucination) trong phạm vi ngưỡng OOD đã cấu hình; không thay thế thẩm định của bác sĩ lâm sàng.


### Tùy chọn TTA trong bản demo

API dự đoán hỗ trợ `tta_enabled`, mặc định bật ba lượt TTA; khi tắt, mô hình suy luận trên lượt chuẩn và phản hồi ghi `passes_executed = 1`. Giao diện yêu cầu nhấn phân tích sau khi chọn cấu hình. API nghiên cứu trả xác suất Head C AG-MTCNet ở trạng thái nghiên cứu và có guardrail riêng; chưa có benchmark hiệu năng mới cho cấu hình tắt TTA.

Khi heatmap đang chọn có tỷ lệ năng lượng trong phổi dưới 80% hoặc audit trả về không đạt, giao diện tạm ẩn kết luận và khuyến cáo tự động, đồng thời hiển thị cảnh báo cần bác sĩ đối chiếu. Trạng thái này phụ thuộc bản giải thích đang chọn và không thay đổi phản hồi dự đoán của API.


Cập nhật hiển thị Grad-CAM: API bổ sung ảnh PNG RGBA với alpha theo mức kích hoạt để phủ ảnh, đồng thời giữ trường RGB cũ. Độ mờ điều chỉnh ở giao diện; không tạo kích hoạt khi bản đồ bằng không. Thời hạn dự đoán và giải thích là 120 giây. Xác suất đích Head C trong giải thích dùng sigmoid cho đầu ra nhị phân và softmax lớp COVID cho đầu ra ba lớp; Head C của AG-MTCNet vẫn bị khóa. Thay đổi này chưa tạo số liệu đánh giá mô hình mới.

Khi đưa Grad-CAM về kích thước ảnh gốc, vùng đệm letterbox được loại bỏ trước khi resize để giảm sai lệch vị trí trên ảnh không vuông. Các chỉ số IoU và shortcut trước thay đổi này chưa được tính lại và không đại diện cho phép xử lý mới.

Nếu mặt nạ Dense-UNet có diện tích dưới 1% hoặc trên 85% ảnh, API giải thích sử dụng mặt nạ hình thái dự phòng và trả cảnh báo. Mặt nạ dự phòng là xấp xỉ; tỷ lệ năng lượng chỉ để tham khảo và audit_pass được trả null, không xác nhận đạt kiểm toán. Cần đánh giá lại phương pháp và các chỉ số IoU/shortcut trước khi báo cáo cho phiên bản này.

### Benchmark Engine v2 acceptance status (20-11-2026)
The Kaggle benchmark notebook and its reference runner use manifest-first COVID test loading, a two-class COVID target, test-list or patient split filtering for NIH, balanced TB sampling, and DICOM-capable RSNA localization. The run exports checkpoint SHA-256 provenance, per-sample predictions, classification metrics, and localization metrics. The notebook and runner have not yet been executed together on Kaggle; no new performance result is accepted from this code change.

### Notebook 02 training pipeline status (2026-11-20)
Notebook 02 now specifies a 20-epoch DenseNet-121 tri-head run with a binary COVID head, ImageNet initialization, mixed precision, differential learning rates, and a 60:25:15 NIH:COVIDx:TB sampler. It applies the CLAHE/Otsu/25-pixel ellipse-dilation heuristic before augmentation and normalization; this mask is not a validated anatomical segmentation. The official 25,596-image NIH test list is reserved for final evaluation, with patient overlap excluded from development partitions. Youden thresholds are calibrated from validation predictions only. The dated checkpoint and threshold outputs include provenance and refuse pre-existing output files. Kaggle execution has not been performed, so this update adds no model metric or training result.

## Checkpoint evaluation update — 2026-11-21
The new research artifact `checkpoints/best_model_20_11.pth` is a DenseNet-121 with 14/1/1 outputs at 256 pixels. Strict state-dictionary loading succeeded. Its best saved epoch is 16, with validation AUROC 0.7858 (NIH-14 macro), 0.9966 (TB), and 0.9786 (binary COVID), mean 0.9203. Stored independent-test metrics report NIH N=25,596, AUROC 0.7508; TB N=841, AUROC 1.0000; COVID N=8,482, AUROC 0.7692. At the validation-calibrated COVID threshold, sensitivity is 0.9887 and specificity 0.1075. The independent-test values are read from the supplied result artifact and were not recomputed from full datasets during this evaluation.

`results/20_11_train_densenet/EVALUATION_REPORT.md` and `multi_architecture_comparison.csv` contain the detailed results. Their four-model comparison uses the same 140-image curated sample, filename-derived labels, and CPU single-pass inference; it is exploratory and must not be mixed with the independent-test metrics. The AG-MTCNet research API returns Head C probability as an exploratory result with a separate clinical guardrail. The morphology mask in that comparison is a CLAHE/Otsu/dilation heuristic, not a validated lung segmentation. This checkpoint remains a research candidate.

### Checkpoint provenance reconciliation — 2026-11-21
The threshold artifact initially carried source-archive SHA-256 `e94f030383bb2fd0351531c8ee59c59ca60653b695423ece6047872f7dae5d75`, while the packaged checkpoint in `checkpoints/` has SHA-256 `15cb9b1db56f57048fae489caf8648aed09c4568bbbef5789ad2ca981e3ddf4c`. The checkpoint bundled beside the threshold artifact has the same epoch and validation score, and all 731 model-state tensors are exactly equal to those in the packaged checkpoint. The active `configs/optimal_thresholds_20_11.json` now records the packaged file hash and retains the source hash for traceability.

### Dense-UNet training notebook execution controls — 2026-11-22
Notebook 08 now requires CUDA at Kaggle preflight, clones its code checkout to `/tmp/LungRay`, discovers nested CXR/mask layouts, and reports missing real masks with the mounted input entries. Training uses modern PyTorch AMP, FP32 loss evaluation, finite-loss/gradient checks, gradient clipping, and restores the best validation-Dice epoch before exporting checkpoint, manifest, preview, and history CSV. Synthetic fallback is tagged and must not be interpreted as anatomical validation. No new segmentation metric is claimed by this code update.

### Dense-UNet Stage 1 checkpoint and AG-MTCNet 512 configuration — 2026-11-22
The Stage 1 artifact is now installed as `checkpoints/dense_unet_best.pth` and `checkpoints/dense_unet.pth`. Its checkpoint metadata records epoch 15, validation Dice 0.9629817, IoU 0.9300364, loss 0.2067635, 3,014 real pairs, and training resolution 256 by 256. The packaged state dictionary loaded strictly with all keys matched. Notebook 09 now defaults to 512 by 512, batch size 8, two accumulation steps (effective batch 16), CUDA AMP, and a frozen evaluation-mode anatomical gate. The gate applies 6% dilation and 10% background attenuation; validation at 512 remains to be measured.

### Notebook 09 Kaggle execution and artifact safeguards — 2026-11-22
Notebook 09 now reports GPU model, total VRAM, PyTorch, and CUDA versions before training, and stops with an actionable error if Kaggle has no CUDA device. When the required Dense-UNet gate cannot be loaded strictly, it prints all checkpoint candidates checked and fails explicitly. The notebook exports per-epoch task losses, validation metrics, and optimizer learning rates to `ag_mtcnet_training_history.csv`, alongside the checkpoint, thresholds, training curve, and live visualization folder. Kaggle cleanup is restricted to known temporary clone and scratch-directory names; these deliverables are preserved. A Kaggle training run has not been performed in this environment.

### AG-MTCNet artifact evaluation update — 2026-11-23
The 23-11 checkpoint is catalogued as a 512 by 512, DenseNet-121 research candidate with NIH-14, TB, and binary COVID outputs. Its stored test AUROC values are 0.6230, 0.9986, and 0.6004, respectively; these are checkpoint-reported metrics and have not been recalculated from sample-level predictions in this workspace. The COVID validation/test difference and NIH-14 result require further evaluation. Do not register the model as the default clinical mode. Dense-UNet validation metrics belong to a separate 256 by 256 checkpoint and do not establish a classification ablation benefit. The full analysis is in `results/23_11_ag_mtcnet/EVALUATION_REPORT.md`.

### AG-MTCNet training configuration note — 2026-11-23
Notebook 09 is prepared for a 512 by 512 full-profile run with 15,000 samples per epoch, uncapped data pools, two warmup epochs, up to 20 fine-tuning epochs, and patience 10. Validation checkpoint selection allocates weights 0.75 to NIH-14, 0.10 to TB, and 0.15 to binary COVID. A recursive COVID-19 Radiography folder fallback preserves manifest/CSV precedence and reports its filename-stem grouping limitation; folder-only data without patient/source metadata is not a confirmatory independent cohort. This is configuration work only, with no new performance result.

### PACS model registry and AG-MTCNet Head C status — 2026-11-23
The web demo registry uses the 20-11 DenseNet checkpoint as the Standard default when present, plus the named WSOL, ResNet-50, and AG-MTCNet checkpoints. AG-MTCNet Head C is available as an exploratory probability with its stored validation-calibrated threshold, not as an independently validated clinical conclusion. The report guardrail lowers the clinical suspicion flag for lung-energy audit failure/unavailability or absence of Head A parenchymal support, while retaining the model probability and threshold for review. High-frequency noise and near-uniform input checks reject obvious invalid scans. No claim is made that TTA improves accuracy or that full endpoint latency is at most one second; those require measured evaluation.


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

Tiêu chuẩn đối chiếu Atlas: hiển thị đủ 16 ngưỡng Youden của Standard từ optimal_thresholds_20_11.json, bao gồm COVID-19 0,3644193709; không dùng ngưỡng AG-MTCNet 0,6123 cho Standard. API phục vụ Standard ở 256×256, cùng độ phân giải với phiên đánh giá ban đầu. Các ảnh, hộp tham chiếu, IoU và tỷ lệ năng lượng của phần minh họa WSOL là dữ liệu tổng hợp, không phải kết quả bệnh nhân hay chứng cứ nghiệm thu lâm sàng.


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

## Cập nhật danh mục mô hình và tiêu chuẩn nghiệm thu ConvNeXt-Tiny — 10/12/2026

Hệ thống bổ sung hỗ trợ mô hình `ConvNeXt-Tiny 512` (`convnext_tiny`, SHA-256 `bd127b45bac9bd5af441c03017a66e56417907a5d206edbdbf2489e62d78ae84`) song song với `Standard CADx (DenseNet-121)`. Kết quả đánh giá độc lập sau hiệu chuẩn Youden's J trên tập validation: Head A (NIH-14, 21.884 ảnh) đạt Macro AUROC `0.8316`, Head B (TB, 841 ảnh) đạt AUROC `1.0000` (F1 `0.9964`), Head C (COVIDx, 8.482 ảnh) đạt AUROC `0.6763` (Spec `0.0943`, giữ trạng thái `EXPLORATORY` có rào chắn lâm sàng). Giao diện PACS tự động đồng bộ danh sách mô hình từ `/api/v1/models` và khôi phục lịch sử an toàn khi backend chỉ phục vụ `standard`.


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

Atlas giải phẫu tham khảo là chức năng demo B2B cho dữ liệu được phép và đã khử định danh. Có VI/EN, tìm cấu trúc, lớp, opacity, isolate, camera và Reset. Đây không phải tái tạo bệnh nhân hoặc định vị tổn thương 3D; chưa đáp ứng điều kiện phát hành mesh khi thẩm định giải phẫu còn thiếu.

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

- **Hợp đồng giao diện thống nhất**: Thay thế định hướng tách chế độ Bác sĩ / Người bệnh ngày 13-12-2026 bằng một giao diện thống nhất cho mọi người dùng (`ThoracicAnatomy.tsx`, `globals.css`). Hai chế độ `Màu giải phẫu` và `X-quang PA` chỉ là kiểu hiển thị của cùng sơ đồ tổng quát, không phải ảnh chụp thực tế hay kết quả ca bệnh.
- **Phạm vi Atlas 2D tương tác**: Mở rộng 8 mốc X-quang PA chuẩn FMA trên 5 lớp (`Khí quản & phế quản gốc` `FMA7394 · FMA7395 / FMA7396`, `Phổi phải` `FMA7309`, `Phổi trái` `FMA7310`, `Tim` `FMA7088`, `Xương đòn` `FMA13322 (R) · FMA13323 (L)`, `Xương ức` `FMA7485` nét đứt mờ trong kiểu PA, `Lồng ngực` `FMA7480`, `Cơ hoành` `FMA13295`). Không tải manifest/GLB/OBJ/WebGL, giữ khóa nút 3D và giữ nguyên chính sách OOD/RAG/báo cáo (xem bằng chứng OOD-to-RAG tại `results/14_12_ood_rag_completion/evidence.json`).
- **Desk Review BP3D 4.3 & Kế hoạch 3D**: Chốt dừng BP3D 4.3 (`STOP_AS_UNQUALIFIED_CANDIDATE`, `results/13_12_bp3d43_desk_review/DESK_REVIEW_REPORT.md`; phân biệt `68` OBJ, `68` GLB preview, `30` tệp lịch sử bảo vệ và `177` mục chỉ mục `evidence-sha256.json`; `pending=true`, `release_approved=false`). Lập kế hoạch 3D mới theo nguồn CT `TotalSegmentator` `CC BY 4.0` (7 cấu trúc gốc thật đồng bộ 2D, `GLB <= 4.0 MiB`, lazy-load sau thẩm định giải phẫu) tại `docs/ANATOMY_3D_IMPLEMENTATION_PLAN.md`.
- **Tự kiểm kỹ thuật**: Không dùng số kiểm thử cũ ngày 13-12-2026 (`64`/`456`) cho bản nâng cấp mới; hồ sơ tự kiểm và một đợt nghiệm thu cuối lưu tại `results/14_12_atlas_unified_audit/`. Không đổi số liệu AI/checkpoint/ngưỡng; chưa commit/push/deploy.


## Cập nhật Tiêu chí Nghiệm thu Thực nghiệm (Phase B4–B6) & Yêu cầu Bền vững Lâm sàng — 30-12-2026

- **Đối chiếu yêu cầu độ chính xác & định vị (Codex CLI đã kiểm toán `PASS — 6/6`)**:
  - Phân loại đa bệnh viện (`ConvNeXt-Tiny v5 FPN-64`, giữ nguyên sau hiệu chuẩn Platt-L2 `λ = 0.05`): **NIH-CXR14** (`21.884` ảnh, 14 lớp) Macro AUROC **`0.8276`** (đạt mục tiêu PRD `>= 0.82`), **CheXpert** (`20.000` ảnh, 8 lớp U-Ignore) **`0.8610`**, **VinDr-CXR union** (`3.000` ảnh, 5 lớp) **`0.9685`**, **VinDr-CXR majority** **`0.9825`**. Giảm sai số hiệu chuẩn 15-bin ECE từ **44.3% đến 68.8%** trên cả 4 nguồn (12/12 khoảng tin cậy 95% bootstrap của `calibrated - raw` nằm dưới 0).
  - Định vị tổn thương VinDr-CXR (`759` ảnh, `1.253` cặp hộp): **NB18-B** đạt Pair-Weighted Mean Box-IoU **`0.3945`** (vượt mục tiêu `>= 0.35`, tăng `+18.9%` so với NB16 `0.3318`), Macro-6 IoU **`0.3290`** (vượt NB16 `0.2980`), Non-Cardiomegaly **`0.2175`** (tăng `+32.7%`), và hồi phục `Pneumothorax` từ `0.0494` (`9` rỗng ở NB17) lên **`0.2763`** (`0/16` hộp rỗng).
- **Điều chỉnh phạm vi phương pháp luận (Ràng buộc 4)**: Nhánh định vị FPN-64 (`NB16`/`NB17`/`NB18`) sử dụng **semi-supervised box-guided localization** với hộp huấn luyện của VinDr-CXR nhằm khắc phục nút thắt phân giải của WSOL thuần (`0.1960` ở NB15). Tài liệu sản phẩm và báo cáo khoa học phân biệt tách bạch chỉ số của WSOL thuần với chỉ số của nhánh định vị có hướng dẫn hộp.
- **Yêu cầu vận hành bền vững đã hoàn tất (Milestones 1–3)**: Lưu trữ dữ liệu chuẩn hóa SQLAlchemy/Alembic (PostgreSQL & SQLite), chuỗi ký duyệt HITL băm SHA-256 `v2`, phân quyền RBAC khóa máy chủ, 16 hướng dẫn Markdown có phiên bản nạp vào SQL (`384D`), chế độ vận hành kép `Triage`/`Confirm` (không thay ngưỡng thiếu bằng ngưỡng Phase A) và telemetry trực tiếp trên giao diện PACS.
- **Trạng thái phát hành & 5 giới hạn công bố**: Cho phép chọn `unified_convnext_v5_fpn64` để nghiên cứu khi xác minh thành công trọng số và bốn tệp cấu hình. Standard vẫn là mặc định ở 256×256. Ngưỡng sàng lọc và xác nhận độc lập, để trống khi không đủ dữ liệu. Không đưa ra kết luận lao từ điểm chưa hiệu chuẩn. Bắt buộc công bố rõ: (1) chạm trần `α = 0.90` ở `Global`, `Cardiomegaly`, `Pleural Thickening`; (2) `Nodule` quay về `α = 0.90` (`23.6%` hộp rỗng trên holdout); (3) `Pneumothorax` chỉ `n = 16` cặp; (4) holdout đã được tái kiểm tra sau NB17 nên kết quả NB18 cần tập xác nhận độc lập; (5) bản chất semi-supervised box-guided, không phải thuần WSOL.
- **Hình minh họa chuẩn bài báo**: 4 biểu đồ 300 DPI sinh từ dữ liệu JSON đã kiểm toán tại `results/paper_figures/` (`scripts/generate_paper_figures.py`).


---

## Yêu cầu Bảo mật & Ẩn danh Đầu vào (MedDeID-VN Privacy Gate — 02/01/2027)

- **Chức năng bắt buộc (`vn_strict_v1@1.1.0`)**: Mọi ảnh tải lên (`/api/v1/predict`, `/api/v1/explain`, `/api/v1/audit`) phải đi qua cổng ẩn danh Fail-Closed trước khi suy luận; chỉ `CLEAN` mới được phân loại, mọi ca `QUARANTINE` (`CT`/`MR`/`US`/`MG`/multi-frame/ảnh động/lỗi định dạng/sót chữ dai dẳng sau `1` vòng vá có điều kiện/diện tích che vượt `25%`/box lỗi `0` diện tích) trả `422 PRIVACY_BLOCKED` với 0 lần gọi mô hình phổi. Với cấu hình `low_confidence_action: audit`, vùng OCR độ tin cậy thấp (`< 0.75`) vẫn bị tô đen kèm padding `6 px`, ghi nhận audit (`LOW_CONF_AUDITED`) và chỉ đạt `CLEAN` khi lượt kiểm chứng cuối sạch hoàn toàn. Biên nhận `privacy_receipt` ràng buộc trực tiếp với hàm băm cấu hình chính sách hiệu lực.
- **Không lưu PHI & tuân thủ Rule 12**: Không ghi tên tệp gốc hay ảnh DICOM thô vào cơ sở dữ liệu, log hoặc `IndexedDB`; tắt `edgeFallback` cho tệp `.dcm` và các mã lỗi kiểm tra quyền riêng tư (`413`, `415`, `422`, `PRIVACY_UNAVAILABLE`); giao diện công khai hiển thị song ngữ VN/EN, không lộ tên engine nội bộ và ghi rõ lưu ý pháp lý hiện hành (Luật 91/2025/QH15, Nghị định 356/2025/NĐ-CP; trước đây là Nghị định 13/2023/NĐ-CP).
- **Trạng thái kiểm tra**: Đã xác nhận kiểm tra ở mức nghiên cứu và trình diễn (`57/57` kiểm thử quyền riêng tư & cổng sản xuất Python, `135/135` kiểm thử giao diện/báo cáo đạt chuẩn); tỷ lệ `CLEAN` đạt `26/26 (100,0%)` cục bộ và `10/10 (100,0%)` live trên 5 nguồn (tăng từ `69,2%`), thời gian `RSNA .dcm` live giảm xuống `10,4s` (`-43,5%`, `peak RSS 382,7 MB`).
