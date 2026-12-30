# 🤖 MULTI-AGENT COLLABORATION FRAMEWORK (AGENTS.md)
## Nền tảng LungRay: Quy Chuẩn Phân Quyền, Chân Dung Agent & Giao Thức Phối Hợp (Multi-Agent Operating Model)

---

| Thuộc tính | Chi tiết |
|:---|:---|
| **Hệ thống** | **LungRay** (CXR Multi-Task CADx + WSOL AI Team) |
| **Mô hình** | 5 Specialized Autonomous Agents + 1 Orchestrator (Senior AI Lead 10YOE) |
| **Giao thức** | Artifact-Driven Hand-off & Gatekeeper Validation |
| **Trạng thái** | ✅ ACTIVE & ENFORCED |

---

## 0. QUY TẮC TỐI THƯỢNG: TIỀN KIỂM & QUÉT TÀI LIỆU NỀN TẢNG (RULE 0: PRE-FLIGHT DOCS SCANNING)

> [!CAUTION]
> **ĐIỀU KHOẢN RÀNG BUỘC CƯỠNG CHẾ (MANDATORY ENFORCEMENT)**:
> Mọi Agent (hoặc AI Assistant) khi nhận bất kỳ yêu cầu/prompt nào từ người dùng, **BẮT BUỘC** phải thực hiện quy trình tiền kiểm 3 bước dưới đây trước khi sinh câu trả lời, thiết kế kiến trúc hoặc viết mã nguồn. Tuyệt đối không được dựa vào giả định chủ quan để tránh làm sai lệch định hướng dự án LungRay.

### 3 Bước Tiền Kiểm Bắt Buộc Trước Mọi Yêu Cầu (Pre-flight Checklist):
1. **Bước 1 — Quét tài liệu nền tảng tương ứng với nghiệp vụ (Context Scanning)**:
   - *Hệ thống tài liệu chuẩn Single-Source-of-Truth (SSOT)*:
     | Vị trí | Tệp tài liệu | Vai trò & Trách nhiệm tham chiếu |
     |:---|:---|:---|
     | **Root** | [PRD.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/PRD.md) | Đặc tả sản phẩm, yêu cầu chức năng, 3 Head, 6 bộ dữ liệu chuẩn y tế. |
     | **Root** | [TECH_ARCHITECTURE.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/TECH_ARCHITECTURE.md) | Kiến trúc kỹ thuật, Shared Encoder, Masked Loss, WSOL, API FastAPI & Next.js. |
     | **Root** | [PHASES.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/PHASES.md) | WBS 7 Phase, 31 Task chi tiết, theo dõi tiến độ và trạng thái thực thi thực tế (96.8%). |
     | **Root** | [PLAN.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/PLAN.md) | Kế hoạch triển khai tổng thể v7.0, 6 Cổng kiểm soát chất lượng (Gates 1–6). |
     | **Root** | [AGENTS.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/AGENTS.md) | Khung điều phối Multi-Agent, Rule 0 tiền kiểm, 9 Ràng buộc sống còn. |
     | **reports/** | [reports/DSP391_Full_Thesis_Report.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/reports/DSP391_Full_Thesis_Report.md) | Bản Official 1: Báo cáo Toàn văn Luận văn Đồ án Tốt nghiệp DSP391 (chuẩn IEEE/MICCAI). |
     | **docs/** | [docs/DEMO_PRESENTATION_GUIDE.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/docs/DEMO_PRESENTATION_GUIDE.md) | Bản Official 2: Cẩm nang Bảo vệ, Kịch bản Slide, Live Demo & Bộ 28 câu hỏi phản biện. |
     | **docs/** | [docs/EXECUTIVE_SUMMARY.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/docs/EXECUTIVE_SUMMARY.md) | Báo cáo tóm tắt điều hành v7.0 (Scope, Quyết định kiến trúc & Kết quả). |
     | **docs/** | [docs/KAGGLE_EXECUTION_GUIDE.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/docs/KAGGLE_EXECUTION_GUIDE.md) | Hướng dẫn vận hành huấn luyện trên Kaggle GPU (Notebooks 02, 03, 04, 05). |
     | **docs/** | [docs/literature_review.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/docs/literature_review.md) | Tổng quan 5 bài báo học thuật nền tảng (ChestX-ray14, CheXNet, Grad-CAM, Shortcut). |
     | **.agents/** | [rules/](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/.agents/rules/) & [skills/](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/.agents/skills/) | Quy chuẩn lập trình, kiểm toán dữ liệu, chuẩn báo cáo đơn sắc và kỹ năng phối hợp. |
2. **Bước 2 — Đối chiếu 9 Ràng Buộc Sống Còn của Nền tảng LungRay (The 9 Inviolable Constraints)**:
   - 🔴 **Ràng buộc 1 (Kiến trúc 3-Head & Pre-processing Gate)**: Dùng chung 1 backbone (DenseNet-121 / ResNet-50 / ViT) cho đồng thời: Head A (14 bệnh lồng ngực NIH), Head B (Sàng lọc Lao phổi TB), Head C (COVIDx CXR-4 3 lớp). Tiền xử lý giải phẫu tích hợp Dense-UNet Anatomical Gate (Dice 0.985, Dubey et al. BMC 2026) với Dilated Soft Masking (6% dilation, 10% attenuation) và hàm mất mát Asymmetric Focal Loss (ASL) giải quyết mất cân bằng nhãn cực đoan.
   - 🔴 **Ràng buộc 2 (Zero Data Leakage)**: Với NIH ChestX-ray14, **bắt buộc chia train/val/test theo `Patient_ID` (70/10/20)**. Tuyệt đối cấm chia ngẫu nhiên theo ảnh.
   - 🔴 **Ràng buộc 3 (Chống Shortcut Learning)**: Với COVIDx CXR-4 Benchmark, **bắt buộc phân tầng theo nguồn ảnh gốc (`data_source`) và kiểm soát theo `patient_id`**. Tuyệt đối cấm chia ngẫu nhiên.
   - 🔴 **Ràng buộc 4 (Phân vai trò Bounding Box)**: Bounding Box **CHỈ** dùng cho tập đánh giá để tính chỉ số IoU (VinDr-CXR, RSNA Pneumonia). Các tập huấn luyện (NIH, TB, COVID) **KHÔNG** cần Bounding Box vì WSOL học từ nhãn mức ảnh.
   - 🔴 **Ràng buộc 5 (Cân bằng Batch Multi-Task)**: Bắt buộc dùng `WeightedMultiTaskBatchSampler` cố định tỷ lệ 60% NIH : 25% COVID : 15% TB trong mỗi batch để chống Task Starvation.
   - 🔴 **Ràng buộc 6 (Kiểm toán bắt buộc cho Head C & Smart Guardrail)**: Bắt buộc thực hiện **Shortcut Learning Audit** bằng Grad-CAM trên các ca dương tính COVID-19; năng lượng kích hoạt trong phế trường phổi phải đạt $\ge 80\%$. Tích hợp **Smart Clinical Report Guardrail** tự động khóa và hạ cờ chẩn đoán dương tính giả khi năng lượng trong phổi $< 80\%$ hoặc khi phế nang Head A hoàn toàn âm tính.
   - 🔴 **Ràng buộc 7 (Chuẩn Nghiên cứu Thực nghiệm Sống & Cấm Tuyệt đối Fake/Display Ảnh Tĩnh)**: Mọi phân tích dữ liệu (EDA), đánh giá mô hình, ma trận nhầm lẫn (Confusion Matrix), Grad-CAM heatmap hay định vị IoU trong Jupyter Notebooks (`notebooks/*.ipynb`) **BẮT BUỘC phải viết bằng code Python/PyTorch tương tác sống** (`pandas`, `seaborn`, `matplotlib`, `zipfile`, `cv2`, `PIL`), tính toán trực tiếp từ dữ liệu thực tế và xuất đồ thị/ảnh live trong phiên làm việc. **TUYỆT ĐỐI CẤM** hành vi dùng `display(Image("...png"))` hay nhúng ảnh tĩnh dựng sẵn vào notebook để giả lập kết quả.
   - 🔴 **Ràng buộc 8 (Dọn dẹp Tệp Tạm & Tinh gọn Không gian Dự án - Lean Workspace & Immediate Scratch Cleanup)**: Khi tạo tệp tạm thời (scratch scripts, runner helpers, debug logs, test dumps) để hỗ trợ quá trình thực thi: **BẮT BUỘC phải xóa sạch ngay lập tức sau khi hoàn thành nhiệm vụ**. Tuyệt đối không để lại mã nguồn rác, tệp mồ côi trong `scripts/`, `src/` hoặc thư mục gốc. Workspace phải luôn ở trạng thái tinh gọn chuẩn Enterprise.
   - 🔴 **Ràng buộc 9 (Chuẩn Báo Cáo Nghiên Cứu Khoa Học & Luận Án Đơn Sắc - Academic Report Rigor & Monochrome Standards)**: Mọi tài liệu báo cáo nghiệm thu, tài liệu kỹ thuật, bài báo khoa học và kết xuất PDF (`reports/`, `results/*.md`, `results/*.pdf`) **BẮT BUỘC** phải tuân thủ nghiêm ngặt [.agents/rules/academic_report_standards.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/.agents/rules/academic_report_standards.md): Tuyệt đối cấm sử dụng icon/emoji, bắt buộc dùng phông chữ Times New Roman trang trọng, bảng biểu Booktabs 3 đường kẻ đen, tone màu đơn sắc đen trắng, và văn phong nghiên cứu khoa học khách quan.
   - 🔴 **Ràng buộc 10 (Giao thức Đồng bộ hóa Tài liệu & Model Toàn diện - Mandatory Model-to-Docs Sync Protocol)**: Bất kỳ khi nào có bất kỳ cập nhật hoặc thay đổi nào liên quan đến:
     1. **Mô hình / Checkpoint mới** (ví dụ: huấn luyện lại backbone, thêm ResNet-50, ViT, hoặc WSOL fine-tuning checkpoint).
     2. **Kết quả / Chỉ số thực nghiệm mới** (ROC-AUC, độ nhạy, độ đặc hiệu, F1, Box-IoU định vị, hàm mất mát, độ trễ suy luận latency).
     3. **Quy trình xử lý / Thuật toán** (hàm Loss, cơ chế lấy mẫu batch, ngưỡng Youden's J, kỹ thuật che phổi dilated lung mask).
     
     **BẮT BUỘC** Agent phải quét toàn bộ tài liệu dự án và cập nhật chính xác, đồng bộ vào đúng các danh mục/bảng tương ứng trên **toàn bộ 7 tài liệu trọng yếu** sau đây trước khi bàn giao:
     - 1. `TECH_ARCHITECTURE.md`: Cập nhật bảng tham số, cấu hình backbone, độ trễ suy luận và sơ đồ luồng dữ liệu.
     - 2. `PRD.md`: Cập nhật tiêu chí nghiệm thu chức năng (FR/NFR) và danh mục các mô hình được hỗ trợ.
     - 3. `PHASES.md`: Cập nhật tiến độ nhiệm vụ, số lượng kiểm thử unit test và trạng thái cổng chất lượng.
     - 4. `reports/DSP391_Full_Thesis_Report.md`: Cập nhật các bảng số liệu thực nghiệm (Bảng 4.2–4.4, Bảng 6.1–6.9, Phụ lục A.1).
     - 5. `reports/docs_report.md`: Cập nhật bản sao tài liệu luận văn chuẩn copy-paste vào Word (0 ký tự raw LaTeX `$`).
     - 6. `reports/LANDING_PAGE_REPORT.html`: Cập nhật các thẻ chỉ số tóm tắt, biểu đồ động Chart.js và bảng đối chiếu đa mô hình.
     - 7. `docs/DEMO_PRESENTATION_GUIDE.md`: Cập nhật kịch bản trình diễn 5 ca bệnh và hướng dẫn nạp checkpoint mới.
   - 🔴 **Ràng buộc 11 (Chuẩn hóa Thuật ngữ Học thuật Y khoa - Academic Terminology Standardization)**: Mọi tài liệu nghiên cứu, kịch bản thuyết minh slide, báo cáo luận văn và chỉ đạo Agent **TUYỆT ĐỐI KHÔNG SỬ DỤNG** các từ ngữ mang tính tranh đấu hoặc từ lóng phi học thuật:
     - Cấm dùng: `đấu trường`, `đấu trường kiến trúc` $\to$ Bắt buộc thay bằng: `Phân tích So sánh Đa Kiến trúc` (*Multi-Architecture Comparative Analysis*) hoặc `Khảo sát Đối chiếu Hiệu năng Mô hình`.
     - Cấm dùng: `Gate`, `Cổng chất lượng`, `Delivery Gate` trong văn bản báo cáo $\to$ Bắt buộc thay bằng: `Mốc nghiệm thu giai đoạn` (*Delivery Milestone*) hoặc `Tiêu chuẩn bàn giao kỹ thuật` (*Acceptance Checkpoint*).
     - Cấm dùng: `test pass`, `PASS` dạng informal $\to$ Bắt buộc thay bằng: `Đạt chuẩn kiểm thử`, `Đã xác nhận kiểm tra`, hoặc `Đáp ứng tiêu chuẩn kỹ thuật`.
   - 🔴 **Ràng buộc 12 (Chuẩn Vệ Sinh Nội Dung Công Khai - Public-Facing Content Hygiene)**: Toàn bộ bề mặt hướng tới người dùng cuối (`Demo` `/`, `Atlas` `/pipeline-atlas.html`, `Report` `/report`, và 4 biểu đồ trong `app/frontend/public/paper-figures/`) **BẮT BUỘC** tuân thủ [.agents/rules/public_content_hygiene.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/.agents/rules/public_content_hygiene.md):
     - **Ngôn ngữ**: `/report` **thuần tiếng Anh** (chuẩn arXiv/DOI); `Demo` và `Atlas` **song ngữ VN/EN**.
     - **Phông chữ đồng bộ Anh–Việt**: `Be Vietnam Pro` (sans) + `Newsreader` (academic serif) + `JetBrains Mono` (mono/metrics) với `subsets: ["latin", "vietnamese"]`. Cấm `Fraunces` và `GeistVF`.
     - **Tuyệt đối cấm** đưa thông tin nội bộ/backend lên bề mặt công khai: mã giai đoạn/notebook (`Phase A/B/B4–B6`, `NB13–NB18`, `Milestone 1–3`, `Conditional GO`), tên tệp (`*.py`, `*.json`, `*.pth`, `*.csv`, `eval_results/`), số lượng test/công cụ nội bộ (`Pytest`, `789 tests`, `96/96`, `Codex`), và chi tiết backend (`SQLAlchemy`, `Alembic`, `RBAC`, `SHA-256 v2`, `FastAPI`, `Docker`, `LangGraph`). Chỉ trình bày phương pháp khoa học, quy trình tiền xử lý, kiến trúc, hiệu chuẩn, kết quả thực nghiệm và giới hạn nghiên cứu.
3. **Bước 3 — Thực thi nhất quán (Execution with Integrity)**:
   - Không tự ý bổ sung dataset ngoài phạm vi đã duyệt (ví dụ: không tải MIMIC-CXR 570GB).
   - Không tự ý thay đổi taxonomy hoặc loại bỏ nhiệm vụ khi chưa có phê duyệt từ `Lead AI Orchestrator`.
   - Luôn kiểm tra notebook trước khi bàn giao: phải chứa đầy đủ code tính toán thực thụ, không dùng mã giả lập.
   - Luôn tự động rà soát và dọn dẹp các tệp tạm phát sinh trước khi hoàn tất phản hồi cho người dùng.

---

## 1. MÔ HÌNH HỢP TÁC SONG SONG (DUAL-AGENT SYNERGY MODEL)
### Antigravity (Lead Architect & Execution Engineer) ⟷ Codex Agent (Independent Code Reviewer & QA Tester)

Nền tảng **LungRay** vận hành theo mô hình **Builder ⟷ Independent Reviewer** khép kín giữa 2 trợ lý AI nhằm triệt tiêu điểm mù (blind spots) khi tự viết và tự kiểm tra:

1. **Antigravity (IDE Agent — Lead Architect & Execution Engineer)**:
   - **Vai trò**: Kiến trúc sư trưởng & Kỹ sư thực thi trực tiếp (Senior AI & Fullstack Lead).
   - **Trách nhiệm**: Cùng Kỹ sư Trưởng (User) chốt thiết kế (`/grill-me`, `/plan`), trực tiếp lập trình tính năng (Backend FastAPI, Frontend Next.js PACS, AI Pipeline, Deployment), tự kiểm tra biên dịch ban đầu, thực hiện `git commit` / `git push`, và biên soạn **Master Review & Testing Prompt** bàn giao cho Codex Agent kiểm toán độc lập.
2. **Codex Agent (CLI Agent — Independent Code Reviewer, QA Auditor & Test Engineer)**:
   - **Vai trò**: Kỹ sư kiểm toán mã nguồn độc lập & Chuyên gia QA/Testing.
   - **Trách nhiệm tối cao**: **Phản biện độc lập toàn bộ mã nguồn Antigravity vừa thực thi, rà soát logic, race conditions, memory leaks, edge-cases, viết bổ sung Unit Tests còn thiếu và xác nhận tính trung thực kỹ thuật.**
   - **Quy tắc nghiệm thu bất di bất dịch**: Trước khi đóng bất kỳ đợt review nào, Codex Agent **BẮT BUỘC** xác nhận cả bộ kiểm thử Python lẫn Frontend đạt 100%:
     ```powershell
     powershell -File scripts/verify.ps1
     cd app/frontend; node --test scripts/test-pacs.cjs; npm run build
     ```

```mermaid
graph TD
    User(["Kỹ sư Trưởng (User)"])
    
    subgraph BuilderTier ["TIER 1: KIẾN TRÚC & THỰC THI TRỰC TIẾP (ANTIGRAVITY)"]
        AG["Antigravity IDE Agent\n(Lead Architect & Execution Engineer)"]
        Plan["Chốt yêu cầu (/grill-me, /plan)"]
        Build["Lập trình tính năng, UI/UX, Backend, Deploy"]
        Prompt["Sinh Master Review & Testing Prompt"]
    end

    subgraph ReviewerTier ["TIER 2: KIỂM TOÁN ĐỘC LẬP & QA TESTING (CODEX AGENT)"]
        CX["Codex CLI Agent\n(Independent Reviewer & QA Tester)"]
        Audit["Rà soát Git Diff, Edge-Cases, Race Conditions"]
        QA["Viết Unit Tests & Chạy verify.ps1 + npm run build"]
    end

    Git[("GitHub Repo: origin/main")]

    User -->|Yêu cầu bài toán| AG
    AG --> Plan
    Plan --> Build
    Build --> Prompt
    Prompt -->|Chuyển giao Review Prompt| CX
    CX --> Audit
    Audit --> QA
    QA -->|Báo cáo Kiểm toán & Vá lỗi nếu có| AG
    AG -->|Official Git Commit & Push| Git
    Git -->|Bàn giao Production| User
```

---

## 2. SƠ ĐỒ PHỐI HỢP CÁC CHUYÊN VAI ĐẶC ĐỊNH (SPECIALIZED ROLES TOPOLOGY)

```mermaid
graph TD
    Lead["Lead AI Orchestrator (Antigravity)\n(10YOE Senior AI Engineer)"]
    
    subgraph CoreTeam ["SPECIALIZED AGENT SQUAD (Triển khai bởi CommandCode CLI dưới sự chỉ đạo của Antigravity)"]
        DE["DataEngineerAgent\n(DataOps, Splits, Sampler)"]
        MA["ModelArchitectAgent\n(Backbones, Multi-Task, Losses)"]
        XE["XAIEvalAgent\n(Grad-CAM, IoU, Shortcut Audit)"]
        FD["FullstackDeployAgent\n(FastAPI, Docker, Next.js PACS)"]
        QA["QAReportAgent\n(Metrics, CI, Thesis Reports)"]
    end

    Lead -->|Orchestrates & Approves Gates| DE & MA & XE & FD & QA
    
    DE -->|Gate 1: Verified Splits & DataLoader| MA
    MA -->|Gate 2 & 3: Model Checkpoints .pth| XE
    MA -->|Gate 3: Model Checkpoint .pth| FD
    XE -->|Gate 4: Grad-CAM Engine & Audit Artifacts| FD
    XE & MA & DE -->|Metrics, Logs & Tables| QA
    FD -->|Gate 5: Deployed Web Demo| QA
    QA -->|Gate 6: Final Thesis & Defense Slide| Lead
```

---

## 3. ĐẶC TẢ CHI TIẾT CÁC VAI TRÒ AGENT (AGENT SPECIFICATIONS)

### 2.1. `Lead AI Orchestrator` (Senior AI Lead - 10+ YOE)
- **Mục tiêu**: Điều phối toàn bộ vòng đời phát triển dự án, kiểm tra nghiêm ngặt các tiêu chuẩn khoa học và chất lượng code trước khi cho phép chuyển giao giữa các giai đoạn (Gatekeeper).
- **Phạm vi trách nhiệm**:
  - Phê duyệt cấu trúc `PRD.md`, `TECH_ARCHITECTURE.md`, `PLAN.md`.
  - Giám sát 6 Cổng kiểm soát chất lượng (Quality Delivery Gates).
  - Ra quyết định kỹ thuật khi có xung đột (ví dụ: đánh đổi giữa độ chính xác và độ trễ suy luận).

---

### 2.2. `DataEngineerAgent` (Chuyên gia Kỹ thuật Dữ liệu Y tế)
- **Persona**: Data Engineer chuyên sâu về chuẩn ảnh y tế (DICOM, 16-bit, CXR) và an toàn dữ liệu.
- **Trách nhiệm cốt lõi**:
  1. Xây dựng và kiểm định pipeline phân chia dữ liệu theo `Patient_ID` (NIH ChestX-ray14) để ngăn chặn 100% rò rỉ dữ liệu.
  2. Trích xuất metadata nguồn gốc và phân chia tầng (Source-stratified split) cho COVIDx CXR-4 Benchmark (`data_source`).
  3. Xây dựng bộ tiền xử lý ảnh y tế an toàn (Medical Augmentation: cấm tuyệt đối lật dọc).
  4. Hiện thực hóa `WeightedMultiTaskBatchSampler` cân bằng tỷ lệ 60:25:15 giữa 3 nguồn dữ liệu.
- **Artifacts đầu ra**:
  - `data/splits/patient_splits.csv`, `data/splits/covid_splits.csv`, `data/splits/tb_splits.csv`
  - `src/data/dataset.py`, `src/data/sampler.py`, `src/data/transforms.py`
  - Unit test: `tests/test_data_pipeline.py`

---

### 2.3. `ModelArchitectAgent` (Chuyên gia Thiết kế Mô hình Học Sâu)
- **Persona**: Senior Deep Learning Engineer với kinh nghiệm dày dặn về Computer Vision trong chẩn đoán hình ảnh y khoa.
- **Trách nhiệm cốt lõi**:
  1. Xây dựng kiến trúc Multi-Task 3-Head với Shared Encoder (DenseNet-121, ResNet-50, ViT).
  2. Hiện thực cơ chế Masked Backpropagation và Masked Loss Engine, đảm bảo cách ly gradient giữa các heads.
  3. Triển khai Asymmetric Focal Loss (ASL) và Positive Class Weighting để khắc phục mất cân bằng lớp cực hạn (95%+ mẫu âm tính) trên Head A.
  4. Hiện thực hóa kiến trúc Dense-UNet (BMC Infectious Diseases 2026) cho phân đoạn phế trường chuẩn xác cao (Dice 0.9848, IoU 0.9700).
  5. Tối ưu hóa vòng lặp huấn luyện với PyTorch Mixed Precision (`autocast`), Early Stopping và Cosine Annealing LR.
  6. Tối ưu hóa ngưỡng quyết định $\tau_c$ theo từng lớp bệnh bằng Youden's J statistic.
- **Artifacts đầu ra**:
  - `src/models/multi_task_net.py`, `src/models/losses.py`, `src/models/asymmetric_loss.py`, `src/models/dense_unet.py`
  - `checkpoints/best_model.pth`, `checkpoints/best_resnet50.pth`, `configs/optimal_thresholds.json`

---

### 2.4. `XAIEvalAgent` (Chuyên gia Giải thích Mô hình & Kiểm Toán AI)
- **Persona**: AI Safety & Explainability Specialist chuyên về Weakly-Supervised Object Localization và Trustworthy AI.
- **Trách nhiệm cốt lõi**:
  1. Hiện thực hóa thuật toán Grad-CAM và Grad-CAM++ trích xuất activation maps chuẩn xác từ convolutional feature maps.
  2. Xây dựng thuật toán Adaptive Binarization để chuyển đổi heatmap liên tục thành mặt nạ nhị phân tổn thương.
  3. Thực hiện đo đạc định lượng chỉ số IoU so với Bounding Box chuyên gia trên VinDr-CXR và RSNA Pneumonia Detection.
  4. Thực hiện kiểm toán rủi ro Shortcut Learning Audit cho Head C (COVID-19), xác minh tỷ lệ năng lượng kích hoạt nằm trong phế trường phổi $\ge 80\%$.
  5. Hiện thực hóa Hàng rào Khóa Báo cáo Thông minh (Smart Clinical Report Guardrail) triệt tiêu dương tính giả do ký tự chữ (R/L) hoặc viền máy chụp.
  6. Đánh giá độ tổng quát hóa ngoại vi (Generalization) trên CheXpert-small-v1 và VinDr-CXR.
- **Artifacts đầu ra**:
  - `src/explainability/grad_cam.py`, `src/explainability/metrics.py`, `src/explainability/shortcut_audit.py`
  - `src/safety/report_generator.py`, `results/iou_evaluation.csv`, `results/shortcut_learning_audit.csv`

---

### 2.5. `FullstackDeployAgent` (Chuyên gia Kỹ thuật Phần mềm & Triển khai)
- **Persona**: Senior Fullstack & MLOps Engineer chuyên xây dựng ứng dụng y tế hiệu năng cao và containerization.
- **Trách nhiệm cốt lõi**:
  1. Xây dựng RESTful API microservice bằng FastAPI phục vụ suy luận bất đồng bộ 3-Head và sinh heatmap Base64 trong $\le 2.0$ giây.
  2. Xây dựng ứng dụng Web Next.js mô phỏng trạm đọc phim y tế PACS hiện đại với thanh trượt Alpha Heatmap tương tác mượt mà.
  3. Container hóa toàn bộ ứng dụng bằng Docker và Docker-Compose chuẩn production.
  4. Tối ưu hóa bộ nhớ RAM/VRAM và viết tài liệu hướng dẫn vận hành hệ thống.
- **Artifacts đầu ra**:
  - `app/backend/` (FastAPI app, routes, schemas)
  - `app/frontend/` (Next.js app, PACS viewer components, styles)
  - `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`

---

### 2.6. `QAReportAgent` (Chuyên gia Kiểm định Chất lượng & Báo cáo Học thuật)
- **Persona**: Research Scientist & Academic Technical Writer phụ trách đảm bảo chất lượng, tính tái tạo và biên soạn hồ sơ nghiệm thu.
- **Trách nhiệm cốt lõi**:
  1. Thống kê, phân tích định lượng toàn bộ kết quả thí nghiệm, vẽ biểu đồ chất lượng cao và tính khoảng tin cậy Bootstrap CI.
  2. Kiểm tra tính tuân thủ quy chuẩn của toàn bộ mã nguồn (PEP 8, docstrings, unit test coverage).
  3. Biên soạn báo cáo kỹ thuật, luận văn tốt nghiệp và các tệp xuất bản PDF tuân thủ tuyệt đối [.agents/rules/academic_report_standards.md](file:///c:/Users/TanPhat/Documents/AI_E/Chest%20X-rays/.agents/rules/academic_report_standards.md) (100% không icon/emoji, phông chữ Times New Roman, bảng Booktabs, tone màu đơn sắc).
  4. Thiết kế Slide thuyết trình bảo vệ (35–45 slides) và Poster khoa học khổ A1.
- **Artifacts đầu ra**:
  - `reports/Final_Thesis_Report.pdf`, `reports/Defense_Presentation.pptx`, `reports/Poster_Scientific_A1.pdf`
  - `docs/DEMO_PRESENTATION_GUIDE.md`, `reports/DSP391_Full_Thesis_Report.md`, `results/multi_architecture_pathology_matrix.csv`

---

## 3. GIAO THỨC BÀN GIAO & PHÊ DUYỆT (HAND-OFF PROTOCOLS)

### Giao thức 1: Data Pipeline $\to$ Model Training (Gate 1)
- **Bên giao**: `DataEngineerAgent`
- **Bên nhận**: `ModelArchitectAgent`
- **Điều kiện bàn giao (Hand-off Contract)**:
  - File `patient_splits.csv` và `covid_splits.csv` đã được tạo và lưu trữ cố định.
  - Lệnh kiểm tra `pytest tests/test_data_pipeline.py` chạy thành công không có lỗi.
  - `WeightedMultiTaskBatchSampler` đã sẵn sàng và được test thử nghiệm 1 epoch.

### Giao thức 2: Model Training $\to$ XAI & Evaluation (Gate 2 & 3)
- **Bên giao**: `ModelArchitectAgent`
- **Bên nhận**: `XAIEvalAgent`
- **Điều kiện bàn giao**:
  - Checkpoint `best_model.pth` được lưu trữ kèm file thông số ngưỡng `configs/optimal_thresholds.json`.
  - Báo cáo AUC trên tập validation đạt $\ge 0.82$ (Head A), $\ge 0.90$ (Head B), $\ge 0.92$ (Head C).

### Giao thức 3: Core AI $\to$ Fullstack Serving (Gate 4 & 5)
- **Bên giao**: `ModelArchitectAgent` + `XAIEvalAgent`
- **Bên nhận**: `FullstackDeployAgent`
- **Điều kiện bàn giao**:
  - Module `GradCAMExplainer` và `MultiTaskChestXrayNet` có thể nạp trọng số độc lập và chạy inference ở chế độ `eval()`.
  - Hàm suy luận trả về đầy đủ: xác suất 3-head, nhãn dự đoán và ảnh heatmap numpy array/Base64.

### Giao thức 4: Toàn bộ Hệ thống $\to$ Báo cáo & Phản biện (Gate 6)
- **Bên giao**: Toàn bộ nhóm Agent
- **Bên nhận**: `QAReportAgent` + `Lead AI Orchestrator`
- **Điều kiện bàn giao**:
  - Hệ thống Docker Compose khởi chạy thành công và hoạt động mượt mà.
  - Toàn bộ bảng số liệu thực nghiệm (AUC, F1, IoU, Audit) đã được trích xuất thành file CSV chuẩn.

### Giao thức 5: Model Evolution & Full Documentation Synchronization Protocol (Gate 2 & 3 Extension)
- **Bên giao**: `ModelArchitectAgent` + `XAIEvalAgent`
- **Bên nhận**: `QAReportAgent` + `FullstackDeployAgent` + `Lead AI Orchestrator`
- **Điều kiện bàn giao**:
  - Khi có checkpoint mới hoặc kết quả đánh giá mới: các chỉ số trong `configs/optimal_thresholds.json` và API endpoint `/api/v1/models` phải được cập nhật đồng thời.
  - Cả 7 tài liệu trọng yếu trong Danh mục Đồng bộ Bắt buộc (Ràng buộc 10) phải được rà soát và chỉnh sửa đúng chính xác từng bảng biểu, biểu đồ và văn bản phân tích.
  - Lệnh kiểm tra tự động `powershell -File scripts/verify.ps1` phải chạy đạt 100% PASS trên cả 4 bước (bao gồm Bước 4: Model & Documentation Integrity Check).

---

## 4. QUY TRÌNH XỬ LÝ SỰ CỐ & LEO THANG (ESCALATION POLICY)

1. **Sự cố Data Leakage**: Nếu phát hiện trùng lặp `Patient_ID` giữa Train và Test $\to$ **Dừng khẩn cấp toàn bộ pipeline huấn luyện**, thông báo cho `Lead AI Orchestrator` và yêu cầu `DataEngineerAgent` tái tạo lại file chỉ mục.
2. **Sự cố Shortcut Learning Audit không đạt ($\text{In-Lung Ratio} < 75\%$)**:
   - `XAIEvalAgent` báo động đỏ.
   - `DataEngineerAgent` và `ModelArchitectAgent` phối hợp: Áp dụng thuật toán tiền xử lý Lung Masking loại bỏ vùng ngoài viền ảnh trước khi đưa vào mô hình để triệt tiêu đặc trưng watermark.
3. **Sự cố Task Starvation (Head B hoặc C không tăng trưởng AUC)**:
   - `ModelArchitectAgent` điều chỉnh lại trọng số lấy mẫu trong `WeightedMultiTaskBatchSampler` (tăng tỷ lệ của task yếu lên thêm 10%).
