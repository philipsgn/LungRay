# QUY CHUẨN VỆ SINH NỘI DUNG CÔNG KHAI (PUBLIC-FACING CONTENT HYGIENE)
## Nền tảng LungRay — Rule 12: Tách biệt tuyệt đối giữa Phương pháp Khoa học và Thông tin Nội bộ/Backend

---

| Thuộc tính | Quy chuẩn áp dụng |
|:---|:---|
| **Mã quy tắc** | **Rule 12** (Bổ sung và bắt buộc thực thi song song với Rule 9, 10, 11) |
| **Phạm vi áp dụng** | Toàn bộ bề mặt hướng tới người dùng cuối: `app/frontend/app/**`, `app/frontend/public/pipeline-atlas.html`, `app/frontend/public/paper-figures/**` |
| **Trạng thái** | BẮT BUỘC CƯỠNG CHẾ (ACTIVE & ENFORCED) |

---

## 1. CHÍNH SÁCH NGÔN NGỮ & ĐIỀU HƯỚNG 3 TAB

Hệ thống công khai của LungRay gồm đúng **3 trang thống nhất** có thanh điều hướng đồng bộ (`Demo` `/` · `Atlas` `/pipeline-atlas.html` · `Report` `/report`):

1. **Tab `Demo` (`/`)**: **Song ngữ Việt / Anh (VN / EN)** — trạm đọc phim tương tác, cho phép chuyển đổi ngôn ngữ tức thời.
2. **Tab `Atlas` (`/pipeline-atlas.html`)**: **Song ngữ Việt / Anh (VN / EN)** — cẩm nang kiến trúc, tiền xử lý, bản đồ bệnh lý trực quan và so sánh phương pháp.
3. **Tab `Report` (`/report`)**: **Thuần tiếng Anh (English-only)** — bài báo nghiên cứu khoa học định dạng arXiv/DOI.

## 2. CHÍNH SÁCH PHÔNG CHỮ ĐỒNG BỘ ANH–VIỆT (UNIFIED BILINGUAL TYPOGRAPHY)

Để đảm bảo dấu tiếng Việt sắc nét và không nhảy font hệ thống trên cả 3 tab:

- **UI / Body Sans**: `Be Vietnam Pro` (`subsets: ["latin", "vietnamese"]`)
- **Academic Serif (Tiêu đề / Report)**: `Newsreader` (`subsets: ["latin", "vietnamese"]`)
- **Monospace / Bảng số liệu**: `JetBrains Mono` (`subsets: ["latin", "vietnamese"]`)
- **Cấm sử dụng** `Fraunces` và `GeistVF` trên bất kỳ bề mặt công khai nào do thiếu độ đồng bộ dấu tiếng Việt.

## 3. DANH MỤC THÔNG TIN NỘI BỘ BỊ CẤM TUYỆT ĐỐI (STRICTLY FORBIDDEN TOKENS)

Không được phép hiển thị trên UI, Atlas, Report, sơ đồ SVG, hoặc ảnh biểu đồ PNG bất kỳ thông tin nào thuộc 4 nhóm sau:

1. **Mã giai đoạn, Notebook, Milestone nội bộ**:
   - `Phase A`, `Phase B`, `Phase B4`, `Phase B5`, `Phase B6`, `Phase 8b`, `NB13`–`NB18`, `Milestone 1–3`, `Conditional GO`, `Delivery Gate`.
2. **Tên tệp mã nguồn, tệp dữ liệu và đường dẫn nội bộ**:
   - `*.py`, `*.json`, `*.pth`, `*.csv`, `eval_results/`, `src/`, `app/backend/`, `phase_b5_*.json`, `dense_unet_manifest.json`, `optimal_thresholds_*.json`.
3. **Số lượng bài test & công cụ QA/AI nội bộ**:
   - `Pytest`, `Node.js E2E`, `96/96`, `35/35`, `789 tests`, `Codex`, `Codex CLI`, `Antigravity`.
4. **Chi tiết hạ tầng Backend / DevOps / Security implementation**:
   - `SQLAlchemy`, `Alembic`, `PostgreSQL`, `SQLite`, `RBAC`, `SHA-256 v2`, `HMAC`, `X-Request-ID`, `FastAPI`, `Docker`, `Uvicorn`, `LangGraph`.

## 4. NỘI DUNG KHOA HỌC & KỸ THUẬT ĐƯỢC PHÉP TRÌNH BÀY (ALLOWED CONTENT)

Chỉ trình bày trung thực các nội dung khoa học, phương pháp luận và kết quả thực nghiệm:

- **Abstract & Problem Formulation** (Tóm tắt, bài toán mất cân bằng nhãn và giới hạn độ phân giải).
- **Datasets & Zero-Leakage Splits** (Bộ dữ liệu, phân chia theo mã bệnh nhân `Patient_ID`, kiểm chứng đa bệnh viện).
- **Preprocessing & Anatomical Gating** (Chuẩn hóa bảo toàn tỷ lệ khung hình, mặt nạ giải phẫu phổi).
- **Model Architecture** (Shared Encoder, Multiscale FPN Spatial Head, kích hoạt `GELU`, `GroupNorm`, hàm mất mát).
- **Calibration & Safety Methodology** (Hiệu chuẩn Platt-L2 theo nguồn, ngưỡng kép Triage/Confirm, từ chối mẫu ngoài phân phối OOD, tổng hợp báo cáo có kiểm chứng bằng chứng 384D).
- **Experimental Results & Limitations** (Số liệu thực nghiệm đã xác minh, khoảng tin cậy Bootstrap 95%, và các giới hạn khoa học bắt buộc công bố).
- **References** (Tài liệu tham khảo học thuật).

## 5. KIỂM TRA TỰ ĐỘNG (AUTOMATED ENFORCEMENT)

Mọi thay đổi trên bề mặt công khai phải vượt qua bài kiểm tra regex hygiene tự động (`app/frontend/scripts/test-report-paper.cjs`) xác nhận không còn rò rỉ token nội bộ trước khi bàn giao.
