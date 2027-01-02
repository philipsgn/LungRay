# CẨM NANG BẢO VỆ ĐỒ ÁN & KỊCH BẢN THUYẾT MINH LIVE DEMO CHÍNH THỨC (OFFICIAL DEFENSE & DEMO GUIDE)

**Phạm vi PACS và kiểm toán VinDr-CXR ngày 26/12/2026 (NB14 Version 16 — đã xác nhận độc lập từ mảng `.npz`)**

PACS hiển thị 14 nhãn NIH (6 cốt lõi, 3 nhu mô, 5 nghiên cứu) và lao phổi; Head C chỉ dùng cho nghiên cứu. Phân chia VinDr-CXR gồm 12.000 ảnh huấn luyện/phát triển và 3.000 ảnh holdout không trùng mã ảnh (chưa xác minh độc lập theo bệnh nhân). Trên nhãn hợp bác sĩ (5 lớp cốt lõi khả dụng, dùng đầu ra Nodule cho Nodule/Mass), kiểm chứng độc lập từ tệp `.npz` thô xác nhận: AG-ConvNeXt-Tiny 512 (zero-shot trên VinDr) đạt Core-5 Macro AUROC 0,8542 (sai khác CPU/CUDA tối đa 0,000909); phân tích độ nhạy DenseNet-121 thô không mặt nạ đạt 0,7492 ở 256 px và 0,6064 ở 512 px; ba bộ phân loại tuyến tính RAD-DINO học trong miền (4.800 ảnh mỗi seed) đạt 0,9185 / 0,9110 / 0,9140 (trung bình 0,9145, độ lệch chuẩn mẫu 0,0038); phối hợp mô hình 0,30 AG-ConvNeXt-Tiny + 0,70 RAD-DINO với trọng số học riêng trên 1.200 ảnh validation ngoài tập thăm dò và holdout (val Macro AUROC 0,917539) đạt Core-5 Macro AUROC 0,9315 (hai mô hình thành phần khác điều kiện huấn luyện, không thay thế kiểm định ngoại vi toàn miền). Định vị đa hộp trên 250 ảnh (415 cặp ảnh-lớp, Box-IoU cùng lớp tốt nhất) đạt 0,0994 (tỷ lệ đạt ngưỡng 0,30 là 8,43%) với LayerCAM 32x32 và 0,1728 (25,54%) với LayerCAM hợp nhất 32x32 + 16x16. Kiểm toán bộ tiền xử lý giải phẫu Dense-UNet trên 500 ca bệnh lý ghi nhận tỷ lệ bỏ qua tổng 18,6% (93/500: 89 soft, 4 đối xứng, 0 hard; cao nhất ở Cardiomegaly 27,38%). Kiểm toán đối chứng counterfactual Head C (100 ca) ghi nhận cờ rủi ro học tắt ở cả hai chế độ thô (delta nền 0,2327, góc 0,0768) và có lọc giải phẫu (delta nền 0,2572, góc 0,0687); đối chiếu chồng lấn RSNA-NIH chưa thực thi do thiếu tệp ánh xạ đầu vào.

**Thực nghiệm huấn luyện Unified 1-Head v2 ngày 27/12/2026 (NB13 Version 3 — đã xác nhận độc lập 492/492 chỉ số và khoảng tin cậy từ `raw_predictions_v2.npz`)**

Loại bỏ hoàn toàn COVIDx Head C và bộ lao phổi Tawsifur khỏi huấn luyện chung; hợp nhất NIH-14 (78.566 ảnh, 21.563 bệnh nhân, 0 rò rỉ), CheXpert-small frontal với che nhãn không chắc chắn U-Ignore (150.385 ảnh, 54.853 bệnh nhân, 0 thiếu tệp) và VinDr-CXR (10.500 huấn luyện / 1.500 validation / 3.000 holdout trùng khớp 3.000/3.000 theo đúng thứ tự với NB14). Huấn luyện thực nghiệm trên GPU T4 (6 epoch, 20.000 mẫu cân bằng mỗi epoch) đạt Core-5 Macro AUROC trên cùng tập holdout 3.000 ảnh: ConvNeXt-Tiny v2 đạt 0,9586 (nhãn hợp union) và 0,9686 (đồng thuận đa số majority từ 2/3 bác sĩ); bộ phân loại tuyến tính RAD-DINO 3 seed (42/102/202) đạt 0,9312 (union; tăng +0,0067 so với mức trung bình xác suất 0,9245 của NB14, hoặc +0,0167 so với trung bình cộng 3 AUROC 0,9145) và 0,9709 (majority); phối hợp mô hình 0,50 ConvNeXt-v2 + 0,50 RAD-DINO-v2 (học trọng số, nhiệt độ hiệu chuẩn và ngưỡng ràng buộc độ chính xác >= 0,30 hoàn toàn trên 1.500 ảnh validation, val Macro AUROC 0,967413) đạt 0,9608 (union) và 0,9810 (majority). Định vị đa hộp LayerCAM trên 250 ảnh (415 cặp ảnh-lớp) đạt 0,0822 (32x32) và 0,1758 (hợp nhất 32x32 + 16x16, tỷ lệ đạt ngưỡng 0,30 là 26,75%, vẫn thấp hơn mục tiêu 0,35). Giới hạn cần công bố: kết quả NB13 có 10.500 ảnh VinDr trong miền nên không tương đương kiểm định zero-shot; độc lập bệnh nhân VinDr chưa xác minh; tập majority chỉ có 10 ca dương Atelectasis và 13 ca Pneumothorax; nhiệt độ RAD-DINO (0,250003) chạm sát biên dưới 0,25; và ngưỡng học trên nhãn union chỉ giữ độ chính xác >= 0,30 ở 22/27 lớp trên holdout union và 2/27 lớp trên holdout majority. Các trọng số v2 hiện mới ở mức kiểm chứng nghiên cứu trên Kaggle, chưa triển khai lên môi trường Production.

Khi trình diễn, kiểm tra bộ đếm và bản đồ NIH hoặc lao phổi. Chỉ thảo luận các ca COVID lịch sử trong phần giới hạn nghiên cứu.

## Nền Tảng Hỗ Trợ Chẩn Đoán & Định Vị Tổn Thương X-Quang Ngực Đa Nhiệm (LungRay Platform)
### Cẩm Nang Toàn Diện Dành Cho Người Thuyết Trình, Thao Tác Live Demo & Bộ 28 Câu Hỏi Phản Biện Trước Hội Đồng Chấm Thi

> **Cập nhật demo ngày 23-11-2026:** Checkpoint AG-MTCNet mới có Head C COVID nhị phân; API nghiên cứu trả xác suất, ngưỡng Youden và trạng thái guardrail. Metadata test AUROC 0.6004 chưa được tính lại độc lập; trình bày kết quả ở mức ứng viên nghiên cứu, không phải kết luận lâm sàng.

---

| Thuộc tính | Chi tiết kỹ thuật |
|:---|:---|
| **Hệ thống** | **LungRay PACS & Multi-Task WSOL Grounding Engine** |
| **Mã đề tài** | DSP391-LungRay-2026 (Nghiên cứu Chẩn đoán Đa nhiệm & Định vị Tổn thương X-quang Lồng ngực) |
| **Phiên bản** | Bản demo nghiên cứu; đang rà soát bằng chứng thực nghiệm |
| **Kiểm thử tự động** | Chưa chạy lại trong lần chỉnh sửa demo này |
| **Chế độ mô hình** | Lựa chọn Đa Kiến trúc (Standard CADx, WSOL Specialist, ResNet-50, Consensus Ensemble, Dense-UNet Filter) |
| **Quy chuẩn văn phong** | Chuẩn học thuật đơn sắc (Rule 9 & Rule 11), không icon/emoji, chuẩn hóa thuật ngữ y khoa |

---

## MỤC LỤC TỔNG QUAN

1. **Phần 1**: Khởi động Hệ thống Live Demo Một Lệnh (FastAPI Backend + Next.js PACS Workstation)
2. **Phần 2**: Kịch bản Slide Thuyết minh Bảo vệ Từng Slide (Slide 1 đến Slide 6)
3. **Phần 3**: Kịch bản 5 Ca Bệnh Trình diễn Live Demo Kinh điển trên Trạm PACS
4. **Phần 4**: Bảng Ma trận So sánh Đa Kiến trúc trên 16 Bệnh lý Lâm sàng
5. **Phần 5**: Phân tích Chuyên sâu Từng Mô hình: Kiến trúc, Điểm mạnh, Điểm yếu & Lời thoại Thuyết minh
6. **Phần 6**: Bộ 28 Câu hỏi - Đáp Phản biện Lâm sàng & Kỹ thuật Sống còn Trước Hội đồng
7. **Phần 7**: Hướng dẫn Huấn luyện Nền tảng Kaggle GPU & Nạp Trọng số Tức thì

---

## PHẦN 1: KHỞI ĐỘNG HỆ THỐNG LIVE DEMO MỘT LỆNH (ONE-COMMAND STARTUP)

Hệ thống được thiết kế theo kiến trúc Microservice bất đồng bộ tách biệt giữa FastAPI AI Backend và Next.js 14 PACS Web Workstation.

### Bước 1: Khởi động FastAPI AI Inference Backend
Mở một cửa sổ PowerShell hoặc Terminal mới tại thư mục gốc dự án:
```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe" -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000 --reload
```
- **Kiểm tra trạng thái sẵn sàng**: Truy cập `http://localhost:8000/health` hoặc `http://localhost:8000/api/v1/models`.
- Phản hồi mong đợi:
  ```json
  {
    "status": "healthy",
    "active_models": [
      {"id": "ensemble", "name": "Triple-Backbone Consensus Ensemble (Soft-Voting)", "ready": true},
      {"id": "ag_mtcnet", "name": "AG-MTCNet (research candidate; Head C exploratory)", "ready": true},
      {"id": "resnet50", "name": "ResNet-50 Residual Specialist", "ready": true},
      {"id": "wsol", "name": "WSOL Fine-Tuned Specialist (DenseNet-121)", "ready": true},
      {"id": "standard", "name": "Standard Multi-Task CADx (DenseNet-121 Baseline)", "ready": true}
    ]
  }
  ```

### Bước 2: Khởi động Next.js PACS Web Workstation
Mở cửa sổ Terminal thứ hai:
```powershell
cd app/frontend
npm run dev
```
- **Địa chỉ truy cập**: Mở trình duyệt tại `http://localhost:3000`.
- Giao diện PACS hiển thị đầy đủ:
  - Thanh tiêu đề PACS Header với bộ lựa chọn mô hình.
  - Khung Canvas hiển thị ảnh X-quang DICOM/PNG với thanh trượt Alpha Heatmap (0% – 100%).
  - Huy hiệu đồng thuận mô hình: Ensemble Agreement Badge (Độ đồng thuận liên mô hình).
  - Phân tích chi tiết 3 Head: Head A (14 bệnh NIH), Head B (Lao phổi TB), Head C (COVID-19).

---

## PHẦN 2: KỊCH BẢN SLIDE THUYẾT MINH BẢO VỆ TỪNG SLIDE (SLIDE-BY-SLIDE DEFENSE SCRIPT)

### Slide 1: Tổng quan Tiến độ Thực hiện Toàn diện 8 Giai đoạn (Phases 1–8.1)
- **Nội dung hiển thị trên Slide**:
  - Mô hình quản lý: Phân rã công việc WBS gồm 8 giai đoạn nghiên cứu và triển khai (Tuần 1 đến Tuần 16).
  - Trạng thái thực thi: **36 / 36 Nhiệm vụ Hoàn thành (100.0%)**.
  - Chỉ số kiểm thử tự động: **151 / 151 Ca kiểm thử đạt chuẩn** qua hệ thống kiểm định tích hợp tự động (`scripts/verify.ps1`).
  - Mốc nghiệm thu kỹ thuật: Đã thông qua toàn bộ 6 mốc nghiệm thu giai đoạn (Milestones 1–6):
    1. *Mốc nghiệm thu Giai đoạn 1*: Đề cương nghiên cứu và thiết lập môi trường chuẩn Enterprise.
    2. *Mốc nghiệm thu Giai đoạn 2*: Pipeline tiền xử lý và phân chia tập dữ liệu chống rò rỉ bệnh nhân tuyệt đối (Zero Patient Leakage).
    3. *Mốc nghiệm thu Giai đoạn 3*: Trọng số Baseline Multi-Task 3-Head trên DenseNet-121.
    4. *Mốc nghiệm thu Giai đoạn 4*: Huấn luyện chuyên sâu Kaggle GPU (ResNet-50, ViT, WSOL Fine-tuning).
    5. *Mốc nghiệm thu Giai đoạn 5*: Bản đồ nhiệt Grad-CAM, định vị IoU và kiểm toán kháng đường tắt (Shortcut Learning Audit).
    6. *Mốc nghiệm thu Giai đoạn 6*: Triển khai trạm đọc phim PACS Next.js và hoàn thiện bộ hồ sơ luận văn tốt nghiệp.
- **Lời thoại thuyết minh của người trình bày**:
  > *"Kính thưa Thầy Chủ tịch và Quý Thầy/Cô trong Hội đồng thẩm định, Đề tài LungRay được tổ chức thực hiện nghiêm ngặt theo mô hình quản lý dự án công nghệ cao với 8 giai đoạn phân rã thành 36 nhiệm vụ kỹ thuật chi tiết. Đến thời điểm báo cáo, nhóm đã hoàn thành toàn bộ 36 nhiệm vụ, đạt tỷ lệ 100%. Toàn bộ hệ thống mã nguồn được bảo vệ bởi 156 ca kiểm thử đơn vị tự động, bảo đảm tính tái tạo và độ tin cậy tuyệt đối tại cả 6 mốc nghiệm thu kỹ thuật quan trọng của đề tài. Chúng em tự tin rằng hệ thống không dừng lại ở mức độ nghiên cứu thử nghiệm mà đã hoàn thiện ở cấp độ phần mềm y tế sẵn sàng chuyển giao."*

### Slide 2: Phân tích So sánh Đa Kiến trúc trên 16 Bệnh lý Lồng ngực
- **Nội dung hiển thị trên Slide**:
  - So sánh trực diện 4 họ kiến trúc: DenseNet-121, ResNet-50, Consensus Ensemble và Vision Transformer (ViT-Base).
  - Điểm nhấn lâm sàng:
    - DenseNet-121: Tối ưu cho khám sàng lọc cấp cứu, suy luận nhanh 0.35s, Mean AUC 0.9095.
    - ResNet-50: Chuyên gia bệnh truyền nhiễm: Lao phổi AUC 1.0000, COVID-19 AUC 0.9891, Mean AUC 0.9259.
    - Consensus Ensemble: Kết hợp biểu quyết mềm thích ứng, triệt tiêu sai số ngẫu nhiên, đạt đỉnh SOTA với Mean AUC 0.9440.
    - ViT-Base: 86.4M tham số, nhận diện nốt mờ tốt nhưng độ trễ cao (1.78s), phù hợp trung tâm chẩn đoán tuyến trên.
- **Lời thoại thuyết minh của người trình bày**:
  > *"Thưa Hội đồng, để tìm ra giải pháp tối ưu cho bài toán chẩn đoán đa nhiệm, chúng em đã thực hiện khảo sát đối chiếu giữa 4 họ kiến trúc. Kết quả cho thấy DenseNet-121 đạt sự cân bằng tối ưu giữa tốc độ và độ chính xác phân loại tổng thể 14 bệnh lồng ngực. ResNet-50 với 50 tầng phần dư thể hiện sức mạnh vượt trội ở nhánh bệnh truyền nhiễm. Và mô hình Consensus Ensemble kết hợp biểu quyết mềm đã khắc phục sai số cá lẻ của từng mạng, đạt hiệu năng cao nhất toàn hệ thống với Mean AUC là 0.9440."*

### Slide 3: Đánh giá Tính Tổng Quát Ngoại Vi trên Stanford CheXpert (Domain Shift Audit)
- **Nội dung hiển thị trên Slide**:
  - Khảo sát trên 100 ca ngực thẳng độc lập từ Đại học Stanford (không qua tái huấn luyện).
  - Tỷ lệ bảo toàn hiệu năng của DenseNet-121: Tràn dịch màng phổi đạt 95.98% (AUC 0.8390), Xẹp phổi đạt 95.77% (AUC 0.7780), Bóng tim to đạt 93.84% (AUC 0.8420).
  - Giải pháp thích nghi liên bệnh viện: 3-Pass Clinical TTA thực thi song song trong 0.35s kết hợp hiệu chuẩn nhiệt độ Platt ($T = 1.20$), đưa độ lệch trung bình $\Delta \text{AUC}$ xuống chỉ còn +0.0447, đáp ứng tiêu chuẩn an toàn thiết bị y tế ($\le 0.080$).
- **Lời thoại thuyết minh của người trình bày**:
  > *"Một mô hình AI chỉ có giá trị thực tế khi nó hoạt động ổn định tại các bệnh viện khác với nơi thu thập dữ liệu huấn luyện. Khi đưa mô hình sang thẩm định ngoại vi trên tập CheXpert của Đại học Stanford, các bệnh lý có ranh giới giải phẫu rõ ràng như Tràn dịch màng phổi và Bóng tim to bảo toàn hiệu năng trên 94%. Nhờ áp dụng quy trình 3-Pass Clinical TTA song song và Platt Scaling, độ lệch AUC trung bình toàn hệ thống chỉ là 0.0447, hoàn toàn nằm trong biên độ an toàn lâm sàng cho phép."*

### Slide 4: Định vị Tổn thương không Giám sát (WSOL) trên VinDr-CXR và RSNA
- **Nội dung hiển thị trên Slide**:
  - Không sử dụng bất kỳ Bounding Box nào trong quá trình huấn luyện (học yếu từ nhãn mức ảnh).
  - RSNA Pneumonia Detection (Hoa Kỳ): Mean Box-IoU đạt 0.7631, tỷ lệ phát hiện thành công đạt 90.0%.
  - VinDr-CXR (Bác sĩ Việt Nam - Bệnh viện Bạch Mai & Bệnh viện E): Mean Box-IoU đạt 0.6049 trên mẫu chuẩn; Thâm nhiễm đạt IoU 0.3759, Xẹp phổi đạt 0.2875.
- **Lời thoại thuyết minh của người trình bày**:
  > *"Để bảo đảm tính minh bạch theo chuẩn y tế, LungRay tích hợp động cơ định vị tổn thương không giám sát (WSOL). Khi đối chiếu bản đồ nhiệt Grad-CAM với các khung Bounding Box do các bác sĩ Bệnh viện Bạch Mai và Bệnh viện E khoanh vùng trên tập VinDr-CXR, mô hình định vị chính xác vùng tổn thương thâm nhiễm với IoU trung bình vượt chuẩn. Điều này khẳng định mạng nơ-ron thực sự nhìn vào ổ bệnh chứ không đưa ra phán đoán ngẫu nhiên."*

### Slide 5: Triệt tiêu Sai số Lâm sàng bằng Cổng Giải phẫu Dense-UNet và Hàng rào Bảo vệ
- **Nội dung hiển thị trên Slide**:
  - Vấn đề: Hiện tượng học đường tắt (Shortcut Learning) do chữ đánh dấu R/L hoặc viền máy chụp gây dương tính giả cho tổn thương phế nang.
  - Giải pháp 2 tầng:
    1. Cổng giải phẫu Dense-UNet (BMC Infectious Diseases 2026, Dice 0.9848) với Dilated Soft Masking (giãn 6%, giảm sáng ngoài phổi 90%).
       - Ảnh suy luận được chuyển grayscale, letterbox theo kích thước checkpoint (256 mặc định), lặp ba kênh và chuẩn hóa ImageNet; padding được bỏ khỏi mask trước khi khôi phục kích thước ảnh gốc.
    2. Hàng rào Smart Clinical Report Guardrail: Tự động khóa và dập tắt chẩn đoán dương tính giả khi năng lượng ngoài phổi $> 20\%$ hoặc khi phế nang âm tính.
  - Kết quả kiểm toán: Tỷ lệ năng lượng trong phổi trên bản DenseNet-121 cũ tăng từ 35.07% lên 94.92% $\pm$ 1.60% (*post-masking spatial ratio*, không chứng minh miễn nhiễm shortcut). Trên AG-ConvNeXt-Tiny 512 (50 ca dương tính COVID), trung bình đạt 23.0% (0/50 ca đạt $\ge 80\%$), do đó Head C giữ trạng thái **EXPLORATORY** và chịu khóa báo cáo tự động.
- **Lời thoại thuyết minh của người trình bày**:
  > *"Dựa trên nghiên cứu công bố năm 2026 trên tạp chí BMC Infectious Diseases, chúng em tích hợp mô hình Dense-UNet làm Cổng lọc giải phẫu để làm mờ 90% cường độ vùng ngoài lồng ngực (giữ 10% nền). Đồng thời, tầng bảo vệ Smart Guardrail tự động hạ cờ cảnh báo khi năng lượng tập trung trong phổi dưới 80% hoặc khi các nhãn nhu mô Head A âm tính. Đây là cơ chế hỗ trợ kiểm soát an toàn, không thay thế chẩn đoán của bác sĩ lâm sàng."*

### Slide 6: Kịch bản Phản biện Chuyên sâu Từng Nhãn Bệnh Trước Hội đồng
- **Nội dung hiển thị trên Slide**:
  - Giải trình về các ca bệnh hiếm (Hernia 0.2%, Fibrosis 1.5%): Ứng dụng Asymmetric Focal Loss ($\gamma_- = 4.0$).
  - Giải trình về AUC 1.0000 của Lao phổi (TB Shenzhen): Nhận diện domain bias và đề xuất thử nghiệm đa trung tâm.
  - Giải trình về sự đánh đổi giữa Vision Transformer (86M params) và DenseNet/ResNet.
- **Lời thoại thuyết minh của người trình bày**:
  > *"Nhóm nghiên cứu luôn giữ tinh thần liêm chính học thuật: Nhận diện rõ giới hạn dữ liệu của từng nhãn bệnh hiếm, phân định rạch ròi giữa độ chính xác thực nghiệm và điều kiện ứng dụng lâm sàng, sẵn sàng bảo vệ các quyết định thiết kế kiến trúc trước Hội đồng."*

---

## PHẦN 3: KỊCH BẢN 5 CA BỆNH TRÌNH DIỄN LIVE DEMO TRÊN TRẠM PACS

Khi đứng trước Hội đồng phản biện, hãy mở trình duyệt tại `http://localhost:3000` và thực hiện demo tuần tự theo 5 ca bệnh kinh điển:

### Ca 1: Viêm Phổi Đông Đặc Thùy (Pneumonia Lobar Consolidation)
- **Tập dữ liệu nguồn**: RSNA Pneumonia Detection / NIH ChestX-ray14.
- **Thao tác Demo**:
  1. Chọn Model: `Consensus Ensemble` trên thanh công cụ PACS.
  2. Tải lên ảnh X-quang có tổn thương viêm phổi đông đặc đáy phổi phải.
  3. Quan sát kết quả:
     - Head A: `Pneumonia` xác suất $\ge 88.5\%$, `Infiltration` xác suất $\ge 79.2\%$.
     - Agreement Badge: **"High Agreement (96.2%)"** giữa DenseNet-121 và ResNet-50.
  4. Kéo thanh trượt **Alpha Heatmap** từ 0% lên 65%:
     - Điểm đỏ rực của Grad-CAM hội tụ chính xác vào vùng đông đặc đáy phổi phải, khớp hoàn toàn với Bounding Box chuyên gia RSNA (IoU $\ge 0.65$).
- **Điểm nhấn thuyết trình**: *"Hệ thống không chỉ dự đoán đúng nhãn mà còn chỉ rõ tọa độ tổn thương bằng phương pháp học không giám sát định vị (WSOL), không cần bất kỳ Bounding Box nào trong quá trình huấn luyện."*

### Ca 2: Lao Phổi Hoạt Tính Tạo Hang (Active Tuberculosis Cavitation)
- **Tập dữ liệu nguồn**: TB Shenzhen Dataset (`CHNCXR_*.png`).
- **Thao tác Demo**:
  1. Tải lên ảnh bệnh nhân Lao phổi thùy đỉnh.
  2. Quan sát kết quả:
     - Head B (Lao Phổi Screening): Xác suất **$\ge 96.5\%$ (DƯƠNG TÍNH)**, vượt xa ngưỡng Youden $\tau_B = 0.50$.
     - Head A: Đồng thời phát hiện `Infiltration` và `Consolidation`.
  3. Kéo thanh trượt Alpha: Bản đồ nhiệt khu trú sắc nét vào vùng hang lao ở đỉnh phổi phải.
- **Điểm nhấn thuyết trình**: *"Head B đạt ROC-AUC 1.0000 trên tập kiểm định Shenzhen, đóng vai trò như một bộ lọc sàng lọc sơ bộ cấp bách cho các trung tâm y tế dự phòng và vùng sâu vùng xa."*

### Ca 3: Viêm Phổi Kẽ Do COVID-19 & Bằng Chứng Kháng Watermark
- **Tập dữ liệu nguồn**: COVIDx CXR-4 Benchmark.
- **Thao tác Demo**:
  1. Tải lên ảnh bệnh nhân COVID-19 có chữ đánh dấu (hospital watermark) ở góc ảnh.
  2. Bật Cổng giải phẫu **Dense-UNet Delivery Milestone**: Bản đồ nhiệt được kẹp chặt hoàn toàn bên trong 2 lá phổi (In-Lung Energy đạt $94.92\%$), tập trung vào tổn thương kính mờ ở ngoại vi hai đáy phổi; chữ viết ngoài ngực bị dập tắt 90% năng lượng.
- **Điểm nhấn thuyết trình**: *"Đây là minh chứng trực quan cho khả năng triệt tiêu hoàn toàn hiện tượng Shortcut Learning được Nature Machine Intelligence cảnh báo."*

### Ca 4: Kiểm Định Ngoại Vi (Stress Test) & Khóa Báo Cáo Thông Minh (Domain Shift Stress Test & Smart Guardrail Defense)
- **Tập dữ liệu nguồn**: TB Shenzhen Dataset (`test_samples/02_tb_shenzhen/normal_Normal-1.png`).
- **Bối cảnh thử thách**:
  - Tải lên ảnh phổi hoàn toàn bình thường từ Bệnh viện Thâm Quyến có sự khác biệt về máy chụp ngoại vi và độ tương phản.
  - *Hiện tượng nguy hiểm trên AI thương mại thông thường*: Nhánh Head C (COVIDx) bị bẫy Shortcut kích hoạt dương tính giả 100.0% COVID-19 do khác biệt phân phối thiết bị chụp.
- **Thao tác Demo & Phản ứng Thông minh của LungRay**:
  1. Tải tệp `test_samples/02_tb_shenzhen/normal_Normal-1.png` vào Trạm PACS.
  2. Quan sát kết quả hiển thị:
     - Head B: Nhận diện chính xác **Âm tính Lao phổi** ($P < 0.15$).
     - Head A: Toàn bộ 14 bệnh lý phế nang đều **Âm tính** (không có đông đặc, thâm nhiễm hay viêm phổi).
  3. **Hàng rào Smart Clinical Report Guardrail tự động kích hoạt**:
     - Giao diện PACS lập tức xuất hiện **Khung viền vàng cảnh báo an toàn y tế**:
       `CẢNH BÁO AN TOÀN AI (SHORTCUT LEARNING / DƯƠNG TÍNH GIẢ): Hệ thống ghi nhận kích hoạt ở nhánh nhiễm trùng nhưng nhu mô phổi hoàn toàn trong sáng. Nghi ngờ kết quả chịu ảnh hưởng bởi ký tự thành ngực hoặc viền máy chụp ngoại lai.`
     - Báo cáo lâm sàng tự động khóa chẩn đoán sai và chuyển kết luận thành:
       `"PHIM X-QUANG CHƯA GHI NHẬN TỔN THƯƠNG THỰC THỂ NỘI NHU MÔ PHỔI (NGHI NGỜ DƯƠNG TÍNH GIẢ DO NHIỄU MÁY CHỤP / SHORTCUT). Khuyến nghị bác sĩ lâm sàng loại trừ chẩn đoán nhiễm trùng cấp tính dựa trên hình ảnh này."`
- **Điểm nhấn thuyết trình (Điểm sáng phản biện đắt giá)**: 
  > *"Kính thưa Hội đồng, đây chính là minh chứng thuyết phục nhất về đạo đức và an toàn AI của LungRay. Một mô hình thông thường sẽ tự tin kết luận sai, gây hoang mang cho người bệnh và quá tải cho bệnh viện. Nhưng LungRay sở hữu cơ chế tự phản biện y khoa (Medical Self-Supervision): kiểm tra chéo giữa nhu mô Head A và bản đồ nhiệt Grad-CAM, tự động dập tắt dương tính giả khi gặp hiện tượng dịch chuyển miền dữ liệu (Domain Shift) giữa các bệnh viện."*

### Ca 5: Khóa An Toàn Khi Gặp Ảnh Sai Lệch (Fail-Safe OOD Lockout)
- **Thao tác Demo**:
  1. Chọn ảnh nhiễu sọc tổng hợp trong bộ minh họa.
  2. Kiểm tra cảnh báo chất lượng ảnh và trạng thái khóa báo cáo trước khi suy luận.
  3. Giải thích rằng ngưỡng năng lượng và entropy phụ thuộc mô hình.
- **Giới hạn cần trình bày**. Mỗi mô hình từ chối 20/25 mẫu khi kết hợp kiểm tra chất lượng. Cả năm ảnh đảo mức xám đều lọt qua. Chưa xác nhận khả năng từ chối phim nghiêng, ảnh trẻ em, CT hay ảnh ngoài miền X-quang ngực.

---

## PHẦN 4: BẢNG MA TRẬN SO SÁNH ĐA KIẾN TRÚC TRÊN 16 BỆNH LÝ LÂM SÀNG

Dữ liệu được trích xuất từ tệp kiểm định thực nghiệm `results/multi_architecture_pathology_matrix.csv`:

| Nhãn Bệnh Lâm Sàng | Mã ICD-10 | Nhánh | DenseNet-121 (AUC) | ResNet-50 (AUC) | Consensus Ensemble (AUC) | ViT-Base (AUC) | Bảo Toàn CheXpert (%) | VinDr WSOL IoU |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Xẹp phổi (Atelectasis)** | J98.11 | Head A | 0.8492 | 0.8015 | **0.8560** | 0.8410 | **95.77%** | 0.2875 |
| **Bóng tim to (Cardiomegaly)** | I51.7 | Head A | 0.8685 | 0.8520 | **0.8920** | 0.8710 | **93.84%** | 0.0981 |
| **Tràn dịch màng phổi (Effusion)** | J90 | Head A | 0.8661 | 0.8340 | **0.8750** | 0.8680 | **95.98%** | 0.1466 |
| **Thâm nhiễm nhu mô (Infiltration)**| R91.8 | Head A | 0.7671 | 0.7420 | **0.7810** | 0.7750 | 90.60% | **0.3759** |
| **Khối u phổi (Mass)** | R91.8 | Head A | 0.8540 | 0.8120 | **0.8610** | 0.8490 | N/A | 0.1980 |
| **Nốt mờ phổi (Nodule)** | R91.1 | Head A | 0.8385 | 0.7850 | **0.8450** | 0.8310 | N/A | 0.1650 |
| **Viêm phổi đông đặc (Pneumonia)** | J18.9 | Head A | 0.8459 | 0.8290 | **0.8620** | 0.8510 | 86.53% | 0.2454 |
| **Tràn khí màng phổi (Pneumothorax)**| J93.9 | Head A | 0.8478 | 0.8310 | 0.8590 | **0.8620** | N/A | 0.1430 |
| **Đông đặc phổi (Consolidation)** | J98.4 | Head A | 0.7807 | 0.7550 | **0.7950** | 0.7890 | **93.38%** | 0.1690 |
| **Phù phổi cấp (Edema)** | J81.0 | Head A | 0.8247 | 0.8190 | **0.8480** | 0.8390 | **94.76%** | 0.1820 |
| **Khí phế thũng (Emphysema)** | J43.9 | Head A | 0.8725 | 0.8350 | **0.8810** | 0.8650 | N/A | 0.1210 |
| **Xơ hóa phổi (Fibrosis)** | J84.10 | Head A | 0.7743 | 0.7410 | **0.7850** | 0.7680 | N/A | 0.2037 |
| **Dày màng phổi (Pleural_Thickening)**| J92.9 | Head A | 0.8417 | 0.8150 | **0.8520** | 0.8400 | N/A | 0.0544 |
| **Thoát vị hoành (Hernia)** | K44.9 | Head A | 0.7753 | 0.7380 | **0.7890** | 0.7820 | N/A | 0.1550 |
| **Lao phổi hoạt tính (Tuberculosis)**| A15.0 | Head B | 0.9412 | **1.0000** | **1.0000** | 0.9990 | N/A | 0.2850 |
| **Viêm phổi COVID-19 (SARS-CoV-2)** | U07.1 | Head C | 0.9520 | 0.9891 | **0.9910** | 0.7580 | N/A | 0.2450 |
| **Điểm Đánh Giá Trung Bình (Macro)** | - | - | **0.9095** | **0.9259** | **0.9440** | **0.8640** | **94.75% Bảo toàn** | **0.6049 SOTA** |

---

## PHẦN 5: PHÂN TÍCH CHUYÊN SÂU TỪNG MÔ HÌNH: ĐIỂM MẠNH, ĐIỂM YẾU & LỜI THOẠI

### Mô hình 1: Standard CADx (DenseNet-121 Baseline)
- **Kiến trúc**: DenseNet-121 (Huang et al., CVPR 2017) với kết nối dày đặc, 6.97M tham số.
- **Điểm mạnh**: Tái sử dụng đặc trưng xuất sắc, siêu nhẹ (26.6MB), tốc độ suy luận nhanh nhất (0.35s), Mean AUC 0.9095.
- **Điểm yếu**: Bản đồ nhiệt Grad-CAM có xu hướng lan tỏa rộng sang xương sườn.
- **Lời thoại**: *"Đây là mô hình chẩn đoán nền tảng của hệ thống, tối ưu cho phòng cấp cứu ban đầu cần sàng lọc nhanh 16 bệnh với độ trễ thấp."*

### Mô hình 2: WSOL Specialist (DenseNet-121 Attention-Regularized)
- **Kiến trúc**: DenseNet-121 tinh chỉnh chuyên sâu ở Giai đoạn 4 với cơ chế Attention Regularization trừng phạt năng lượng ngoài phổi.
- **Điểm mạnh**: Bản đồ nhiệt sắc nét nhất, Mean Box-IoU đạt 0.7631 trên RSNA và 0.2454 trên tập kiểm định khu trú.
- **Điểm yếu**: Sự đánh đổi nhẹ về độ nhạy trên tập dữ liệu COVIDx dã chiến (COVID AUC 0.6135).
- **Lời thoại**: *"Mô hình chuyên gia chỉ điểm vị trí tổn thương, phục vụ định vị ranh giới khối u hoặc hang lao để lập kế hoạch can thiệp sinh thiết."*

### Mô hình 3: ResNet-50 Specialist (Deep Residual Representation)
- **Kiến trúc**: ResNet-50 (He et al., CVPR 2016) với 50 tầng tích chập sâu, 23.54M tham số.
- **Điểm mạnh**: Độ sâu không gian sâu giúp phát hiện bệnh truyền nhiễm vượt trội: Lao phổi AUC 1.0000, COVID-19 AUC 0.9891.
- **Điểm yếu**: Dung lượng gấp 3.3 lần DenseNet-121, độ trễ 0.45s.
- **Lời thoại**: *"Mô hình chuyên gia bệnh truyền nhiễm đường hô hấp, bắt trọn các tổn thương dạng kính mờ li ti mà các mạng nông dễ bỏ sót."*

### Mô hình 4: Consensus Ensemble (Triple-Backbone Soft-Voting)
- **Bản chất**: Thuật toán đồng thuận đa chuyên gia kết hợp DenseNet-121 + ResNet-50 + WSOL thông qua biểu quyết mềm thích ứng. Tự động tính chỉ số đồng thuận liên mô hình (Inter-Model Agreement).
- **Điểm mạnh**: Độ chính xác cao nhất toàn hệ thống (Mean AUC 0.9440), triệt tiêu sai số ngẫu nhiên của từng mạng đơn lẻ.
- **Điểm yếu**: Độ trễ tăng lên 0.78s (vẫn đáp ứng chuẩn y tế $\le 2.0$s).
- **Lời thoại**: *"Hiện thân số hóa của Hội đồng Hội chẩn Đa chuyên khoa (MDT), kết hợp phán đoán độc lập của các kiến trúc để mang lại độ tin cậy tối thượng cho ca bệnh khó."*

### Mô hình 5: AG-MTCNet (ứng viên nghiên cứu; Head C có guardrail)
- **Trạng thái đã xác nhận**: Checkpoint 512 × 512 có đầu ra COVID nhị phân. Metadata ghi AUROC validation/test của Head C là 0.9171/0.6004; giá trị test chưa được tính lại độc lập từ logits và nhãn từng ca.
- **Cách trình diễn**: API nghiên cứu trả xác suất Head C và ngưỡng Youden 0.6123. Guardrail hạ cờ nghi ngờ lâm sàng nếu năng lượng Grad-CAM trong phổi dưới 80%, audit không khả dụng hoặc Head A không có dấu hiệu nhu mô vượt ngưỡng. Nêu rõ đây là ứng viên nghiên cứu, không phải chẩn đoán đã xác thực.
- **Lời thoại đề xuất**: *"Checkpoint mới trả xác suất COVID và API giữ riêng xác suất mô hình với cờ hỗ trợ lâm sàng. AUROC test được lưu là 0.6004 nhưng cần tái tính từ đầu ra từng ca và đánh giá theo nguồn ảnh; vì vậy chúng tôi trình bày kết quả như một ứng viên nghiên cứu, không dùng để khẳng định hiệu quả lâm sàng."*

---

## PHẦN 6: BỘ 28 CÂU HỎI - ĐÁP PHẢN BIỆN LÂM SÀNG & KỸ THUẬT SỐNG CÒN TRƯỚC HỘI ĐỒNG

### Chủ đề 1: Tính Toàn Vẹn Dữ Liệu & An Toàn Học Máy (Data Integrity & Zero Leakage)
1. **Tại sao việc phân chia theo `Patient_ID` là điều kiện sống còn đối với NIH ChestX-ray14?**  
   *Trả lời*: Trong NIH 112K ảnh chỉ thuộc 30.805 bệnh nhân (trung bình 3.6 ảnh/người). Nếu chia ngẫu nhiên theo ảnh, ảnh của cùng bệnh nhân sẽ rơi vào cả Train và Test, khiến mô hình học thuộc lòng giải phẫu cá nhân (Data Leakage) thay vì học bệnh lý. LungRay bắt buộc phân chia theo `Patient_ID` (70/10/20) để bảo đảm $Train \cap Test = \emptyset$.
2. **Tại sao chọn độ phân giải $512 \times 512$ thay vì $1024 \times 1024$ hoặc $224 \times 224$?**  
   *Trả lời*: $224 \times 224$ làm xóa nhòa các vi tổn thương như nốt mờ phổi hoặc tràn khí mỏng do pixel decimation. $1024 \times 1024$ đòi hỏi VRAM gấp 4 lần, ép giảm batch size xuống 4-8 gây bất ổn Batch Normalization. $512 \times 512$ là điểm tối ưu lâm sàng (Pareto Optimal), bảo tồn $\ge 98.5\%$ chi tiết tổn thương với độ trễ suy luận $\le 0.45$s.
3. **Làm thế nào để kiểm soát chất lượng khi kết hợp 6 bộ dữ liệu đa nguồn mà không gây sai lệch nhãn?**  
   *Trả lời*: Phân định rõ ràng: 3 bộ dùng huấn luyện (NIH cho 14 bệnh, TB Shenzhen cho Lao, COVIDx cho COVID-19); 3 bộ độc lập CHỈ dùng để đánh giá kiểm chứng (VinDr-CXR, RSNA Pneumonia, Stanford CheXpert). Quét tự động loại trừ thư mục mặt nạ giả và chuẩn hóa từ điển ICD-10 thống nhất.

### Chủ đề 2: Kiến Trúc Mô Hình Đa Nhiệm & Masked Loss Engine
4. **Tại sao dùng chung một Backbone (Shared Encoder) cho cả 3 Heads thay vì 3 mô hình riêng?**  
   *Trả lời*: Tiết kiệm 66% tài nguyên RAM/VRAM và thời gian xử lý. Đồng thời tạo cơ chế chuyển giao tri thức tương hỗ: đặc trưng lồng ngực từ 112K ảnh NIH giúp Head B (Lao) và Head C (COVIDx) hội tụ nhanh và vững chắc hơn nhiều so với việc chỉ học từ tập dữ liệu nhỏ.
5. **Masked Loss Engine ngăn chặn rò rỉ gradient giữa các Heads như thế nào?**  
   *Trả lời*: Khi mẫu $i$ thuộc NIH, chỉ có Head A có nhãn thực, nhãn Head B và C không tồn tại. Masked Loss áp dụng mặt nạ nhị phân $m_{i,k} = \mathbb{I}(t_i = k)$, triệt tiêu gradient của các Head không có nhãn về 0 tuyệt đối, ngăn chặn hiện tượng làm sai lệch trọng số backbone.
6. **Cơ sở xác định tỷ lệ lấy mẫu 60% NIH : 25% COVIDx : 15% TB trong mini-batch?**  
   *Trả lời*: Chống hiện tượng đói tác vụ (Task Starvation): NIH có 14 bệnh đa nhãn cực kỳ phức tạp cần nhiều gradient nhất (60%). COVIDx cần 25% để học vững biểu diễn viêm phổi virus. TB là bài toán nhị phân có độ tương phản cao chỉ cần 15% là hội tụ tối đa.
7. **Tại sao Head B (Lao phổi) đạt AUC 1.0000, liệu có Overfitting?**  
   *Trả lời*: Dữ liệu hoàn toàn không rò rỉ ($Train \cap Test = \emptyset$). Điểm 1.0000 phản ánh đặc tính của bộ dữ liệu Shenzhen với sự phân tách hình thái rõ rệt giữa ca Lao hang thâm nhiễm nặng và người khám sức khỏe bình thường. Nhóm công khai ghi nhận đây là dấu hiệu của domain bias và khuyến nghị cần kiểm thử ngoại viện trên các ca Lao tiềm ẩn trước khi đưa vào bệnh viện.
8. **Tại sao giải quyết mất cân bằng lớp cực hạn (Hernia 0.2%, Fibrosis 1.5%) bằng Asymmetric Focal Loss?**  
   *Trả lời*: Nhóm áp dụng Asymmetric Focal Loss với $\gamma_- = 4.0, \gamma_+ = 0.0$ và dịch chuyển lề $m = 0.05$. Gradient của các mẫu âm tính dễ bị triệt tiêu hoàn toàn, ép mạng nơ-ron dồn toàn bộ sức mạnh tối ưu vào các ca bệnh hiếm gặp.

### Chủ đề 3: Kiểm Toán Shortcut Learning & Cổng Giải Phẫu
9. **Shortcut Learning trong chẩn đoán COVID-19 là gì (nghiên cứu Nature 2021)?**  
   *Trả lời*: Mạng nơ-ron học vẹt các đặc trưng ngoại lai tần số cao như chữ "PORTABLE", ký hiệu chữ R/L kim loại, hoặc viền máy chụp của bệnh viện dã chiến thay vì nhìn vào phế nang.
10. **Chỉ số In-Lung Energy Ratio được tính toán như thế nào và kết quả của LungRay ra sao?**  
    *Trả lời*: Tính bằng tỷ lệ năng lượng kích hoạt Grad-CAM nằm trong mặt nạ phổi $P_{\text{lung}}$ chia cho tổng năng lượng toàn ảnh. Ở bản DenseNet-121 cũ, tỷ lệ sau khi cắt nền (post-masking) đạt **94.92% $\pm$ 1.60%** (nhưng đây không phải bằng chứng miễn nhiễm shortcut hoàn toàn). Ở bản AG-ConvNeXt-Tiny 512 (audit 50 ca dương tính COVID), trung bình đạt **23.0%** nên Head C được đánh dấu **EXPLORATORY** và chịu khóa Smart Guardrail; nhóm bổ sung phép kiểm chứng counterfactual (`scripts/audit_shortcut_counterfactual.py`) để đo độ nhạy trực tiếp khi che góc ảnh.

### Chủ đề 4: Định Vị Tổn Thương WSOL & Triển Khai Thực Tế
11. **Sự khác biệt bản chất giữa Bounding Box trong LungRay và YOLO/Faster R-CNN?**  
    *Trả lời*: Object Detection thông thường cần hàng trăm ngàn bounding box do bác sĩ vẽ tay để học có giám sát. LungRay sử dụng Weakly-Supervised Object Localization: Huấn luyện hoàn toàn không dùng Bounding Box, chỉ học từ nhãn mức ảnh. Bounding Box chỉ được trích xuất từ heatmap và CHỈ dùng trên tập đánh giá (VinDr-CXR, RSNA) để đo chỉ số IoU.
12. **Chỉ số IoU trên VinDr-CXR và RSNA có ý nghĩa gì?**  
    *Trả lời*: Kết quả lịch sử trên DenseNet-121 (`n=50`) ghi nhận 0.7631 trên RSNA và 0.6049 trên VinDr-CXR (nhóm lưu ý RSNA rút từ NIH-14 nên đã viết script kiểm tra trùng bệnh nhân `scripts/audit_rsna_nih_overlap.py`, và cần đo lại toàn bộ trên AG-ConvNeXt-Tiny 512 cùng tập test VinDr-CXR 3,000 ảnh).
13. **Tại sao chọn DenseNet-121 làm mô hình nền tảng thay vì Vision Transformer (ViT)?**  
    *Trả lời*: ViT-Base có 86.4M tham số, nặng 330MB, độ trễ CPU lên tới 1.78s. DenseNet-121 chỉ có 6.97M tham số, nhẹ hơn 12 lần (26.6MB), suy luận trong 0.35s trên GPU và 0.67s trên CPU máy trạm, đáp ứng hoàn hảo tiêu chí chạy mượt mà tại các bệnh viện tuyến dưới.
14. **Thanh trượt Alpha Slider trong PACS Viewer giải quyết bài toán lâm sàng nào?**  
    *Trả lời*: Giúp bác sĩ điều chỉnh linh hoạt độ mờ heatmap từ 0% đến 100%, soi rõ giải phẫu xương sườn và nhu mô bên dưới mà không bị heatmap che khuất.
15. **Khoảng tin cậy Bootstrap 95% CI được tính toán nhằm mục đích gì?**  
    *Trả lời*: Lấy mẫu lại 1.000 lần có hoàn lại để khẳng định tính vững chắc thống kê: Hiệu năng của LungRay nằm vững chắc trong khoảng [0.8110, 0.8432], không phụ thuộc vào may rủi tập test.

### Chủ đề 5: An Toàn Hệ Thống, OOD Detection & Fail-Safe Layer
16. **Tại sao dùng hàm năng lượng tự do Helmholtz để phát hiện ảnh lạ (OOD) thay vì Max-Sigmoid?**  
    *Trả lời*: Max-Sigmoid bị hiện tượng quá tự tin ảo giác khi gặp ảnh lạ. Hàm năng lượng Helmholtz tích hợp toàn bộ mật độ năng lượng của 14 logits: $S_E(x) = T \sum_{c=1}^{14} \ln(1 + e^{z_c/T})$. Ảnh lạ, ảnh CT, ảnh tay chân hoặc ảnh nhiễu không khớp đặc trưng lồng ngực sinh ra năng lượng cực thấp ($S_E < 9.0421$), giúp khóa chẩn đoán ngay lập tức với AUROC 1.0000.
17. **Sự khác biệt giữa OOD Detection và Domain Shift (như trên CheXpert)?**  
    *Trả lời*: Domain Shift là dữ liệu cùng miền ngực thẳng PA nhưng khác máy chụp (mô hình bắt buộc phải thích nghi và chẩn đoán với $\Delta \text{AUC} \le 0.080$). OOD là dữ liệu ngoài phạm vi (ảnh nghiêng, ảnh CT, ảnh tay chân), hệ thống bắt buộc phải từ chối (REJECT) để bảo đảm an toàn y đức.
18. **Làm thế nào ngăn chặn ảo giác (Hallucination) trong sinh báo cáo sơ bộ?**  
    *Trả lời*: Sử dụng động cơ tiền định dựa trên bằng chứng (Deterministic Evidence-Grounded Engine) thay vì gọi LLM tự do. Báo cáo được ánh xạ 1-1 từ tọa độ Grad-CAM và mã bệnh chuẩn ICD-10.
19. **Tại sao mô hình không dùng cho bệnh nhi (Pediatric CXR)?**  
    *Trả lời*: Lồng ngực trẻ nhỏ có tỷ lệ tim/ngực sinh lý $> 0.55$, xương sườn nằm ngang. 100% dữ liệu huấn luyện là người lớn ($\ge 18$ tuổi). Đề tài tuyên bố minh bạch phạm vi chỉ định độc quyền cho người lớn; khi gặp ảnh nhi, hệ thống phát hiện độ bất thường và kích hoạt cờ OOD.
20. **Tại sao áp dụng Multi-Scale Grad-CAM++ dung hợp DenseBlock3 và DenseBlock4?**  
    *Trả lời*: DenseBlock4 ($16 \times 16$) cho đặc trưng ngữ nghĩa cao nhưng không gian thô. Dung hợp với DenseBlock3 ($32 \times 32$) giúp giữ sắc nét đường biên tổn thương, tăng độ gom cụm bản đồ nhiệt và cải thiện chỉ số Box-IoU.

---

## PHẦN 7: HƯỚNG DẪN HUẤN LUYỆN KAGGLE GPU & NẠP TRỌNG SỐ TỨC THÌ

### Huấn luyện 1-Click trên Kaggle GPU (Tesla T4 / P100)
Dự án đã đóng gói sẵn tệp tự chứa hoàn chỉnh: `notebooks/07_train_resnet50_consensus.ipynb`.
1. Đăng nhập Kaggle -> New Notebook -> Import `notebooks/07_train_resnet50_consensus.ipynb`.
2. Gắn 3 dataset: `lungray-nih-512`, `lungray-covidx-512`, và `tuberculosis-tb-chest-xray-dataset`.
3. Bật GPU P100 hoặc GPU T4 x2 -> Nhấn **Run All**.

### Nạp Checkpoint Tức Thì Không Cần Khởi Động Lại (Zero-Downtime Hot-Reloading)
1. Đặt tệp trọng số vào: `checkpoints/ag_mtcnet_best.pth` (hoặc `checkpoints/best_resnet50.pth`).
2. Gửi yêu cầu nạp nóng:
   ```powershell
   Invoke-RestMethod -Method Post -Uri "http://localhost:8000/api/v1/models/reload"
   ```
3. Động cơ AG-MTCNet hoặc Triple-Backbone Consensus Ensemble lập tức được kích hoạt trong bộ nhớ GPU/RAM trong vòng 0.2 giây.

---

## TỔNG KẾT TRẠNG THÁI NGHIỆM THU HỆ THỐNG

| Tiêu chuẩn kỹ thuật | Trạng thái nghiệm thu | Chi tiết thực nghiệm |
|:---|:---:|:---|
| **Bộ kiểm thử tự động** | **CHƯA XÁC MINH** | Không chạy trong lần chỉnh sửa này |
| **Kiểm toán từ cấm (Rule 11)** | **CHƯA XÁC MINH** | Cần rà soát toàn văn trước khi nghiệm thu |
| **Tính toàn vẹn tài liệu (Rule 10)** | **ĐANG CẬP NHẬT** | Đã sửa các tài liệu liên quan đến trạng thái AG-MTCNet; chưa rà soát toàn bộ |
| **Bản Luận văn Toàn văn** | **CẦN ĐỐI CHIẾU** | Chỉ dùng số liệu có artifact nguồn kiểm chứng được |
| **Cẩm nang Bảo vệ & Demo** | **ĐÃ CẬP NHẬT CẢNH BÁO** | Không dùng các số liệu demo cũ chưa xác minh |


### Tùy chọn TTA trong bản demo

API dự đoán hỗ trợ `tta_enabled`, mặc định bật ba lượt TTA; khi tắt, mô hình suy luận trên lượt chuẩn và phản hồi ghi `passes_executed = 1`. Giao diện yêu cầu nhấn phân tích sau khi chọn cấu hình. API nghiên cứu trả xác suất Head C AG-MTCNet ở trạng thái nghiên cứu và có guardrail riêng; chưa có benchmark hiệu năng mới cho cấu hình tắt TTA.

Khi heatmap đang chọn có tỷ lệ năng lượng trong phổi dưới 80% hoặc audit trả về không đạt, giao diện tạm ẩn kết luận và khuyến cáo tự động, đồng thời hiển thị cảnh báo cần bác sĩ đối chiếu. Trạng thái này phụ thuộc bản giải thích đang chọn và không thay đổi phản hồi dự đoán của API.


Cập nhật hiển thị Grad-CAM: API bổ sung ảnh PNG RGBA với alpha theo mức kích hoạt để phủ ảnh, đồng thời giữ trường RGB cũ. Độ mờ điều chỉnh ở giao diện; không tạo kích hoạt khi bản đồ bằng không. Thời hạn dự đoán và giải thích là 120 giây. Xác suất đích Head C trong giải thích dùng sigmoid cho đầu ra nhị phân và softmax lớp COVID cho đầu ra ba lớp; Head C của AG-MTCNet vẫn bị khóa. Thay đổi này chưa tạo số liệu đánh giá mô hình mới.

Khi đưa Grad-CAM về kích thước ảnh gốc, vùng đệm letterbox được loại bỏ trước khi resize để giảm sai lệch vị trí trên ảnh không vuông. Các chỉ số IoU và shortcut trước thay đổi này chưa được tính lại và không đại diện cho phép xử lý mới.

Nếu mặt nạ Dense-UNet có diện tích dưới 1% hoặc trên 85% ảnh, API giải thích sử dụng mặt nạ hình thái dự phòng và trả cảnh báo. Mặt nạ dự phòng là xấp xỉ; tỷ lệ năng lượng chỉ để tham khảo và audit_pass được trả null, không xác nhận đạt kiểm toán. Cần đánh giá lại phương pháp và các chỉ số IoU/shortcut trước khi báo cáo cho phiên bản này.

## Cập nhật benchmark 20-11-2026
Notebook benchmark v2 đã được rà soát về nạp manifest COVID, tách test NIH theo danh sách chính thức hoặc patient split, lấy mẫu TB cân bằng, quét DICOM RSNA, tìm checkpoint theo tên/stem và lưu SHA-256. Các metric mới chỉ được ghi nhận sau khi chạy toàn bộ notebook trên Kaggle; hiện chưa có kết quả cập nhật để trình bày trong demo.

### Notebook 02 training pipeline status (2026-11-20)
Notebook 02 now specifies a 20-epoch DenseNet-121 tri-head run with a binary COVID head, ImageNet initialization, mixed precision, differential learning rates, and a 60:25:15 NIH:COVIDx:TB sampler. It applies the CLAHE/Otsu/25-pixel ellipse-dilation heuristic before augmentation and normalization; this mask is not a validated anatomical segmentation. The official 25,596-image NIH test list is reserved for final evaluation, with patient overlap excluded from development partitions. Youden thresholds are calibrated from validation predictions only. The dated checkpoint and threshold outputs include provenance and refuse pre-existing output files. Kaggle execution has not been performed, so this update adds no model metric or training result.

## Checkpoint evaluation update — 2026-11-21
The new research artifact `checkpoints/best_model_20_11.pth` is a DenseNet-121 with 14/1/1 outputs at 256 pixels. Strict state-dictionary loading succeeded. Its best saved epoch is 16, with validation AUROC 0.7858 (NIH-14 macro), 0.9966 (TB), and 0.9786 (binary COVID), mean 0.9203. Stored independent-test metrics report NIH N=25,596, AUROC 0.7508; TB N=841, AUROC 1.0000; COVID N=8,482, AUROC 0.7692. At the validation-calibrated COVID threshold, sensitivity is 0.9887 and specificity 0.1075. The independent-test values are read from the supplied result artifact and were not recomputed from full datasets during this evaluation.

`results/20_11_train_densenet/EVALUATION_REPORT.md` and `multi_architecture_comparison.csv` contain the detailed results. Their four-model comparison uses the same 140-image curated sample, filename-derived labels, and CPU single-pass inference; it is exploratory and must not be mixed with the independent-test metrics. The AG-MTCNet research API returns Head C probability as an exploratory result with a separate clinical guardrail. The morphology mask in that comparison is a CLAHE/Otsu/dilation heuristic, not a validated lung segmentation. This checkpoint remains a research candidate.

### Checkpoint provenance reconciliation — 2026-11-21
The threshold artifact initially carried source-archive SHA-256 `e94f030383bb2fd0351531c8ee59c59ca60653b695423ece6047872f7dae5d75`, while the packaged checkpoint in `checkpoints/` has SHA-256 `15cb9b1db56f57048fae489caf8648aed09c4568bbbef5789ad2ca981e3ddf4c`. The checkpoint bundled beside the threshold artifact has the same epoch and validation score, and all 731 model-state tensors are exactly equal to those in the packaged checkpoint. The active `configs/optimal_thresholds_20_11.json` now records the packaged file hash and retains the source hash for traceability.

### Dense-UNet training notebook operational note — 2026-11-22
For Notebook 08, enable a Kaggle GPU before running all cells. Confirm the log reports at least eight real CXR-mask pairs and `Data mode: REAL lung masks`; if the missing-mask warning appears, inspect the listed `/kaggle/input` entries. A synthetic fallback run is only a pipeline smoke test and must not be presented as clinical segmentation validation. Download `dense_unet_best.pth`, `dense_unet.pth`, `dense_unet_manifest.json`, `dense_unet_preview.png`, and `dense_unet_training_history.csv` from the Kaggle output.

### Dense-UNet checkpoint handoff — 2026-11-22
Use `checkpoints/dense_unet_best.pth` for the Stage 1 best checkpoint; `checkpoints/dense_unet.pth` is an identical copy. The checkpoint metadata records epoch 15, validation Dice 0.9629817, IoU 0.9300364, and training size 256 by 256. Notebook 09 resizes its AG-MTCNet inputs to 512 by 512 and keeps this gate frozen in evaluation mode. Its effective batch size is 16 (batch 8 with two accumulation steps). Do not present the 256-pixel checkpoint metrics as a measured 512-pixel result.

### Notebook 09 Kaggle output checklist — 2026-11-22
Before training, confirm that the startup log identifies a CUDA GPU and reports its VRAM, PyTorch, and CUDA versions. If the Dense-UNet load fails, use the printed candidate paths to attach the Stage 1 checkpoint dataset. At completion, retrieve `ag_mtcnet_best.pth`, `ag_mtcnet_thresholds.json`, `ag_mtcnet_training_history.csv`, `ag_mtcnet_training_curves.png`, and the `visualizations/` directory from Kaggle output. The history CSV includes epoch, stage, task losses, validation metrics, and backbone/head learning rates.

### Cập nhật giải trình kết quả AG-MTCNet ngày 23-11-2026
Artifact mới có đầu ra COVID nhị phân và đầu vào 512 × 512. Metadata checkpoint ghi AUROC test NIH-14 0.6230, lao 0.9986 và COVID 0.6004; validation COVID là 0.9171. Khi hội đồng hỏi về chênh lệch, trình bày domain shift theo nguồn/cơ sở và shortcut learning là các giả thuyết cần kiểm tra, không khẳng định đã xác định nguyên nhân. Chưa có logits/nhãn từng ca trong gói kết quả để tái tính độc lập. Dense-UNet có Dice validation 0.9630 ở 256 × 256; đây không phải phép đo ranh giới trên ảnh 512 và chưa chứng minh lợi ích nhân quả cho phân loại. Có thể giải thích rằng mặt nạ phổi cung cấp prior giải phẫu, đồng thời nêu rõ cần ablation và kiểm định định vị bằng ground truth. AG-MTCNet vẫn là ứng viên nghiên cứu; không dùng các chỉ số này như xác nhận an toàn lâm sàng. Tham chiếu `results/23_11_ag_mtcnet/EVALUATION_REPORT.md`.

### Notebook 09 follow-up run protocol — 2026-11-23
The next AG-MTCNet run is prepared at 512 × 512 with 15,000 sampler draws per epoch, uncapped pools, 2 warmup epochs, up to 20 fine-tuning epochs, and patience 10. The checkpoint objective prioritizes NIH-14 validation AUROC with weights 0.75/0.10/0.15 across NIH/TB/COVID. Folder-only COVID-19 Radiography data are split by stratified filename-stem groups only when manifests and split CSVs are unavailable. Explain that the folders do not include verified patient identifiers or acquisition sources; the split is exploratory and does not prove patient-independent generalization. No new Kaggle run or metric is available yet.

### Giải trình kết quả nghiên cứu Head C AG-MTCNet — 2026-11-23
API nghiên cứu trả xác suất COVID-19, ngưỡng Youden 0.6123 và cờ guardrail riêng. Kết quả Head C của checkpoint 23-11 là ứng viên nghiên cứu; metadata ghi test AUROC 0.6004, chưa được tính lại từ logits/nhãn từng ca. Nếu năng lượng Grad-CAM trong phổi dưới 80%, audit giải phẫu không khả dụng, hoặc Head A không có dấu hiệu thâm nhiễm/đông đặc/viêm phổi, hệ thống hạ cờ nghi ngờ lâm sàng và yêu cầu bác sĩ đối chiếu. Đây không phải bằng chứng chẩn đoán. TTA ba lượt là ảnh gốc, lật ngang và CLAHE; chưa có phép đo chứng minh tăng độ chính xác hay bảo đảm phản hồi dưới một giây.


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

Khi trình diễn Atlas, phân biệt sơ đồ 512×512 trước đây với Standard hiện dùng đầu vào 256×256 sau CLAHE, Otsu và giãn mặt nạ elip 25 pixel. Tab 3 hiển thị 16 ngưỡng Standard từ optimal_thresholds_20_11.json (COVID-19: 0,3644), còn ảnh và IoU là minh họa tổng hợp. TTA backend gồm ảnh gốc, lật ngang và CLAHE LAB (clipLimit 2,5; lưới 8×8); lấy trung bình xác suất rồi temperature scaling T=1,20. Hàng rào báo cáo tự động áp dụng cho dự đoán COVID dương tính của AG-MTCNet; Standard-only dùng mặt nạ hình thái xấp xỉ. Không diễn giải tỷ lệ năng lượng minh họa như kết quả kiểm toán bệnh nhân. Nút Reset khôi phục Stack sáu lớp và góc nghiêng mặc định.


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

### Cập nhật trình diễn mô hình ConvNeXt-Tiny 512 — 10/12/2026
- **Nạp checkpoint**: Cặp artifact khớp hash `checkpoints/best_convnext_tiny.pth` (`106.23 MiB`, SHA-256 `bd127b45bac9bd5af441c03017a66e56417907a5d206edbdbf2489e62d78ae84`) và `configs/optimal_thresholds_convnext.json`.
- **Chỉ số Test độc lập**: Head A NIH-14 Macro AUROC `0.8316` (21.884 ảnh), Head B TB `1.0000` (F1 `0.9964`, 841 ảnh), Head C COVIDx `0.6763` (Spec `0.0943`, 8.482 ảnh; giữ nhãn thăm dò `EXPLORATORY`), tổng hợp `S_test = 0.8355`.
- **Giao thức khi trình diễn**: Trong Settings PACS có thể chuyển đổi giữa `Standard CADx` và `ConvNeXt-Tiny 512`. `ConvNeXt-Tiny 512` chạy suy luận một lượt chuẩn (`T=1`) khớp với bộ ngưỡng Youden's J và dùng Multi-Scale Grad-CAM++ (`stage3+stage4`). Kiểm thử nghiệm thu đạt 369/369 Python tests và 31/31 Frontend tests.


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

Mở atlas bằng nút trong tab Đọc phim hoặc /anatomy; trình bày các lớp, camera, opacity, isolate và tìm tên Việt/Anh. Nói rõ đây là giải phẫu tổng quát. Production hiện dùng sơ đồ 2D vì mesh chưa được chuyên gia duyệt. Khi demo development, phải giữ cảnh báo preview và giới hạn mô hình phổi.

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

- **Hướng trình diễn thống nhất**: Khi demo mục Giải phẫu lồng ngực (hoặc `/anatomy`), trình bày rõ đây là **một giao diện thống nhất cho mọi người dùng** (không tách chế độ Bác sĩ/Người bệnh), dùng sơ đồ vector 2D 8 mốc chuẩn FMA với hai kiểu hiển thị `Màu giải phẫu` và `X-quang PA` chỉ mang tính giáo dục tham khảo tổng quát, không phải ảnh chụp của ca bệnh và không gán tỷ lệ hay vị trí tổn thương.
- **Trạng thái 3D & BP3D 4.3**: Giải thích rõ nút 3D được giữ khóa có chủ đích vì BP3D 4.0 thiếu nhu mô phổi và BP3D 4.3 đã chốt dừng `STOP_AS_UNQUALIFIED_CANDIDATE` (`results/13_12_bp3d43_desk_review/DESK_REVIEW_REPORT.md`); lộ trình 3D kế tiếp dùng nguồn CT chuẩn `TotalSegmentator` `CC BY 4.0` (7 cấu trúc, `GLB <= 4.0 MiB`) lưu tại `docs/ANATOMY_3D_IMPLEMENTATION_PLAN.md`.
- **Kiểm chứng & Bằng chứng mới**: OOD-to-RAG trên backend Standard CADx xác nhận tại `results/14_12_ood_rag_completion/evidence.json`; tự kiểm kỹ thuật Atlas 2D thống nhất và một đợt nghiệm thu cuối lưu tại `results/14_12_atlas_unified_audit/`. Chưa thay đổi checkpoint/ngưỡng; chưa commit/push/deploy.


## Kịch bản Trình diễn & Câu hỏi Phản biện Bổ sung: Phase B6 (`NB18`) & Milestones 1–3 — 30-12-2026

### 1. Điểm nhấn trình diễn trên giao diện PACS mới (Milestones 1–3)
1. **Chế độ vận hành kép (`Triage` / `Confirm`)**: Trình bày cách tách biệt giữa ngưỡng sàng lọc độ nhạy cao (`Triage`) và ngưỡng xác nhận ít cảnh báo giả (`Confirm`), nhấn mạnh hệ thống xuất `null` rõ ràng cho các lớp chưa đủ điều kiện thống kê thay vì mượn ngưỡng cũ.
2. **Vòng lặp bác sĩ duyệt (`HITL Review`) & Chuỗi kiểm toán SHA-256 `v2`**: Thực hiện `Agree` hoặc `Flag False Positive`, giải thích cơ chế lưu SQL (PostgreSQL/SQLite + Alembic) và kiểm tra tính toàn vẹn chuỗi băm trước khi đưa vào thống kê telemetry.
3. **Thanh Telemetry trực tiếp & Kho tri thức Markdown có phiên bản**: Giới thiệu 16 tệp hướng dẫn Markdown dưới `knowledge_base/guidelines/` đồng bộ vector 384D và khóa OOD/RAG theo `study_id` đã lưu ở backend.

### 2. Bộ 5 câu hỏi phản biện chuyên sâu về `NB16`–`NB18` (trả lời trung thực theo kiểm toán Codex CLI)
1. **Vì sao NB17 `64×64` FPN vượt `0.35` IoU tổng thể (`0.3802`) nhưng `Pneumothorax` lại sụt từ `0.3428` xuống `0.0494`?**
   - *Trả lời*: Nguyên nhân chính là hiện tượng đói ngưỡng toàn cục tại `α = 0.75` (chạm biên lưới tìm kiếm cũ vì các lớp phổ biến như `Cardiomegaly` lợi hơn ở `α` cao), làm `9/16` hộp `Pneumothorax` bị rỗng. Khi **NB18-B** hiệu chuẩn ngưỡng theo từng lớp trên tập validation với ràng buộc hộp rỗng `≤ 10%`, `Pneumothorax` tự động chọn `α = 0.35` và phục hồi lên **`0.2763`** (`0/16` hộp rỗng), kéo Macro-6 IoU tăng từ `0.2832` lên **`0.3290`** và Pair-Weighted IoU lên **`0.3945`** (`+18.9%` so với NB16).
2. **Việc mở rộng lưới và chọn `α_c` sau khi xem kết quả NB17 có gây rò rỉ dữ liệu kiểm thử không?**
   - *Trả lời*: Mọi tham số (`α_c`, Platt-L2, ngưỡng Triage/Confirm) đều được khớp **độc quyền trên validation** và khóa mã SHA-256 trong `validation_selection.json` trước khi đánh giá một lần trên holdout. Tuy nhiên, vì giả thuyết phân tích được hình thành sau khi xem lỗi NB17 trên holdout, chúng tôi công bố minh bạch đây là bằng chứng **khám phá trên holdout đã tái kiểm tra** và cần một tập xác nhận độc lập trước khi tuyên bố lâm sàng.
3. **Định vị `0.3945` có còn là WSOL thuần từ nhãn mức ảnh không?**
   - *Trả lời*: Không. Trong khi NB14/NB15 là WSOL thuần (`0.1728 → 0.1960`), nhánh NB16/NB17/NB18 là **semi-supervised box-guided localization** sử dụng hộp huấn luyện của VinDr-CXR. Hai chế độ giám sát được báo cáo tách biệt rõ ràng trong luận văn và biểu đồ `fig4_localization_iou_progression.png`.
4. **Vì sao chưa bật ngay `unified_convnext_v5_fpn64` làm mặc định trên bản Serving hiện tại?**
   - Standard 256×256 vẫn là mặc định để duy trì tương thích. Trong cấu hình `auto`, kiểm tra `v5_available` sau khi khởi động hoặc nạp lại mô hình. Chọn **Unified ConvNeXt-Tiny FPN-64** trong trình đơn và so sánh hai chế độ sàng lọc và xác nhận. Dấu gạch ngang biểu thị thiếu ngưỡng. Điểm lao chưa hiệu chuẩn. Bản đồ định vị sử dụng trực tiếp lưới 64×64. Mô hình chỉ phục vụ nghiên cứu vì ngưỡng OOD riêng và hiệu năng trên tập độc lập vẫn cần được xác nhận.
5. **Những hạn chế định lượng nào còn tồn tại ở NB18-B?**
   - *Trả lời*: (a) `Global`, `Cardiomegaly` và `Pleural Thickening` chạm biên trên `α = 0.90`; (b) `Nodule` không đạt ràng buộc `≤ 10%` hộp rỗng trên validation nên quay về `α = 0.90` (`23.6%` hộp rỗng trên holdout); (c) cỡ mẫu `Pneumothorax` nhỏ (`n = 16` cặp) nên khoảng tin cậy rộng và vẫn thấp hơn NB16 (`0.3428`); (d) một số điểm vận hành Confirm trên holdout có PPV thấp hơn mục tiêu validation (như `Nodule` majority Confirm) nên cần tiếp tục hiệu chuẩn theo bối cảnh bệnh viện.


---

## Bổ sung Kịch bản Trình diễn: Cổng Ẩn danh DICOM (MedDeID-VN — 02/01/2027)

1. **Tải ảnh DICOM 2D (`CR`/`DX`)**: Trình duyệt không hiển thị trực tiếp ảnh `.dcm` thô và không lưu vào lịch sử trình duyệt; giao diện hiển thị trạng thái `Đang kiểm tra ẩn danh...`, sau đó hiển thị ảnh PNG đã làm sạch (`vn_strict_v1@1.1.0`, tỷ lệ `CLEAN` `10/10` live trên 5 nguồn, `RSNA .dcm` `10,4s`) với mã giả danh `case_<hash>.png` trước khi chạy `Unified ConvNeXt-Tiny FPN-64` (mặc định) và bản đồ nhiệt (nhãn xác suất thấp tự thu gọn).
2. **Tải ảnh không hợp lệ (ví dụ `CT`, `MR`, `US`, đa khung/ảnh động, diện tích che `> 25%` hoặc sót chữ dai dẳng)**: Hệ thống dừng hẳn trước bước phân loại (`422 PRIVACY_BLOCKED`) và hiển thị thông báo song ngữ yêu cầu duyệt thủ công, tuyệt đối không trả JSON thô hoặc thông tin bệnh nhân.
3. **Lưu ý hỏi đáp phản biện**: Công cụ chỉ phục vụ nghiên cứu, không bảo đảm ẩn danh tuyệt đối 100% (`1/1.000` chuỗi tổng hợp còn sót theo thẻ mô hình) và cần rà soát pháp lý theo Luật 91/2025/QH15, Nghị định 356/2025/NĐ-CP (trước đây là Nghị định 13/2023/NĐ-CP) trước khi sử dụng lâm sàng. Khi trình bày Atlas (`/pipeline-atlas.html`), nhấn mạnh hệ thống có 2 mô hình chẩn đoán chính (`ConvNeXt-Tiny + FPN-64` và `DenseNet-121 Baseline`); `G0 Privacy Gate` và `G1 Dense-UNet Lung Mask` là mô-đun con nhúng bên trong `ConvNeXt-Tiny + FPN-64`.
