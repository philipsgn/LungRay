export type PaperLang = "vi" | "en";

export interface SplitRow {
  source: string;
  train: string;
  val: string;
  holdout: string;
  policyVi: string;
  policyEn: string;
}

export interface LocVariantRow {
  id: string;
  labelVi: string;
  labelEn: string;
  alpha: string;
  pairWeighted: string;
  macro6: string;
  nonCardio: string;
  hit030: string;
  hit050: string;
  empty: string;
  highlight?: boolean;
}

export interface LocPerClassRow {
  pathology: string;
  n: number;
  nb16: string;
  nb17: string;
  nb18a: string;
  nb18b: string;
  selectedAlpha: string;
  emptyNb18b: string;
  fallbackNote?: boolean;
}

export interface CalRow {
  sourceVi: string;
  sourceEn: string;
  n: string;
  classes: string;
  auroc: string;
  brier: string;
  nll: string;
  ece: string;
  deltaEceCi: string;
}

export interface DemoCaseItem {
  id: string;
  tag: string;
  img: string;
  titleVi: string;
  titleEn: string;
  descVi: string;
  descEn: string;
}

export interface PathologyItem {
  code: string;
  nameEn: string;
  nameVi: string;
  icd10: string;
  plate: string;
  tierVi: string;
  tierEn: string;
  summaryVi: string;
  summaryEn: string;
}

export interface DisclosureItem {
  num: string;
  titleVi: string;
  titleEn: string;
  bodyVi: string;
  bodyEn: string;
}

export interface ReferenceItem {
  id: number;
  authors: string;
  year: string;
  title: string;
  venue: string;
  linkLabel: string;
  url: string;
}

export const PAPER_META = {
  monographTag: "LungRay Technical Monograph · v5.0 (NB18 Audited)",
  statusBadgeVi: "NB18: PASS 6/6 · Serving: Conditional GO",
  statusBadgeEn: "NB18: PASS 6/6 · Serving: Conditional GO",
  dateVi: "30 tháng 12, 2026",
  dateEn: "30 December 2026",
  affiliation: "FPT University · AI Engineering · Ho Chi Minh City",
  authors: "Phan Tấn Phát (Lead Author) · Dual-Agent Verification: Antigravity + Codex CLI",
  checkpointSha: "cac6c215431ea66898b3369004b761e681b6471d23352ef5681565e0f7b8ba98",
  codeUrl: "https://github.com/philipsgn/LungRay",
  liveDemoUrl: "https://lung-ray.vercel.app/",
  bibtex: `@techreport{phan2026lungray_v5,
  title   = {LungRay: Multi-Hospital Chest X-Ray Diagnosis, Box-Guided 64x64 FPN Localization, Source-Specific Platt-L2 Calibration, and Fail-Safe Corrective RAG},
  author  = {Phan, Tan Phat},
  year    = {2026},
  month   = {dec},
  institution = {FPT University},
  note    = {Phase B6 (NB18) audited technical monograph, v5.0},
  url     = {https://github.com/philipsgn/LungRay}
}`,
};

export const SPLIT_TABLE: SplitRow[] = [
  {
    source: "NIH ChestX-ray14",
    train: "78,566",
    val: "2,000 (monitor)",
    holdout: "21,884",
    policyVi: "Chia theo Patient_ID (không rò rỉ bệnh nhân), 14 nhãn bệnh",
    policyEn: "Patient_ID-disjoint split (zero patient leakage), 14 pathology labels",
  },
  {
    source: "CheXpert-small (Frontal)",
    train: "150,385",
    val: "2,000 (dev monitor)",
    holdout: "20,000",
    policyVi: "Masked U-Ignore trên 8 nhãn chồng lấn, ảnh thẳng frontal",
    policyEn: "Masked U-Ignore across 8 overlapping labels, frontal radiographs",
  },
  {
    source: "VinDr-CXR (15,000 train)",
    train: "10,500",
    val: "1,500 (381 box+)",
    holdout: "3,000 (759 box+)",
    policyVi: "Đánh giá Union & Majority (≥2/3 bác sĩ), 1,253 cặp hộp chuẩn",
    policyEn: "Union & Majority (≥2/3 readers), 1,253 annotated image–class box pairs",
  },
];

export const LOC_VARIANTS_TABLE: LocVariantRow[] = [
  {
    id: "nb16",
    labelVi: "NB16 (32×32, Box-Guided)",
    labelEn: "NB16 (32×32, Box-Guided)",
    alpha: "0.55 (global)",
    pairWeighted: "0.3318",
    macro6: "0.2980",
    nonCardio: "0.1639",
    hit030: "47.65%",
    hit050: "38.15%",
    empty: "39",
  },
  {
    id: "nb17",
    labelVi: "NB17 (64×64 FPN, Box-Guided)",
    labelEn: "NB17 (64×64 FPN, Box-Guided)",
    alpha: "0.75 (global)",
    pairWeighted: "0.3802",
    macro6: "0.2832",
    nonCardio: "0.2048",
    hit030: "53.39%",
    hit050: "42.54%",
    empty: "85",
  },
  {
    id: "nb18a",
    labelVi: "NB18-A (64×64 FPN, lưới mở rộng)",
    labelEn: "NB18-A (64×64 FPN, expanded grid)",
    alpha: "0.90 (global)",
    pairWeighted: "0.3903",
    macro6: "0.2699",
    nonCardio: "0.2109",
    hit030: "54.59%",
    hit050: "43.18%",
    empty: "110",
  },
  {
    id: "nb18b",
    labelVi: "NB18-B (64×64 FPN, ngưỡng theo lớp)",
    labelEn: "NB18-B (64×64 FPN, per-class α)",
    alpha: "0.30–0.90",
    pairWeighted: "0.3945",
    macro6: "0.3290",
    nonCardio: "0.2175",
    hit030: "55.15%",
    hit050: "42.94%",
    empty: "83",
    highlight: true,
  },
];

export const LOC_PER_CLASS_TABLE: LocPerClassRow[] = [
  { pathology: "Atelectasis", n: 34, nb16: "0.2730", nb17: "0.2618", nb18a: "0.1883", nb18b: "0.2773", selectedAlpha: "0.30", emptyNb18b: "2 (5.9%)" },
  { pathology: "Cardiomegaly", n: 440, nb16: "0.6421", nb17: "0.7043", nb18a: "0.7217", nb18b: "0.7217", selectedAlpha: "0.90", emptyNb18b: "6 (1.4%)" },
  { pathology: "Effusion", n: 197, nb16: "0.3114", nb17: "0.3219", nb18a: "0.3435", nb18b: "0.3327", selectedAlpha: "0.85", emptyNb18b: "12 (6.1%)" },
  { pathology: "Nodule", n: 174, nb16: "0.1317", nb17: "0.2218", nb18a: "0.2113", nb18b: "0.2113", selectedAlpha: "0.90*", emptyNb18b: "41 (23.6%)", fallbackNote: true },
  { pathology: "Pleural Thickening", n: 392, nb16: "0.0872", nb17: "0.1397", nb18a: "0.1547", nb18b: "0.1547", selectedAlpha: "0.90", emptyNb18b: "22 (5.6%)" },
  { pathology: "Pneumothorax", n: 16, nb16: "0.3428", nb17: "0.0494", nb18a: "0.0000", nb18b: "0.2763", selectedAlpha: "0.35", emptyNb18b: "0 (0.0%)" },
];

export const BOOTSTRAP_LOC_DELTAS = [
  {
    pair: "NB18-B − NB16",
    pairWeighted: "+0.0627 [+0.0543, +0.0711]",
    macro6: "+0.0309 [+0.0143, +0.0468]",
    nonCardio: "+0.0536 [+0.0422, +0.0650]",
    pneumo: "−0.0665 [−0.1253, −0.0088]",
  },
  {
    pair: "NB18-B − NB17",
    pairWeighted: "+0.0143 [+0.0095, +0.0192]",
    macro6: "+0.0458 [+0.0223, +0.0693]",
    nonCardio: "+0.0127 [+0.0057, +0.0196]",
    pneumo: "+0.2275 [+0.1177, +0.3468]",
  },
  {
    pair: "NB18-B − NB18-A",
    pairWeighted: "+0.0042 [+0.0005, +0.0082]",
    macro6: "+0.0590 [+0.0357, +0.0827]",
    nonCardio: "+0.0065 [+0.0008, +0.0125]",
    pneumo: "+0.2762 [+0.1803, +0.3854]",
  },
];

export const CALIBRATION_TABLE: CalRow[] = [
  {
    sourceVi: "VinDr-CXR majority",
    sourceEn: "VinDr-CXR majority",
    n: "3,000",
    classes: "5",
    auroc: "0.9825",
    brier: "0.0495 → 0.0225",
    nll: "0.2046 → 0.0977",
    ece: "0.1521 → 0.0608 (−60.0%)",
    deltaEceCi: "[−0.0924, −0.0900]",
  },
  {
    sourceVi: "VinDr-CXR union",
    sourceEn: "VinDr-CXR union",
    n: "3,000",
    classes: "5",
    auroc: "0.9685",
    brier: "0.0472 → 0.0258",
    nll: "0.1990 → 0.1062",
    ece: "0.1355 → 0.0493 (−63.6%)",
    deltaEceCi: "[−0.0869, −0.0844]",
  },
  {
    sourceVi: "NIH-CXR14 test",
    sourceEn: "NIH-CXR14 test",
    n: "21,884",
    classes: "14",
    auroc: "0.8276",
    brier: "0.1311 → 0.0497",
    nll: "0.4395 → 0.2083",
    ece: "0.2956 → 0.0921 (−68.8%)",
    deltaEceCi: "[−0.2038, −0.2028]",
  },
  {
    sourceVi: "CheXpert eval (U-Ignore)",
    sourceEn: "CheXpert eval (U-Ignore)",
    n: "20,000",
    classes: "8",
    auroc: "0.8610",
    brier: "0.1249 → 0.1040",
    nll: "0.3974 → 0.3399",
    ece: "0.1424 → 0.0793 (−44.3%)",
    deltaEceCi: "[−0.0670, −0.0590]",
  },
];

export const DEMO_CASES: DemoCaseItem[] = [
  {
    id: "case-a",
    tag: "(a)",
    img: "/demo_samples/01_normal_cxr.png",
    titleVi: "Phim bình thường",
    titleEn: "Normal Chest Radiograph",
    descVi: "Ảnh đối chứng khử định danh cho ca âm tính; hai phế trường sáng, bóng tim trong giới hạn bình thường.",
    descEn: "De-identified negative control sample with clear lung fields and unremarkable cardiac silhouette.",
  },
  {
    id: "case-b",
    tag: "(b)",
    img: "/demo_samples/02_effusion_cardiomegaly.png",
    titleVi: "Tràn dịch & Tim to",
    titleEn: "Effusion & Cardiomegaly",
    descVi: "Ca minh họa tổn thương cấu trúc lớn; dùng làm đầu vào mẫu cho sơ đồ suy luận Giai đoạn 1 ở Fig. 1.",
    descEn: "Representative large-finding sample illustrating macro thoracic pathology; used as Fig. 1 input preview.",
  },
  {
    id: "case-c",
    tag: "(c)",
    img: "/demo_samples/03_active_tuberculosis.png",
    titleVi: "Lao phổi hoạt động",
    titleEn: "Active Tuberculosis Sample",
    descVi: "Minh họa tổn thương nhu mô vùng đỉnh phổi; tách biệt nguồn dữ liệu khỏi mô hình đánh giá đa bệnh viện v5.",
    descEn: "Representative upper-lobe parenchymal sample; source separation is kept distinct from the v5 benchmark.",
  },
  {
    id: "case-d",
    tag: "(d)",
    img: "/demo_samples/04_ood_anomaly_synthetic.png",
    titleVi: "Nhiễu ngoài phân phối (OOD)",
    titleEn: "Synthetic OOD Anomaly",
    descVi: "Mẫu kích hoạt cổng khóa Helmholtz Free-Energy: quyết định REJECT, 0 findings và RAG trả BLOCKED_OOD.",
    descEn: "Triggers the Helmholtz Free-Energy gate: REJECT decision, 0 findings, and RAG returns BLOCKED_OOD.",
  },
];

export const PATHOLOGY_APPENDIX: PathologyItem[] = [
  { code: "CARD", nameEn: "Cardiomegaly", nameVi: "Tim to", icd10: "I51.7", plate: "/pathology-plates/card.webp", tierVi: "Cốt lõi", tierEn: "Core", summaryVi: "Bóng tim giãn rộng so với bề ngang lồng ngực trên phim thẳng PA.", summaryEn: "Enlarged cardiac silhouette relative to thoracic width on a PA view." },
  { code: "EFFU", nameEn: "Pleural Effusion", nameVi: "Tràn dịch màng phổi", icd10: "J90", plate: "/pathology-plates/effu.webp", tierVi: "Cốt lõi", tierEn: "Core", summaryVi: "Dịch tích tụ trong khoang màng phổi làm mờ góc sườn hoành.", summaryEn: "Fluid accumulation in the pleural space blunting the costophrenic angle." },
  { code: "PNTH", nameEn: "Pneumothorax", nameVi: "Tràn khí màng phổi", icd10: "J93.9", plate: "/pathology-plates/pnth.webp", tierVi: "Cốt lõi", tierEn: "Core", summaryVi: "Khí lọt vào khoang màng phổi gây xẹp một phần hoặc toàn bộ phổi.", summaryEn: "Air in the pleural cavity causing partial or complete lung collapse." },
  { code: "ATEL", nameEn: "Atelectasis", nameVi: "Xẹp phổi", icd10: "J98.1", plate: "/pathology-plates/atel.webp", tierVi: "Cốt lõi", tierEn: "Core", summaryVi: "Giảm thể tích một phân thùy hoặc thùy phổi kèm tăng đậm độ.", summaryEn: "Volume loss of a lung segment or lobe with increased opacity." },
  { code: "NODU", nameEn: "Nodule", nameVi: "Nốt mờ phổi", icd10: "R91", plate: "/pathology-plates/nodu.webp", tierVi: "Cốt lõi", tierEn: "Core", summaryVi: "Tổn thương tròn nhỏ khu trú trong nhu mô phổi (≤ 3 cm).", summaryEn: "Small focal rounded parenchymal opacity (typically ≤ 3 cm)." },
  { code: "MASS", nameEn: "Mass", nameVi: "Khối mờ phổi", icd10: "R91", plate: "/pathology-plates/mass.webp", tierVi: "Cốt lõi", tierEn: "Core", summaryVi: "Tổn thương mờ dạng khối có kích thước lớn (> 3 cm).", summaryEn: "Larger focal parenchymal opacity (> 3 cm) requiring workup." },
  { code: "INFI", nameEn: "Infiltration", nameVi: "Thâm nhiễm", icd10: "R91", plate: "/pathology-plates/infi.webp", tierVi: "Phế nang", tierEn: "Airspace", summaryVi: "Đám mờ ranh giới không rõ trong nhu mô; nhãn có độ nhiễu cao trên NIH.", summaryEn: "Ill-defined parenchymal opacity; notoriously noisy label on NIH." },
  { code: "CONS", nameEn: "Consolidation", nameVi: "Đông đặc phổi", icd10: "R91", plate: "/pathology-plates/cons.webp", tierVi: "Phế nang", tierEn: "Airspace", summaryVi: "Phế nang lấp đầy dịch/mủ tạo vùng mờ đồng nhất xóa mạch máu.", summaryEn: "Airspace filling replacing air with fluid/exudate obscuring vessels." },
  { code: "PNEU", nameEn: "Pneumonia", nameVi: "Viêm phổi", icd10: "J18.9", plate: "/pathology-plates/pneu.webp", tierVi: "Phế nang", tierEn: "Airspace", summaryVi: "Viêm nhiễm nhu mô phổi biểu hiện bằng đông đặc hoặc thâm nhiễm khu trú.", summaryEn: "Parenchymal infection presenting as focal or multifocal opacity." },
  { code: "EDEM", nameEn: "Edema", nameVi: "Phù phổi", icd10: "J81", plate: "/pathology-plates/edem.webp", tierVi: "Nghiên cứu", tierEn: "Research", summaryVi: "Ứ dịch kẽ hoặc phế nang hai bên thường liên quan suy tim.", summaryEn: "Bilateral interstitial or alveolar fluid accumulation." },
  { code: "EMPH", nameEn: "Emphysema", nameVi: "Khí phế thũng", icd10: "J43.9", plate: "/pathology-plates/emph.webp", tierVi: "Nghiên cứu", tierEn: "Research", summaryVi: "Phế trường tăng sáng, cơ hoành dẹt do giãn rộng khoang khí.", summaryEn: "Hyperinflated, hyperlucent lung fields with flattened diaphragm." },
  { code: "FIBR", nameEn: "Fibrosis", nameVi: "Xơ phổi", icd10: "J84.1", plate: "/pathology-plates/fibr.webp", tierVi: "Nghiên cứu", tierEn: "Research", summaryVi: "Tổn thương mô kẽ dạng lưới hoặc dải xơ làm biến dạng cấu trúc phổi.", summaryEn: "Reticular or linear interstitial scarring distorting lung architecture." },
  { code: "PLEU", nameEn: "Pleural Thickening", nameVi: "Dày màng phổi", icd10: "J94.1", plate: "/pathology-plates/pleu.webp", tierVi: "Nghiên cứu", tierEn: "Research", summaryVi: "Dải mờ mảnh bám sát thành ngực hoặc đỉnh phổi do sẹo màng phổi.", summaryEn: "Focal or diffuse pleural band thickening along chest wall or apex." },
  { code: "HERN", nameEn: "Hernia", nameVi: "Thoát vị hoành", icd10: "K44.9", plate: "/pathology-plates/hern.webp", tierVi: "Nghiên cứu", tierEn: "Research", summaryVi: "Cấu trúc ổ bụng nhô lên lồng ngực qua khe cơ hoành (nhóm hiếm).", summaryEn: "Abdominal viscera herniating through the diaphragm (rare class)." },
  { code: "TB", nameEn: "Tuberculosis", nameVi: "Lao phổi", icd10: "A16.2", plate: "/pathology-plates/tb.webp", tierVi: "Tách riêng", tierEn: "Separate", summaryVi: "Bệnh truyền nhiễm cần sàng lọc nguồn độc lập để tránh lệch bệnh viện.", summaryEn: "Infectious screening task separated from NIH/CheXpert v5 benchmark." },
  { code: "COVID", nameEn: "COVID-19", nameVi: "COVID-19", icd10: "U07.1", plate: "/pathology-plates/covid.webp", tierVi: "Đã ngừng", tierEn: "Retired", summaryVi: "Đã ngừng huấn luyện chung (Head C) do rủi ro học lối tắt liên nguồn.", summaryEn: "Retired from shared multi-task training due to cross-source shortcuts." },
];

export const MANDATORY_DISCLOSURES: DisclosureItem[] = [
  {
    num: "01",
    titleVi: "Bão hòa biên trên ngưỡng α",
    titleEn: "Upper-Boundary α Saturation",
    bodyVi: "Ngưỡng Global, Cardiomegaly và Pleural Thickening đều chọn biên trên α = 0.90 của lưới [0.20..0.90]; cực trị không ràng buộc trên validation chưa được khảo sát vượt quá 0.90.",
    bodyEn: "Global, Cardiomegaly, and Pleural Thickening selections saturate the α = 0.90 ceiling of the [0.20..0.90] grid; unconstrained validation optima above 0.90 remain unmeasured.",
  },
  {
    num: "02",
    titleVi: "Giới hạn dự đoán rỗng của Nodule",
    titleEn: "Nodule Empty-Prediction Fallback",
    bodyVi: "Lớp Nodule không có ngưỡng nào đạt ràng buộc hộp rỗng ≤ 10% trên validation, nên quay về ngưỡng toàn cục dự phòng α = 0.90 và phát sinh 23.6% (41/174) hộp rỗng trên holdout.",
    bodyEn: "Nodule had no feasible threshold meeting the ≤ 10% validation empty-box rule, falling back to global α = 0.90 and producing 23.6% (41/174) empty holdout predictions.",
  },
  {
    num: "03",
    titleVi: "Độ bất định cỡ mẫu Pneumothorax (n = 16)",
    titleEn: "Small Pneumothorax Sample Size (n = 16)",
    bodyVi: "Pneumothorax hồi phục mạnh từ 0.0494 (NB17) lên 0.2763 (0/16 hộp rỗng ở NB18-B), nhưng chỉ có 16 cặp hộp và vẫn thấp hơn NB16 (0.3428; 95% CI chênh lệch [−0.1253, −0.0088]).",
    bodyEn: "Pneumothorax recovers strongly from 0.0494 (NB17) to 0.2763 (0/16 empty in NB18-B), yet rests on only 16 pairs and stays below NB16 (0.3428; 95% CI delta [−0.1253, −0.0088]).",
  },
  {
    num: "04",
    titleVi: "Tái kiểm tra tập holdout sau phân tích NB17",
    titleEn: "Reused Holdout Exploratory Caveat",
    bodyVi: "Giả thuyết hiệu chuẩn ngưỡng theo từng lớp được đặt ra sau khi kiểm toán lỗi holdout NB17. Dù tham số được khớp độc quyền trên validation và khóa SHA-256 trước khi chạy 1 lần, kết quả NB18 mang tính khám phá và cần tập xác nhận độc lập.",
    bodyEn: "Per-class threshold calibration was motivated by post-hoc NB17 holdout error analysis. Although fitted strictly on validation and SHA-256 locked before a single holdout run, NB18 results remain exploratory pending independent confirmation.",
  },
  {
    num: "05",
    titleVi: "Bản chất semi-supervised box-guided & trạng thái Serving",
    titleEn: "Semi-Supervised Box-Guided Regime & Serving Gate",
    bodyVi: "Nhánh định vị FPN-64 (NB17–NB18, kế thừa khung box-guided từ NB16) sử dụng hộp huấn luyện VinDr-CXR — khác biệt phương pháp luận so với ràng buộc chỉ dùng hộp cho đánh giá ban đầu (Rule 4), không phải WSOL thuần. Triển khai unified_convnext_v5_fpn64 lên serving đang ở mức Conditional GO (chờ adapter v5 và kiểm thử parity).",
    bodyEn: "The FPN-64 localization branch (NB17–NB18, building on NB16 box-guided training) consumes VinDr-CXR training boxes — an explicit departure from the original evaluation-only bounding-box restriction (Rule 4), not pure image-level WSOL. Serving promotion of unified_convnext_v5_fpn64 remains Conditional GO pending adapter and parity verification.",
  },
  {
    num: "06",
    titleVi: "Phạm vi hiệu chuẩn theo từng nguồn dữ liệu",
    titleEn: "Source-Specific Calibration Scope",
    bodyVi: "Cải thiện hiệu chuẩn theo từng nguồn dữ liệu chưa chứng minh khả năng hiệu chuẩn lâm sàng phổ quát hoặc độ tin cậy của các ngưỡng quyết định trong đánh giá tiến cứu (ví dụ: Nodule majority Confirm trên holdout có PPV chỉ 0.3750).",
    bodyEn: "Source-specific calibration gains do not establish universal clinical calibration or prospective operating-point reliability (e.g., majority Nodule Confirm holdout PPV is 0.3750).",
  },
];

export const REFERENCES: ReferenceItem[] = [
  { id: 1, authors: "Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M.", year: "2017", title: "ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases", venue: "CVPR 2017", linkLabel: "arXiv:1705.02315", url: "https://arxiv.org/abs/1705.02315" },
  { id: 2, authors: "Irvin, J., Rajpurkar, P., Ko, M., et al.", year: "2019", title: "CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison", venue: "AAAI 2019", linkLabel: "arXiv:1901.07031", url: "https://arxiv.org/abs/1901.07031" },
  { id: 3, authors: "Nguyen, H. Q., Lam, K., Le, L. T., et al.", year: "2022", title: "VinDr-CXR: An Open Dataset of Chest X-rays with Radiologist's Annotations", venue: "Scientific Data 9(429)", linkLabel: "DOI:10.1038/s41597-022-01498-w", url: "https://doi.org/10.1038/s41597-022-01498-w" },
  { id: 4, authors: "Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S.", year: "2022", title: "A ConvNet for the 2020s (ConvNeXt)", venue: "CVPR 2022", linkLabel: "arXiv:2201.03545", url: "https://arxiv.org/abs/2201.03545" },
  { id: 5, authors: "Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S.", year: "2017", title: "Feature Pyramid Networks for Object Detection", venue: "CVPR 2017", linkLabel: "arXiv:1612.03144", url: "https://arxiv.org/abs/1612.03144" },
  { id: 6, authors: "Liu, W., Wang, X., Owens, J. D., & Li, Y.", year: "2020", title: "Energy-based Out-of-distribution Detection", venue: "NeurIPS 2020", linkLabel: "arXiv:2010.03759", url: "https://arxiv.org/abs/2010.03759" },
  { id: 7, authors: "Chattopadhay, A., Sarkar, A., Howlader, P., & Balasubramanian, V. N.", year: "2018", title: "Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks", venue: "WACV 2018", linkLabel: "arXiv:1710.11063", url: "https://arxiv.org/abs/1710.11063" },
  { id: 8, authors: "DeGrave, A. J., Janizek, J. D., & Lee, S.-I.", year: "2021", title: "AI for Radiographic COVID-19 Detection Selects Shortcuts over Signal", venue: "Nature Machine Intelligence 3", linkLabel: "DOI:10.1038/s42256-021-00338-7", url: "https://doi.org/10.1038/s42256-021-00338-7" },
];

export const PAPER_COPY = {
  vi: {
    title: "LungRay: Chẩn đoán X-quang ngực đa bệnh viện, Định vị FPN-64 có hướng dẫn hộp, Hiệu chuẩn Platt-L2 và Trợ lý RAG an toàn",
    subtitle: "Báo cáo Kỹ thuật & Thực nghiệm Kiểm toán Độc lập (Phase B4–B6 · Milestones 1–3)",
    plainLabel: "Tóm tắt dễ hiểu",
    abstractTitle: "Abstract · Tóm tắt nghiên cứu",
    abstractPlain: "Thay vì đưa ra một điểm số khó tin cậy cho mọi loại bệnh, LungRay kết hợp mô hình AI học từ 239.451 phim X-quang huấn luyện thuộc 3 bộ dữ liệu bệnh viện để khoanh vùng tổn thương nét hơn 4 lần, tự động chỉnh lại xác suất cho trung thực hơn, và khóa chặt cảnh báo khi gặp ảnh lạ hoặc ngoài phạm vi.",
    abstractBody: "Báo cáo này trình bày thiết kế, kiểm toán số học độc lập và các giới hạn thực nghiệm của LungRay v5.0 (checkpoint ConvNeXt-Tiny 512×512 tích hợp đầu định vị Multiscale FPN 64×64). Trên tập VinDr-CXR holdout gồm 759 ảnh dương tính (1.253 cặp ảnh–lớp), hiệu chuẩn ngưỡng không gian theo lớp trên validation (NB18-B) nâng pair-weighted mean Box-IoU từ 0.3318 (NB16, 32×32) lên 0.3945 (+18.9%), macro-6 IoU từ 0.2980 lên 0.3290, và hồi phục Pneumothorax từ 0.0494 (NB17) lên 0.2763 (0/16 hộp rỗng). Hiệu chuẩn phân loại Platt-L2 (λ = 0.05) giữ nguyên AUROC trên cả bốn nguồn (VinDr majority 0.9825, VinDr union 0.9685, NIH-14 0.8276, CheXpert-8 0.8610) đồng thời giảm 15-bin ECE từ 44.3% đến 68.8%. Hệ thống tích hợp kiểm tra OOD Free-Energy, LangGraph Corrective RAG trên 16 hướng dẫn Markdown có phiên bản, lưu trữ PostgreSQL/SQLite với chuỗi kiểm toán HITL SHA-256 v2 và phân quyền RBAC khóa máy chủ.",
    tocTitle: "Mục lục bài báo",
    toc: [
      { id: "abstract", label: "Abstract" },
      { id: "sec-1", label: "1. Giới thiệu & Bối cảnh" },
      { id: "sec-2", label: "2. Dữ liệu & Chống rò rỉ" },
      { id: "sec-3", label: "3. Kiến trúc FPN-64" },
      { id: "sec-4", label: "4. Hiệu chuẩn & An toàn RAG" },
      { id: "sec-5", label: "5. Kết quả NB16–NB18" },
      { id: "sec-6", label: "6. Ca mẫu & 16 Bệnh lý" },
      { id: "sec-7", label: "7. Giới hạn & Tham khảo" },
    ],
    sections: {
      s1Title: "1. Giới thiệu & Vấn đề cốt lõi",
      s1Plain: "Các mô hình X-quang ngực cũ thường mắc 3 lỗi lớn: bị rò rỉ ảnh giữa tập học và tập thi, báo xác suất quá tự tin dù đoán sai, và không chỉ đúng vị trí nốt mờ nhỏ. LungRay được thiết kế lại từ gốc để giải quyết trực diện cả 3 vấn đề đó bằng bằng chứng đo được.",
      s1Bullets: [
        "Gộp đa nguồn theo cơ chế Masked Partial-Label: loại bỏ hoàn toàn nhãn COVIDx (Head C) khỏi huấn luyện chung nhằm ngăn lối tắt theo bệnh viện/máy chụp [8], giữ trọng tâm vào 15 nhãn nhất quán.",
        "Nâng cấp độ phân giải định vị: chuyển từ lưới Grad-CAM/LayerCAM thô (16×16–32×32, NB14/NB15 chỉ đạt ~0.196 IoU) sang đầu Multiscale FPN 64×64 (NB17/NB18) tăng mật độ điểm ảnh gấp 4 lần.",
        "Kiến trúc phục vụ bền vững (Milestones 1–3): lưu trữ chuẩn hóa SQLAlchemy/Alembic, chuỗi ký duyệt bác sĩ HITL SHA-256 v2, phân quyền RBAC khóa máy chủ và 16 hướng dẫn Markdown có phiên bản.",
      ],
      s2Title: "2. Dữ liệu đa bệnh viện & Giao thức chống rò rỉ",
      s2Plain: "Để mô hình không 'học vẹt' một bệnh viện duy nhất, dữ liệu được gộp từ 3 nguồn lớn (Mỹ và Việt Nam) và tách bệnh nhân tuyệt đối giữa tập học và tập thi. Mỗi nhãn bệnh chỉ bị tính lỗi khi bệnh viện gốc thực sự có gán nhãn cho bệnh đó.",
      s3Title: "3. Kiến trúc Giai đoạn 1 — ConvNeXt-Tiny & Multiscale FPN 64×64",
      s3Plain: "Ảnh X-quang 512×512 đi qua 4 tầng trích xuất đặc trưng của ConvNeXt-Tiny (từ chi tiết nhỏ 128×128 tới ngữ cảnh toàn phổi 16×16). Nhánh FPN trộn ngược 4 tầng này lại để tạo bản đồ vị trí tổn thương sắc nét 64×64, giúp bắt tốt nốt nhỏ và dày màng phổi hơn.",
      s4Title: "4. Giai đoạn 2 — Hiệu chuẩn Platt-L2, Khóa OOD & Corrective RAG",
      s4Plain: "Trước khi hiển thị cho bác sĩ, điểm thô của AI được nắn lại bằng Platt-L2 để phản ánh đúng tần suất thực tế. Nếu ảnh đầu vào là nhiễu/lạ (OOD), cổng an toàn tự động ngắt cả báo cáo lẫn trợ lý tra cứu tài liệu y khoa để tránh bịa thông tin.",
      s5Title: "5. Kết quả thực nghiệm & Kiểm toán độc lập Codex CLI (NB16–NB18)",
      s5Plain: "Mọi chỉ số điểm dưới đây đều được kiểm toán số học độc lập bởi Codex CLI trực tiếp từ mảng xác suất gốc (sai số Box-IoU tối đa 5.29e-7, sai số phân loại tối đa 4.98e-7, đạt 6/6 tiêu chí nghiệm thu). Các khoảng tin cậy bootstrap 95% được trích từ artifact NB18 (10.000 lượt, seed = 42).",
      s6Title: "6. Lưới ca mẫu định tính & Phụ lục 16 Bệnh lý",
      s6Plain: "Dưới đây là 4 ca ảnh mẫu khử định danh thật của hệ thống từ bình thường đến nhiễu ngoại lai OOD (không dựng giả heatmap), kèm phụ lục trực quan 16 bệnh lý (mã ICD-10 mang tính minh họa tham khảo, ví dụ J94.1 là fibrothorax hẹp hơn dày màng phổi chung).",
      s7Title: "7. Công bố 6 giới hạn bắt buộc & Tài liệu tham khảo",
      s7Plain: "Một báo cáo khoa học trung thực luôn nói rõ nơi mô hình còn yếu. Sáu giới hạn dưới đây giúp người dùng, giảng viên phản biện và bác sĩ biết chính xác phạm vi an toàn của phiên bản v5.0.",
    },
    buttons: {
      backToPacs: "Trạm PACS",
      printPdf: "In / PDF",
      copyBib: "Copy BibTeX",
      copiedBib: "Đã sao chép",
      expandAppendix: "Mở phụ lục 16 bệnh lý",
      collapseAppendix: "Thu gọn phụ lục 16 bệnh lý",
      zoomHint: "Nhấn để phóng to",
      close: "Đóng",
    },
    captions: {
      fig1: "Fig. 1. Kiến trúc Giai đoạn 1 (UnifiedFPNLocalizationNet, v5): xương sống ConvNeXt-Tiny 4 tầng (128/64/32/16) kết hợp Top-Down FPN xuất bản đồ không gian 64×64 và đầu phân loại 15 lớp, kèm hộp phóng to MaskedBoxDiceFocalLoss với trọng số ưu tiên lớp hiếm.",
      fig2: "Fig. 2. Kiến trúc Giai đoạn 2 (An toàn, Hiệu chuẩn & Kiểm toán): luồng hiệu chuẩn Platt-L2 (λ=0.05) ra ngưỡng kép Triage/Confirm, cổng Helmholtz Free-Energy OOD khóa sang BLOCKED_OOD, Corrective RAG 16 tài liệu Markdown và chuỗi kiểm toán HITL SHA-256 v2.",
      fig3: "Fig. 3. Quỹ đạo hội tụ AUROC đa bệnh viện (NB13→NB17) và so sánh Validation Box-IoU giữa NB16 (32×32) và NB17 (64×64 FPN). Nguồn: eval_results/ (300 DPI).",
      fig4: "Fig. 4. AUROC từng bệnh lý trên NIH-CXR14 (n=21,884) và ma trận khái quát hóa 3 bệnh viện của checkpoint v5 FPN-64. Nguồn: phase_b5_master_summary.json.",
      fig5: "Fig. 5. Hiệu quả giảm 15-bin ECE của Platt-L2 trên 4 nguồn đánh giá (NB18, AUROC giữ nguyên) và giảm gánh nặng cảnh báo giả trên ảnh âm tính (Phase A).",
      fig6: "Fig. 6. Tiến trình định vị từ WSOL thuần (NB14/NB15) đến semi-supervised box-guided FPN-64 & hiệu chuẩn theo lớp NB18-B (0.3945), kèm hồi phục Pneumothorax.",
      fig7: "Fig. 7. Lưới 4 ca mẫu khử định danh thật (a–d) trong thư viện demo LungRay: từ ca bình thường, bệnh lý tim–phổi, lao hoạt động đến nhiễu OOD kích hoạt khóa an toàn.",
    },
  },
  en: {
    title: "LungRay: Multi-Hospital Chest X-Ray Diagnosis, Box-Guided 64×64 FPN Localization, Platt-L2 Calibration, and Fail-Safe Corrective RAG",
    subtitle: "Technical Monograph & Independently Audited Experimental Report (Phase B4–B6 · Milestones 1–3)",
    plainLabel: "Plain-language summary",
    abstractTitle: "Abstract",
    abstractPlain: "Instead of returning a single overconfident score, LungRay learns across 239,451 training radiographs from three cohorts to localize lesions at 4× higher spatial density, recalibrates probabilities so they reflect real frequencies, and locks down outputs when given out-of-distribution inputs.",
    abstractBody: "This technical report presents the architecture, independent numerical audit, and explicit limitations of LungRay v5.0 (ConvNeXt-Tiny 512×512 with a Multiscale 64×64 FPN spatial head). On the fixed VinDr-CXR holdout (759 box-positive images, 1,253 image–class pairs), validation-only constrained per-class threshold calibration (NB18-B) raises pair-weighted mean Box-IoU from 0.3318 (NB16, 32×32) to 0.3945 (+18.9%), six-class macro IoU from 0.2980 to 0.3290, and recovers Pneumothorax from 0.0494 (NB17) to 0.2763 (0/16 empty predictions). Source-specific Platt-L2 calibration (λ = 0.05) preserves AUROC across all four evaluations (VinDr majority 0.9825, VinDr union 0.9685, NIH-14 0.8276, CheXpert-8 0.8610) while reducing 15-bin ECE by 44.3%–68.8%. The platform integrates Helmholtz Free-Energy OOD rejection, LangGraph Corrective RAG over 16 versioned Markdown guidelines, PostgreSQL/SQLite persistence with SHA-256 v2 HITL audit chains, and server-bound RBAC.",
    tocTitle: "Contents",
    toc: [
      { id: "abstract", label: "Abstract" },
      { id: "sec-1", label: "1. Introduction" },
      { id: "sec-2", label: "2. Datasets & Splits" },
      { id: "sec-3", label: "3. FPN-64 Architecture" },
      { id: "sec-4", label: "4. Calibration & RAG Safety" },
      { id: "sec-5", label: "5. NB16–NB18 Results" },
      { id: "sec-6", label: "6. Cases & 16 Pathologies" },
      { id: "sec-7", label: "7. Limitations & References" },
    ],
    sections: {
      s1Title: "1. Introduction & Core Problems",
      s1Plain: "Legacy chest X-ray classifiers commonly suffer from three flaws: patient leakage across splits, overconfident miscalibrated probabilities, and blurry localization of small lesions. LungRay v5.0 directly addresses all three with auditable measurements.",
      s1Bullets: [
        "Unified Masked Partial-Label training: retires COVIDx Head C from shared training to mitigate hospital/scanner shortcut risks [8], consolidating 15 clinically consistent labels.",
        "Higher spatial resolution: progresses from coarse LayerCAM (16×16–32×32, ~0.196 IoU in NB14/NB15) to a Multiscale 64×64 FPN head (NB17/NB18) with 4× spatial cell density.",
        "Durable clinical software (Milestones 1–3): normalized SQLAlchemy/Alembic schema, SHA-256 v2 tamper-evident HITL review chain, server-bound RBAC, and 16 versioned Markdown guidelines.",
      ],
      s2Title: "2. Multi-Hospital Datasets & Zero-Leakage Protocol",
      s2Plain: "To prevent overfitting to a single institution, data are pooled from three major cohorts (US and Vietnam) with strict patient-disjoint splitting on NIH and explicit masked loss so unlabeled conditions are never penalized as negatives.",
      s3Title: "3. Stage 1 Architecture — ConvNeXt-Tiny & Multiscale FPN 64×64",
      s3Plain: "Each 512×512 radiograph passes through four ConvNeXt-Tiny stages (128×128 fine textures down to 16×16 global context). A top-down FPN merges all four scales into a crisp 64×64 spatial lesion map to improve small-lesion capture such as nodules and pleural thickening.",
      s4Title: "4. Stage 2 — Platt-L2 Calibration, OOD Gate & Corrective RAG",
      s4Plain: "Raw logits are calibrated with Platt-L2 before display so probabilities track observed prevalence. Out-of-distribution inputs trigger a hard lockout that blocks both findings and RAG knowledge retrieval to avoid hallucinated clinical claims.",
      s5Title: "5. Experimental Results & Codex CLI Audit (NB16–NB18)",
      s5Plain: "All point metrics below were independently recomputed by Codex CLI directly from raw probability arrays (max Box-IoU error 5.29e-7, max classification error 4.98e-7, passing 6/6 prespecified acceptance criteria). Bootstrap 95% intervals are extracted from the NB18 artifact (10,000 replicates, seed = 42).",
      s6Title: "6. Qualitative Case Grid & 16-Pathology Appendix",
      s6Plain: "Four de-identified demo samples span normal radiography through synthetic OOD rejection (no fabricated heatmaps), followed by a collapsible visual appendix with illustrative ICD-10 mappings (e.g., J94.1 denotes fibrothorax, narrower than generic pleural thickening).",
      s7Title: "7. Six Mandatory Disclosures & References",
      s7Plain: "Credible scientific reporting discloses where a system remains constrained. These six disclosures define the exact validated boundary of LungRay v5.0.",
    },
    buttons: {
      backToPacs: "PACS Viewer",
      printPdf: "Print / PDF",
      copyBib: "Copy BibTeX",
      copiedBib: "Copied",
      expandAppendix: "Expand 16-pathology appendix",
      collapseAppendix: "Collapse 16-pathology appendix",
      zoomHint: "Click to enlarge",
      close: "Close",
    },
    captions: {
      fig1: "Fig. 1. Stage 1 architecture (UnifiedFPNLocalizationNet, v5): 4-stage ConvNeXt-Tiny backbone (128/64/32/16) fused via a top-down FPN into a 64×64 spatial lesion head alongside a 15-class classification head, with an inset showing rare-class weighted MaskedBoxDiceFocalLoss.",
      fig2: "Fig. 2. Stage 2 safety, calibration, and audit pipeline: Platt-L2 calibration (λ=0.05) feeding dual Triage/Confirm cutoffs, Helmholtz Free-Energy OOD gate routing rejects to BLOCKED_OOD, Corrective RAG over 16 Markdown guidelines, and SHA-256 v2 HITL audit chain.",
      fig3: "Fig. 3. Cross-hospital validation AUROC trajectory (NB13→NB17) and validation Box-IoU comparison between NB16 (32×32) and NB17 (64×64 FPN). Source: eval_results/ (300 DPI).",
      fig4: "Fig. 4. Per-class AUROC across all 14 NIH-CXR14 pathologies (n=21,884) and 3-hospital generalization matrix for v5 FPN-64. Source: phase_b5_master_summary.json.",
      fig5: "Fig. 5. Source-specific Platt-L2 15-bin ECE reduction across four evaluations (NB18, AUROC preserved) and normal-image alert burden reduction (Phase A).",
      fig6: "Fig. 6. Localization progression from pure WSOL (NB14/NB15) through semi-supervised box-guided FPN-64 and per-class α calibration (NB18-B: 0.3945), showing Pneumothorax recovery.",
      fig7: "Fig. 7. Four de-identified demo radiographs (a–d): normal control, cardiomegaly/effusion, active TB sample, and synthetic OOD anomaly triggering Fail-Safe lockout.",
    },
  },
} as const;
