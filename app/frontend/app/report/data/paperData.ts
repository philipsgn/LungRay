export interface SplitRow {
  source: string;
  train: string;
  val: string;
  holdout: string;
  policy: string;
}

export interface LocVariantRow {
  id: string;
  label: string;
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
  spatial32: string;
  fpn64Global75: string;
  fpn64Global90: string;
  fpn64PerClass: string;
  selectedAlpha: string;
  emptyPerClass: string;
  fallbackNote?: boolean;
}

export interface CalRow {
  source: string;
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
  title: string;
  desc: string;
}

export interface PathologyItem {
  code: string;
  name: string;
  icd10: string;
  plate: string;
  tier: string;
  summary: string;
}

export interface DisclosureItem {
  num: string;
  title: string;
  body: string;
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

export interface SafetyGateRow {
  tier: string;
  mechanism: string;
  configuration: string;
  measuredOutcome: string;
}

export const SAFETY_GATE_TABLE: SafetyGateRow[] = [
  {
    tier: "Anatomical Gate",
    mechanism: "Dense-UNet Lung Segmentation + Soft Dilation",
    configuration: "256×256 · 6% dilation · 10% outer residual",
    measuredOutcome: "Val Dice 0.9630 · Val IoU 0.9300 (3,014 paired pool)",
  },
  {
    tier: "OOD Lockout",
    mechanism: "Helmholtz Free Energy + Scanline Integrity",
    configuration: "S_E ∈ [5.50, 24.00] · Mean entropy H ≤ 0.6800",
    measuredOutcome: "Routes rejected inputs to BLOCKED_OOD (0 findings, 0 citations)",
  },
  {
    tier: "Dual Cutoffs",
    mechanism: "Platt-L2 Calibration + Triage / Confirm Modes",
    configuration: "λ = 0.05 (per-source, a > 0; AUROC preserved)",
    measuredOutcome: "Normal false alerts: 31.74% → 11.66% (Triage) / 1.80% (Confirm)",
  },
  {
    tier: "Grounded Q&A",
    mechanism: "Hybrid 384D Dense+Lexical Citation Verifier",
    configuration: "16 clinical guideline documents · abstention gate",
    measuredOutcome: "Golden 40 (36 ret.): R@3 1.00, CP 0.90 · Adv. 24 (5 ret.): R@3 0.90, CP 1.00",
  },
];

export const KEY_CONTRIBUTIONS = [
  {
    label: "Multi-Hospital Generalization",
    metric: "239,451",
    detail: "Unified training pool across NIH, CheXpert, and VinDr-CXR with patient-disjoint splits and masked partial-label loss.",
  },
  {
    label: "High-Resolution Localization",
    metric: "0.3945 IoU",
    detail: "Semi-supervised box-guided 64×64 FPN head (+18.9% vs 32×32) recovering Pneumothorax to 0.2763 (0/16 empty).",
  },
  {
    label: "Calibrated Fail-Safe Deployment",
    metric: "−44% to −69%",
    detail: "Source-specific Platt-L2 15-bin ECE reduction (AUROC preserved) paired with Helmholtz OOD lockout and citation grounding.",
  },
];

export const PAPER_META = {
  monographTag: "Research Preprint · Medical Imaging & Computer Vision (cs.CV)",
  statusBadge: "Multi-Hospital Holdout · Seed 42",
  date: "30 December 2026",
  affiliation: "FPT University · Department of Artificial Intelligence · Ho Chi Minh City, Vietnam",
  authors: "Phan Tấn Phát",
  keywords: "Chest Radiography, Multi-Label Classification, Feature Pyramid Network, Weakly/Semi-Supervised Localization, Probability Calibration, Out-of-Distribution Detection, Evidence-Grounded Clinical Retrieval",
  codeUrl: "https://github.com/philipsgn/LungRay",
  liveDemoUrl: "/",
  atlasUrl: "/pipeline-atlas.html",
  bibtex: `@techreport{phan2026lungray,
  title       = {LungRay: Multi-Hospital Chest X-Ray Diagnosis, Box-Guided 64x64 FPN Localization, Source-Specific Platt-L2 Calibration, and Evidence-Grounded Safety Synthesis},
  author      = {Phan, Tan Phat},
  year        = {2026},
  month       = {dec},
  institution = {FPT University},
  note        = {Technical research monograph},
  url         = {https://github.com/philipsgn/LungRay}
}`,
};

export const SPLIT_TABLE: SplitRow[] = [
  {
    source: "NIH ChestX-ray14",
    train: "78,566",
    val: "2,000 (monitor)",
    holdout: "21,884",
    policy: "Patient-disjoint split (zero patient leakage), 14 pathology labels",
  },
  {
    source: "CheXpert-small (Frontal)",
    train: "150,385",
    val: "2,000 (dev monitor)",
    holdout: "20,000",
    policy: "Masked U-Ignore across 8 overlapping labels, frontal radiographs",
  },
  {
    source: "VinDr-CXR (15,000 train)",
    train: "10,500",
    val: "1,500 (381 box+)",
    holdout: "3,000 (759 box+)",
    policy: "Union & Majority (≥2/3 readers), 1,253 annotated image–class box pairs",
  },
];

export const LOC_VARIANTS_TABLE: LocVariantRow[] = [
  {
    id: "spatial32",
    label: "Spatial Head (32×32, Box-Guided)",
    alpha: "0.55 (global)",
    pairWeighted: "0.3318",
    macro6: "0.2980",
    nonCardio: "0.1639",
    hit030: "47.65%",
    hit050: "38.15%",
    empty: "39",
  },
  {
    id: "fpn64_g75",
    label: "Multiscale FPN (64×64, Box-Guided)",
    alpha: "0.75 (global)",
    pairWeighted: "0.3802",
    macro6: "0.2832",
    nonCardio: "0.2048",
    hit030: "53.39%",
    hit050: "42.54%",
    empty: "85",
  },
  {
    id: "fpn64_g90",
    label: "Multiscale FPN (64×64, Expanded Grid)",
    alpha: "0.90 (global)",
    pairWeighted: "0.3903",
    macro6: "0.2699",
    nonCardio: "0.2109",
    hit030: "54.59%",
    hit050: "43.18%",
    empty: "110",
  },
  {
    id: "fpn64_per_class",
    label: "Multiscale FPN (64×64, Per-Class α)",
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
  { pathology: "Atelectasis", n: 34, spatial32: "0.2730", fpn64Global75: "0.2618", fpn64Global90: "0.1883", fpn64PerClass: "0.2773", selectedAlpha: "0.30", emptyPerClass: "2 (5.9%)" },
  { pathology: "Cardiomegaly", n: 440, spatial32: "0.6421", fpn64Global75: "0.7043", fpn64Global90: "0.7217", fpn64PerClass: "0.7217", selectedAlpha: "0.90", emptyPerClass: "6 (1.4%)" },
  { pathology: "Effusion", n: 197, spatial32: "0.3114", fpn64Global75: "0.3219", fpn64Global90: "0.3435", fpn64PerClass: "0.3327", selectedAlpha: "0.85", emptyPerClass: "12 (6.1%)" },
  { pathology: "Nodule", n: 174, spatial32: "0.1317", fpn64Global75: "0.2218", fpn64Global90: "0.2113", fpn64PerClass: "0.2113", selectedAlpha: "0.90*", emptyPerClass: "41 (23.6%)", fallbackNote: true },
  { pathology: "Pleural Thickening", n: 392, spatial32: "0.0872", fpn64Global75: "0.1397", fpn64Global90: "0.1547", fpn64PerClass: "0.1547", selectedAlpha: "0.90", emptyPerClass: "22 (5.6%)" },
  { pathology: "Pneumothorax", n: 16, spatial32: "0.3428", fpn64Global75: "0.0494", fpn64Global90: "0.0000", fpn64PerClass: "0.2763", selectedAlpha: "0.35", emptyPerClass: "0 (0.0%)" },
];

export const BOOTSTRAP_LOC_DELTAS = [
  {
    pair: "FPN-64 Per-Class − Spatial 32×32",
    pairWeighted: "+0.0627 [+0.0543, +0.0711]",
    macro6: "+0.0309 [+0.0143, +0.0468]",
    nonCardio: "+0.0536 [+0.0422, +0.0650]",
    pneumo: "−0.0665 [−0.1253, −0.0088]",
  },
  {
    pair: "FPN-64 Per-Class − FPN-64 (α=0.75)",
    pairWeighted: "+0.0143 [+0.0095, +0.0192]",
    macro6: "+0.0458 [+0.0223, +0.0693]",
    nonCardio: "+0.0127 [+0.0057, +0.0196]",
    pneumo: "+0.2275 [+0.1177, +0.3468]",
  },
  {
    pair: "FPN-64 Per-Class − FPN-64 (α=0.90)",
    pairWeighted: "+0.0042 [+0.0005, +0.0082]",
    macro6: "+0.0590 [+0.0357, +0.0827]",
    nonCardio: "+0.0065 [+0.0008, +0.0125]",
    pneumo: "+0.2762 [+0.1803, +0.3854]",
  },
];

export const CALIBRATION_TABLE: CalRow[] = [
  {
    source: "VinDr-CXR majority",
    n: "3,000",
    classes: "5",
    auroc: "0.9825",
    brier: "0.0495 → 0.0225",
    nll: "0.2046 → 0.0977",
    ece: "0.1521 → 0.0608 (−60.0%)",
    deltaEceCi: "[−0.0924, −0.0900]",
  },
  {
    source: "VinDr-CXR union",
    n: "3,000",
    classes: "5",
    auroc: "0.9685",
    brier: "0.0472 → 0.0258",
    nll: "0.1990 → 0.1062",
    ece: "0.1355 → 0.0493 (−63.6%)",
    deltaEceCi: "[−0.0869, −0.0844]",
  },
  {
    source: "NIH-CXR14 test",
    n: "21,884",
    classes: "14",
    auroc: "0.8276",
    brier: "0.1311 → 0.0497",
    nll: "0.4395 → 0.2083",
    ece: "0.2956 → 0.0921 (−68.8%)",
    deltaEceCi: "[−0.2038, −0.2028]",
  },
  {
    source: "CheXpert eval (U-Ignore)",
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
    title: "Normal Chest Radiograph",
    desc: "De-identified negative control sample with clear lung fields and unremarkable cardiac silhouette.",
  },
  {
    id: "case-b",
    tag: "(b)",
    img: "/demo_samples/02_effusion_cardiomegaly.png",
    title: "Effusion & Cardiomegaly",
    desc: "Representative large-finding sample illustrating macro thoracic pathology; used as the Fig. 1 input preview.",
  },
  {
    id: "case-c",
    tag: "(c)",
    img: "/demo_samples/03_active_tuberculosis.png",
    title: "Active Tuberculosis Sample",
    desc: "Representative upper-lobe parenchymal sample; source separation is kept distinct from the multi-hospital benchmark.",
  },
  {
    id: "case-d",
    tag: "(d)",
    img: "/demo_samples/04_ood_anomaly_synthetic.png",
    title: "Synthetic OOD Anomaly",
    desc: "Triggers the Helmholtz Free-Energy gate: REJECT decision, zero findings, and blocked knowledge retrieval.",
  },
];

export const PATHOLOGY_APPENDIX: PathologyItem[] = [
  { code: "CARD", name: "Cardiomegaly", icd10: "I51.7", plate: "/pathology-plates/card.webp", tier: "Core", summary: "Enlarged cardiac silhouette relative to thoracic width on a PA view." },
  { code: "EFFU", name: "Pleural Effusion", icd10: "J90", plate: "/pathology-plates/effu.webp", tier: "Core", summary: "Fluid accumulation in the pleural space blunting the costophrenic angle." },
  { code: "PNTH", name: "Pneumothorax", icd10: "J93.9", plate: "/pathology-plates/pnth.webp", tier: "Core", summary: "Air in the pleural cavity causing partial or complete lung collapse." },
  { code: "ATEL", name: "Atelectasis", icd10: "J98.1", plate: "/pathology-plates/atel.webp", tier: "Core", summary: "Volume loss of a lung segment or lobe with increased opacity." },
  { code: "NODU", name: "Nodule", icd10: "R91", plate: "/pathology-plates/nodu.webp", tier: "Core", summary: "Small focal rounded parenchymal opacity (typically ≤ 3 cm)." },
  { code: "MASS", name: "Mass", icd10: "R91", plate: "/pathology-plates/mass.webp", tier: "Core", summary: "Larger focal parenchymal opacity (> 3 cm) requiring workup." },
  { code: "INFI", name: "Infiltration", icd10: "R91", plate: "/pathology-plates/infi.webp", tier: "Airspace", summary: "Ill-defined parenchymal opacity; high inter-reader ambiguity on NIH." },
  { code: "CONS", name: "Consolidation", icd10: "R91", plate: "/pathology-plates/cons.webp", tier: "Airspace", summary: "Airspace filling replacing air with fluid or exudate obscuring vessels." },
  { code: "PNEU", name: "Pneumonia", icd10: "J18.9", plate: "/pathology-plates/pneu.webp", tier: "Airspace", summary: "Parenchymal infection presenting as focal or multifocal opacity." },
  { code: "EDEM", name: "Edema", icd10: "J81", plate: "/pathology-plates/edem.webp", tier: "Research", summary: "Bilateral interstitial or alveolar fluid accumulation." },
  { code: "EMPH", name: "Emphysema", icd10: "J43.9", plate: "/pathology-plates/emph.webp", tier: "Research", summary: "Hyperinflated, hyperlucent lung fields with flattened diaphragm." },
  { code: "FIBR", name: "Fibrosis", icd10: "J84.1", plate: "/pathology-plates/fibr.webp", tier: "Research", summary: "Reticular or linear interstitial scarring distorting lung architecture." },
  { code: "PLEU", name: "Pleural Thickening", icd10: "J94.1", plate: "/pathology-plates/pleu.webp", tier: "Research", summary: "Focal or diffuse pleural band thickening along chest wall or apex." },
  { code: "HERN", name: "Hernia", icd10: "K44.9", plate: "/pathology-plates/hern.webp", tier: "Research", summary: "Abdominal viscera herniating through the diaphragm (rare class)." },
  { code: "TB", name: "Tuberculosis", icd10: "A16.2", plate: "/pathology-plates/tb.webp", tier: "Separate", summary: "Infectious screening task separated to avoid institutional confounding." },
  { code: "COVID", name: "COVID-19", icd10: "U07.1", plate: "/pathology-plates/covid.webp", tier: "Retired", summary: "Retired from shared multi-task training due to cross-source shortcut risks." },
];

export const MANDATORY_DISCLOSURES: DisclosureItem[] = [
  {
    num: "01",
    title: "Upper-Boundary α Saturation",
    body: "Global, Cardiomegaly, and Pleural Thickening selections saturate the α = 0.90 ceiling of the [0.20..0.90] grid; unconstrained validation optima above 0.90 remain unmeasured.",
  },
  {
    num: "02",
    title: "Nodule Empty-Prediction Fallback",
    body: "Nodule had no feasible threshold meeting the ≤ 10% validation empty-box rule, falling back to global α = 0.90 and producing 23.6% (41/174) empty holdout predictions.",
  },
  {
    num: "03",
    title: "Small Pneumothorax Sample Size (n = 16)",
    body: "Pneumothorax recovers strongly from 0.0494 (global α = 0.75) to 0.2763 (0/16 empty with per-class α = 0.35), yet rests on only 16 pairs and stays below the 32×32 spatial head (0.3428; 95% CI delta [−0.1253, −0.0088]).",
  },
  {
    num: "04",
    title: "Reused Holdout Exploratory Caveat",
    body: "Per-class threshold calibration was motivated by post-hoc error analysis of the global α = 0.75 holdout. Although parameters were fitted strictly on validation and locked prior to a single holdout run, these calibration results remain exploratory pending confirmation on an independent external cohort.",
  },
  {
    num: "05",
    title: "Semi-Supervised Box-Guided Regime",
    body: "The 64×64 FPN localization branch consumes VinDr-CXR training bounding boxes — an explicit departure from pure image-level weakly supervised object localization (WSOL). Production deployment of the unified 64×64 model remains pending full numerical parity verification.",
  },
  {
    num: "06",
    title: "Source-Specific Calibration Scope",
    body: "Source-specific calibration gains do not establish universal clinical calibration or prospective operating-point reliability (e.g., majority Nodule Confirm holdout PPV is 0.3750).",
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
  title: "LungRay: Multi-Hospital Chest X-Ray Diagnosis, Box-Guided 64×64 FPN Localization, Platt-L2 Calibration, and Evidence-Grounded Safety Synthesis",
  subtitle: "Technical Monograph · Methodology, Multi-Cohort Evaluation & Scientific Limitations",
  plainLabel: "Plain-language summary",
  abstractTitle: "Abstract",
  abstractPlain: "Instead of returning a single overconfident score, LungRay learns across 239,451 training radiographs from three hospital cohorts to localize lesions at 4× higher spatial density, recalibrates probabilities so they reflect observed frequencies, and suppresses findings when presented with out-of-distribution inputs.",
  abstractBody: "This monograph describes the design, quantitative evaluation, and explicit limitations of LungRay, a unified ConvNeXt-Tiny 512×512 chest radiography framework incorporating a Multiscale 64×64 Feature Pyramid Network (FPN) localization head. On the fixed VinDr-CXR holdout (759 box-positive images, 1,253 image–class pairs), validation-only constrained per-class threshold calibration raises pair-weighted mean Box-IoU from 0.3318 (32×32 spatial head) to 0.3945 (+18.9%), six-class macro IoU from 0.2980 to 0.3290, and recovers Pneumothorax from 0.0494 (global α = 0.75) to 0.2763 (0/16 empty predictions). Source-specific Platt-L2 calibration (λ = 0.05) preserves AUROC across all four evaluation cohorts (VinDr majority 0.9825, VinDr union 0.9685, NIH-14 0.8276, CheXpert-8 0.8610) while reducing 15-bin expected calibration error (ECE) by 44.3%–68.8%. Down-stream synthesis combines Helmholtz Free-Energy out-of-distribution rejection, anatomical lung-energy guardrails, and hybrid 384D retrieval over 16 clinical guideline documents with verified citation grounding.",
  tocTitle: "Contents",
  toc: [
    { id: "abstract", label: "Abstract" },
    { id: "sec-1", label: "1. Introduction" },
    { id: "sec-2", label: "2. Datasets & Splits" },
    { id: "sec-3", label: "3. FPN-64 Architecture" },
    { id: "sec-4", label: "4. Calibration & Safety" },
    { id: "sec-5", label: "5. Experimental Results" },
    { id: "sec-6", label: "6. Cases & 16 Pathologies" },
    { id: "sec-7", label: "7. Limitations & References" },
  ],
  sections: {
    s1Title: "1. Introduction & Core Problems",
    s1Plain: "Legacy chest X-ray classifiers commonly suffer from three flaws: patient leakage across splits, overconfident miscalibrated probabilities, and coarse localization of small lesions. LungRay directly addresses all three with reproducible measurements.",
    s1Bullets: [
      "Unified Masked Partial-Label training: retires COVID-19 classification from shared training to mitigate institutional and scanner shortcut risks [8], consolidating 15 clinically consistent labels across three hospital cohorts.",
      "Higher spatial resolution: progresses from coarse weakly supervised activation maps (16×16–32×32) to a Multiscale 64×64 FPN localization head delivering 4× spatial cell density.",
      "Calibrated and safety-gated synthesis: pairs source-specific Platt-L2 calibration, dual Triage/Confirm operating points, Helmholtz Free-Energy out-of-distribution rejection, and evidence-grounded clinical retrieval over 16 reference documents.",
    ],
    s2Title: "2. Multi-Hospital Datasets & Zero-Leakage Protocol",
    s2Plain: "To prevent overfitting to a single institution, data are pooled from three major cohorts (US and Vietnam) with strict patient-disjoint splitting on NIH and masked partial-label loss so unlabeled conditions are never penalized as negatives.",
    s3Title: "3. Stage 1 Architecture — ConvNeXt-Tiny & Multiscale FPN 64×64",
    s3Plain: "Each aspect-preserving letterboxed 512×512 radiograph passes through four ConvNeXt-Tiny stages (128×128 fine textures down to 16×16 global context). A top-down FPN merges all four scales into a crisp 64×64 spatial lesion map to improve small-lesion capture such as nodules and pleural thickening.",
    s4Title: "4. Stage 2 — Platt-L2 Calibration, OOD Gate & Grounded Synthesis",
    s4Plain: "Raw logits are calibrated with Platt-L2 before display so probabilities track observed prevalence. Out-of-distribution inputs trigger a hard lockout that blocks both findings and clinical reference retrieval to prevent unsupported claims.",
    s5Title: "5. Experimental Results & Statistical Verification",
    s5Plain: "All point metrics below are recomputed directly from raw prediction arrays (numerical Box-IoU tolerance ≤ 5.29e-7, classification tolerance ≤ 4.98e-7). Paired image bootstrap 95% confidence intervals use 10,000 replicates (seed = 42).",
    s6Title: "6. Qualitative Case Grid & 16-Pathology Appendix",
    s6Plain: "Four de-identified demo samples span normal radiography through synthetic OOD rejection (without fabricated heatmaps), followed by a collapsible visual appendix with illustrative ICD-10 mappings (e.g., J94.1 denotes fibrothorax, narrower than generic pleural thickening).",
    s7Title: "7. Six Mandatory Disclosures & References",
    s7Plain: "Credible scientific reporting discloses where a system remains constrained. These six disclosures define the exact validated boundary of the current research model.",
  },
  buttons: {
    printPdf: "Print / PDF",
    copyBib: "Copy BibTeX",
    copiedBib: "Copied",
    expandAppendix: "Expand 16-pathology appendix",
    collapseAppendix: "Collapse 16-pathology appendix",
    zoomHint: "Click to enlarge",
    close: "Close",
  },
  captions: {
    fig1: "Fig. 1. Stage 1 architecture: 4-stage ConvNeXt-Tiny backbone (128/64/32/16) fused via a top-down FPN into a 64×64 spatial lesion head alongside a 15-class classification head, with an inset detailing rare-class weighted MaskedBoxDiceFocalLoss.",
    fig2: "Fig. 2. Stage 2 safety, calibration, and synthesis pipeline: Platt-L2 calibration (λ=0.05) feeding dual Triage/Confirm cutoffs, Helmholtz Free-Energy OOD gate routing rejects to BLOCKED_OOD, and hybrid 384D retrieval over 16 clinical guideline documents with citation verification.",
    fig3: "Fig. 3. Cross-hospital validation AUROC trajectory across cumulative training stages and validation Box-IoU comparison between the 32×32 spatial head and 64×64 FPN (300 DPI).",
    fig4: "Fig. 4. Per-class AUROC across all 14 NIH-CXR14 pathologies (n=21,884) and 3-hospital generalization matrix for the unified 64×64 FPN model.",
    fig5: "Fig. 5. Source-specific Platt-L2 15-bin ECE reduction across four evaluation cohorts (AUROC preserved) and normal-image alert burden reduction using dual operating points.",
    fig6: "Fig. 6. Localization progression from pure weakly supervised localization (WSOL) through semi-supervised box-guided 64×64 FPN and per-class α calibration (0.3945), illustrating Pneumothorax recovery.",
    fig7: "Fig. 7. Four de-identified demo radiographs (a–d): normal control, cardiomegaly/effusion, active TB sample, and synthetic OOD anomaly triggering Fail-Safe lockout.",
  },
} as const;
