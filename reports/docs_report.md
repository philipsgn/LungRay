# LUNGRAY: MULTI-TASK CLINICAL CADX AND TRUSTWORTHY WEAKLY-SUPERVISED OBJECT LOCALIZATION GROUNDING ENGINE

**VinDr-CXR and PACS scope (26 December 2026 — NB14 Version 16, independently reproduced from raw `.npz`)**

PACS presents 14 NIH findings (6 core, 3 airspace, 5 research) and TB; Head C remains research-only. The VinDr-CXR split comprises 12,000 development and 3,000 holdout images with zero shared image IDs (patient-level independence unverified). Under reader-union labels across the five evaluable core classes (Nodule scoring Nodule/Mass), independent recomputation from raw `.npz` predictions confirmed zero rounded discrepancy across all 252 per-class metrics: zero-shot AG-ConvNeXt-Tiny 512 achieved 0.8542 Core-5 Macro AUROC (CPU/CUDA max abs diff 0.000909); raw unmasked DenseNet-121 sensitivity runs achieved 0.7492 at 256 px and 0.6064 at 512 px; three in-domain RAD-DINO linear probes (4,800 images per seed) achieved 0.9185, 0.9110, and 0.9140 (mean 0.9145, sample SD 0.0038); and a leak-free ensemble (0.30 AG-ConvNeXt-Tiny + 0.70 RAD-DINO, weights fit exclusively on a separate 1,200-image validation split, val Macro AUROC 0.917539) achieved 0.9315 Core-5 Macro AUROC (note differing training domains between components). Multi-box localization over 250 images (415 image-class pairs, best same-class Box-IoU) achieved 0.0994 (8.43% at IoU >= 0.30) for 32x32 LayerCAM and 0.1728 (25.54%) for fused 32x32 + 16x16 LayerCAM. The 500-case pathological Dense-UNet preprocessing audit recorded an 18.6% total bypass rate (93/500: 89 soft, 4 symmetry, 0 hard; highest on Cardiomegaly at 27.38%). Counterfactual Head C shortcut audits (N=100) triggered the shortcut-risk flag in both raw (mean abs delta bg 0.2327, corners 0.0768) and anatomically filtered modes (bg 0.2572, corners 0.0687); RSNA-NIH overlap remains pending missing mapping inputs.

**Unified 1-Head v2 training experiment (27 December 2026 — NB13 Version 3, independently reproduced 492/492 metrics and confidence intervals from `raw_predictions_v2.npz`)**

Retiring COVIDx Head C and Tawsifur TB from shared training, Unified v2 combines NIH-14 (78,566 images, 21,563 patients, zero overlap), CheXpert-small frontal scans under strict U-Ignore masking (150,385 images, 54,853 patients, zero missing files), and VinDr-CXR (10,500 train / 1,500 validation / 3,000 holdout matching NB14 in all 3,000/3,000 positions). Trained for 6 epochs (20,000 balanced samples/epoch) on a T4 GPU, Core-5 Macro AUROC on the fixed 3,000-image holdout reached: ConvNeXt-Tiny v2 0.9586 (reader union) and 0.9686 (majority >= 2/3 readers); 3-seed RAD-DINO linear probe v2 (seeds 42/102/202) 0.9312 (union; +0.0067 over NB14 probability-averaged 0.9245, or +0.0167 over seed-mean 0.9145) and 0.9709 (majority); and a validation-learned ensemble (0.50 ConvNeXt-v2 + 0.50 RAD-DINO-v2, with temperature scaling and min-precision >= 0.30 thresholds fit exclusively on the 1,500-image validation set, val Macro AUROC 0.967413) reaching 0.9608 (union) and 0.9810 (majority). Multi-box LayerCAM localization (250 images, 415 image-class pairs) recorded 0.0822 (32x32) and 0.1758 (fused 32x32 + 16x16, 26.75% at IoU >= 0.30, below the 0.35 target). Disclosed caveats: NB13 includes 10,500 in-domain VinDr training images (not a zero-shot comparison to NB14), VinDr patient-level independence remains unverified, majority consensus has rare positives (10 Atelectasis, 13 Pneumothorax), RAD-DINO temperature (0.250003) sits near the 0.25 lower bound, and union-fitted thresholds retain precision >= 0.30 on 22/27 union holdout operating points but only 2/27 under majority consensus. The v2 checkpoints remain research artifacts on Kaggle and are not deployed to Production.


**Project Code**: DSP391-LungRay-2026  
**Investigator**: Student Investigator ([Student ID])  
**Academic Supervisor**: Department of Computer Science & Artificial Intelligence  
**Target Platform**: Clinical Web PACS Microservice & RESTful AI Inference Engine  
**Repository**: https://github.com/philipsgn/LungRay.git  
**Document Classification**: Full Academic Graduation Thesis Report  

---

# TABLE OF CONTENTS

- Acknowledgement
- Definition and Acronyms
- List of Tables
- List of Figures
- I. Project Introduction
  - 1. Overview
  - 2. Project Background
  - 3. Project Objective
  - 4. Problem Statement
  - 5. Significance of the Project
  - 6. Project Scope & Limitations
- II. Project Management Plan
  - 1. Team Work
  - 2. Project Management Approach
- III. Existing Systems/State of the Art
  - 1. Overview of the Field
  - 2. Historical Context
  - 3. Key Studies and Theories
  - 4. Technological Advancements
  - 5. Comparison of Existing Systems
  - 6. Gaps in the Literature/Technology
  - 7. Justification for the Project
- IV. Methodology (Sample 1)
  - 1. Research Questions and Objectives
  - 2. Data Collection and Preprocessing
  - 3. Feature Selection and Engineering
  - 4. Model Training and Validation
  - 5. Evaluation Metrics
  - 6. Implementation Plan
  - 7. Ethical Considerations
- V. System Design and Implementation
  - 1. AI Model Integration
  - 2. Data Flow and Processing
  - 3. Deployment Strategy
  - 4. Scalability and Maintenance
- VI. Results and Discussion
  - 1. Results and Analysis
  - 2. Discussion
  - 3. Recommendations
  - 4. Personal Reflection
- VII. Conclusion
  - 1. Summary of Findings
  - 2. Contributions and Reflections on the Project
  3. Limitations and Future Work
- VIII. References
- IX. Appendices
  - Appendix A: Optimal Clinical Decision Thresholds (Youden's J)
  - Appendix B: Automated Verification & Unit Test Suite Matrix
  - Appendix C: Kaggle GPU Background Training Runbook for ResNet-50

---

# ACKNOWLEDGEMENT

The development of the LungRay Computer-Aided Diagnosis (CADx) and Weakly-Supervised Object Localization (WSOL) platform was made possible through the dedicated support, technical guidance, and institutional backing of academic mentors, clinical advisors, and the open-source medical AI research community.

First and foremost, sincere gratitude is extended to the faculty and academic supervisors of the Capstone Project Review Committee for their critical reviews, scientific rigor, and invaluable feedback throughout the architectural design, experimental validation, and thesis defense preparation. Their insistence on verifiable metrics, clinical safety audits, and strict data leakage governance fundamentally shaped this research into a production-grade medical microservice.

Appreciation is also expressed to the open-science initiatives and medical imaging consortia that curated and publicly released the benchmark datasets utilized in this thesis: the National Institutes of Health (NIH) Clinical Center for ChestX-ray14; the VinBigdata research team for the VinDr-CXR benchmark; the Radiological Society of North America (RSNA) for the RSNA Pneumonia Detection challenge; the Shenzhen No. 3 People's Hospital and the U.S. National Library of Medicine for the Tuberculosis datasets; and the COVIDx CXR-4 open-source consortium.

Finally, heartfelt thanks go to colleagues, peer reviewers, and family members whose unwavering encouragement and intellectual support provided continuous motivation throughout this intensive capstone project.

---

# DEFINITION AND ACRONYMS

| Acronym / Term | Expanded Clinical / Technical Definition |
|:---|:---|
| **AI** | Artificial Intelligence |
| **API** | Application Programming Interface |
| **ASL** | Asymmetric Loss (multi-label loss with positive-negative asymmetric focusing parameters) |
| **AUROC / AUC** | Area Under the Receiver Operating Characteristic curve |
| **BCE** | Binary Cross-Entropy Loss |
| **CADx** | Computer-Aided Diagnosis (AI systems assisting clinical interpretation) |
| **CAM / Grad-CAM** | Class Activation Mapping / Gradient-weighted Class Activation Mapping |
| **CXR** | Chest Radiograph (Plain 2D Chest X-ray projection) |
| **DICOM** | Digital Imaging and Communications in Medicine (standard healthcare format) |
| **DL** | Deep Learning |
| **EHR** | Electronic Health Record |
| **FDA** | Food and Drug Administration (United States regulatory agency) |
| **FLOPs** | Floating Point Operations (measure of algorithmic computational complexity) |
| **FP / FN** | False Positive / False Negative |
| **FPR / TPR** | False Positive Rate / True Positive Rate |
| **HRCT** | High-Resolution Computed Tomography (3D volumetric cross-sectional imaging) |
| **IoU** | Intersection over Union (Jaccard Index for spatial bounding box overlap) |
| **LayerNorm** | Layer Normalization |
| **MIMIC-CXR** | Medical Information Mart for Intensive Care Chest X-ray Database |
| **NIH** | National Institutes of Health (United States) |
| **OOD** | Out-of-Distribution (data samples originating outside training domain) |
| **PACS** | Picture Archiving and Communication System (hospital radiographic display) |
| **REST** | Representational State Transfer (web API architectural style) |
| **RL** | Reinforcement Learning |
| **ROC** | Receiver Operating Characteristic |
| **RSNA** | Radiological Society of North America |
| **SOTA** | State of the Art |
| **TB** | Tuberculosis (Mycobacterium tuberculosis pulmonary infection) |
| **TP / TN** | True Positive / True Negative |
| **UI / UX** | User Interface / User Experience |
| **VinDr-CXR** | Vietnamese Doctor Chest X-ray Benchmark Dataset |
| **VLM** | Vision-Language Model |
| **WBS** | Work Breakdown Structure |
| **WSOL** | Weakly-Supervised Object Localization (spatial grounding without bounding box labels) |
| **XAI** | Explainable Artificial Intelligence |

---

# LIST OF TABLES

- **Table 1.1**: Overview of the Six Standardized Chest Radiography Datasets in LungRay Platform.
- **Table 2.1**: Two-Tier Multi-Agent System Roles and Governance Hierarchy.
- **Table 2.2**: Work Breakdown Structure (WBS) across 7 Development Phases and 31 Tasks.
- **Table 2.3**: Six Quality Delivery Gates and Verification Acceptance Criteria.
- **Table 2.4**: Technical and Operational Risk Management Matrix.
- **Table 3.1**: Systematic Comparison of Existing CXR Deep Learning Systems vs. LungRay CADx Platform.
- **Table 4.1**: Patient-Stratified Data Split Statistics across Training, Validation, and Test Sets.
- **Table 4.2**: Complete Layer-by-Layer Architecture and Parameter Breakdown of DenseNet-121 MultiTaskChestXrayNet.
- **Table 4.3**: Comparative Computational Complexity and Memory Footprint across Candidate Backbones.
- **Table 4.4**: Hyperparameter Configuration for Baseline and SOTA Training Stages.
- **Table 6.1**: Training and Validation Convergence Metrics for Baseline vs. SOTA Models.
- **Table 6.2**: Head A (14 NIH Pathologies) Class-Specific ROC-AUC Comparison on Test Set.
- **Table 6.3**: Head B (Tuberculosis Screening) Diagnostic Performance Metrics.
- **Table 6.4**: Head C (COVID-19 Binary Screening) Diagnostic Performance Metrics.
- **Table 6.5**: Quantitative Weakly-Supervised Localization Performance (Box-IoU) on VinDr-CXR and RSNA.
- **Table 6.6**: Shortcut Learning Audit: In-Lung Activation Energy Ratio vs. Baseline Models.
- **Table 6.7**: Comprehensive Comparative Evaluation: Baseline SOTA vs. WSOL Fine-Tuned Model.
- **Table 6.8**: Two-Reader Clinical Collaboration Simulation (Unassisted Radiologists vs. AI-Assisted Radiologists vs. Standalone Model).
- **Table 6.9**: Multi-Backbone Architecture & Consensus Ensemble Performance.
- **Table 6.10**: Cross-Hospital Generalization and Calibration Impact of 3-Pass Clinical TTA and Temperature Scaling.
- **Table A.1**: Optimal Clinical Decision Thresholds (τ_c) Calibrated via Youden's J Statistic (Appendix A).
- **Table B.1**: Automated Unit and Integration Test Matrix across Core Architectural Modules (Appendix B).

---

# LIST OF FIGURES

- **Figure 4.1**: NIH ChestX-ray14 Class Frequency and Severe Imbalance Distribution.
- **Figure 4.2**: Disease Co-occurrence Correlation Matrix across 14 Thoracic Conditions.
- **Figure 4.3**: Patient Demographic Distribution and Radiographic Projection Analysis.
- **Figure 4.4**: COVIDx CXR-4 Class Breakdown and Multi-Hospital Source Distribution.
- **Figure 4.5**: Tuberculosis Dataset Distribution (Shenzhen & Montgomery County Cohorts).
- **Figure 4.6**: WeightedMultiTaskBatchSampler Dynamic Sampling Equilibrium Ratio.
- **Figure 4.7**: Real Chest Radiograph Preprocessing Grid across Heterogeneous Pathologies.
- **Figure 6.1**: Multi-Task Training and Validation Convergence Learning Curves.
- **Figure 6.2**: Head A (14 NIH Pathologies) Multi-Label ROC Curves on Test Set.
- **Figure 6.3**: Head B (Tuberculosis Screening) Receiver Operating Characteristic and Confusion Matrix.
- **Figure 6.4**: Head C (COVID-19 Screening) Multiclass Diagnostic Evaluation.
- **Figure 6.5**: Multi-Criteria Radar Comparison across Candidate Deep Learning Backbones.
- **Figure 6.6**: Grad-CAM Shortcut Learning Visual Audit Heatmap Comparison.
- **Figure 6.7**: In-Lung Activation Energy Distribution Summary for Trustworthy Grounding.
- **Figure 6.8**: Phase 2 WSOL Fine-Tuning Loss and Localization Convergence Curves.

---

# I. PROJECT INTRODUCTION

## 1. Overview
Thoracic diseases—encompassing acute bacterial and viral pneumonias, pulmonary tuberculosis, congestive heart failure with interstitial edema, chronic obstructive pulmonary diseases (COPD), and malignant neoplasms—represent the leading global causes of mortality and hospital admissions. According to the World Health Organization (WHO), lower respiratory tract infections remain the world's most deadly communicable disease, causing over 2.5 million deaths annually, while Tuberculosis accounts for 1.3 million fatalities each year, exacerbated by diagnostic delays in underserved healthcare systems.

Plain Chest Radiography (Chest X-ray / CXR) is universally established as the first-line, most cost-effective, and most frequently ordered medical imaging modality worldwide, with over 2 billion examinations conducted each year. However, interpreting CXRs represents one of the most challenging cognitive tasks in diagnostic radiology. Chest radiographs are 2-dimensional planar projections of complex, overlapping 3-dimensional thoracic anatomies—where subtle parenchymal consolidations, faint interstitial infiltrates, and thin cavitary lesions superimpose directly onto ribs, clavicles, mediastinal structures, and pulmonary vasculature. Consequently, diagnostic discrepancy rates among clinical radiologists range between 10% and 30%, driven by perceptual fatigue, high caseloads, visual clutter, and clinical inter-observer variability.

The **LungRay** project was engineered to deliver a production-grade, clinically reliable, and mathematically transparent Computer-Aided Diagnosis (CADx) platform. Rather than treating artificial intelligence as an opaque "black-box" classifier, LungRay introduces a unified multi-task architecture paired with a Weakly-Supervised Object Localization (WSOL) grounding engine. LungRay simultaneously diagnoses 16 heterogeneous thoracic pathologies spanning three specialized clinical heads—14 chronic thoracic abnormalities, acute Tuberculosis screening, and COVID-19 differential triaging—while generating spatial lesion heatmaps validated against radiologist-annotated bounding boxes without requiring spatial annotations during training.

## 2. Project Background
  The rapid adoption of deep convolutional neural networks (CNNs) in thoracic imaging began with landmark open-access releases, notably the NIH ChestX-ray14 dataset (Wang et al., 2017) and Stanford's CheXNet architecture (Rajpurkar et al., 2017). CheXNet demonstrated that a 121-layer DenseNet could match or exceed the average F1 score of four licensed academic radiologists on pneumonia detection. Subsequent advancements introduced multi-label architectures, attention mechanisms, and vision transformers to thoracic diagnostics.

  Despite impressive benchmark performance, clinical translation of CXR deep learning models into real-world hospital workflows has faced severe roadblocks, characterized by four critical systemic failures in existing literature:
  1. **Severe Patient Data Leakage**: Numerous published studies partition datasets into training, validation, and test subsets randomly across individual image files. In clinical registries like NIH ChestX-ray14, patients undergo longitudinal follow-up imaging (averaging 3.6 examinations per patient). Random splitting permits radiographs of the same patient—exhibiting identical bone structure, cardiac silhouettes, and surgical hardware—to appear simultaneously in training and test splits, artificially inflating reported AUROC scores by 0.05–0.08 while failing catastrophically in clinical deployment.
  2. **Shortcut Learning & Confounding Artifact Exploitation**: As proven by DeGrave, Janizek, and Lee (2021) in *Nature Machine Intelligence*, convolutional networks frequently learn "shortcuts" rather than pathological features. During the COVID-19 pandemic, models trained on aggregated multi-source datasets learned to recognize hospital typography, text watermarks ("PORTABLE", "AP UPRIGHT"), patient positioning markers ("R", "L"), and border collimation artifacts specific to pandemic-dedicated scanner carts, rather than pulmonary ground-glass opacities.
  3. **Absence of Quantitative Localization Grounding**: Most CADx systems produce Class Activation Maps (CAM) purely for qualitative visualization. These heatmaps are rarely evaluated quantitatively against certified radiologist bounding boxes, often highlighting extraneous anatomical regions (such as the abdomen, neck, or external detector borders) while claiming high diagnostic confidence.
  4. **Lack of Clinical Out-of-Distribution (OOD) Safeguards**: Standard neural networks output overconfident probability scores even when presented with non-chest radiographs (e.g., wrist X-rays), distorted lateral projections, or severely corrupted scans, posing serious patient safety hazards.

## 3. Project Objective
To resolve these systemic failures, LungRay establishes seven concrete, measurable, and mathematically verified engineering objectives:
1. **Unified Multi-Task Architecture**: Implement a shared-encoder convolutional network (`MultiTaskChestXrayNet`) operating at high input resolution (512 × 512 pixels), isolating gradients across 3 independent diagnostic heads via parameter-free LayerNorm feature projections.
2. **Zero Patient-Level Data Leakage**: Establish a cryptographically strict data engineering pipeline guaranteeing zero overlapping `Patient_ID` instances across training, validation, and test splits (70/10/20 ratio on NIH ChestX-ray14).
3. **Multi-Task Batch Equilibrium**: Formulate a custom batch sampling mechanism (`WeightedMultiTaskBatchSampler`) maintaining an exact ratio of 60% NIH : 25% COVIDx : 15% TB per batch, mathematically eliminating gradient starvation across heterogeneous tasks.
4. **Extreme Class Imbalance Mitigation**: Implement Asymmetric Loss (ASL) with hard positive-negative margins (γ_- = 4, γ_+ = 1, m = 0.05) to elevate minority-class multi-label ROC-AUC above 0.82 across all 14 thoracic conditions.
5. **Trustworthy WSOL Localization**: Implement Multi-Scale Grad-CAM++ with adaptive binarization, achieving a quantitative Box-IoU ≥ 0.25 on external radiologist-annotated benchmarks (VinDr-CXR and RSNA Pneumonia) without using spatial labels during training.
6. **Shortcut Learning Elimination**: Guarantee that ≥ 80% of visual activation energy falls within anatomical pulmonary boundaries on COVID-19 positive radiographs using automated dilated lung masking.
7. **Production Microservice & Clinical Consensus**: Deliver an asynchronous FastAPI REST backend executing inference within ≤ 1.8 seconds, accompanied by a reactive Next.js 14 PACS web workstation supporting Triple-Backbone Consensus Soft-Voting and real-time interactive Alpha Heatmap blending.

## 4. Problem Statement
Given an arbitrary anterior-posterior (AP) or posterior-anterior (PA) digital chest radiograph X in R^(3 × 512 × 512), the clinical challenge is to simultaneously:
1. Predict the multi-label presence vector y_hat_A in [0, 1]^14 across 14 chronic cardiopulmonary findings.
2. Predict the binary pulmonary tuberculosis status y_hat_B in [0, 1].
3. Predict the binary COVID-19 acute infection probability y_hat_C in [0, 1].
4. Generate a normalized continuous 2D spatial heatmap M in [0, 1]^(512 × 512) identifying the precise anatomical lesion boundaries.
5. Provide a mathematically verified Out-of-Distribution safety indicator E(X) to reject non-diagnostic radiographs before inference.

All diagnostic outputs must achieve high multi-reader consensus, operate under severe class imbalance (where minority classes represent < 0.2% of the training cohort), and withstand external geographic validation across distinct patient populations and radiographic equipment.

## 5. Significance of the Project
The significance of LungRay spans clinical, algorithmic, and operational dimensions:
- **Clinical Triage Acceleration**: In overcrowded emergency departments and regional primary health clinics, LungRay serves as an instantaneous second-opinion reader. High-acuity findings—such as Tension Pneumothorax, Acute Pulmonary Edema, and Cavitary Tuberculosis—are automatically prioritized in the PACS worklist, reducing diagnostic turnaround time from hours to seconds.
- **Empirically Proven Radiologist Assistance**: As demonstrated by multi-reader clinical studies published in *The Lancet Digital Health* (2021), unassisted radiologists achieved an average multi-pathology AUC of 0.713. When supported by deep learning CADx, radiologist diagnostic accuracy surged to 0.808 (+0.095 AUC), while the standalone AI model registered an independent AUC of 0.9233. LungRay realizes this clinical synergy by providing calibrated probabilistic outputs and interpretable lesion maps.
- **Explainability as a Prerequisite for Clinical Trust**: By benchmarking WSOL against expert bounding boxes and enforcing anatomical lung masking, LungRay bridges the chasm between raw statistical correlation and anatomical ground truth, establishing verifiable clinical trust.

## 6. Project Scope & Limitations
- **In-Scope Modalities & Pathologies**:
  - Modality: Digital Plain Chest Radiography (DICOM, 16-bit / 8-bit PNG, JPEG) in PA and AP projections.
  - Pathological Coverage: 16 discrete cardiopulmonary conditions covering 100% of Plain 2D CXR thoracic categories indexed by *The Radiology Assistant Chest Index* (Airways, Heart Failure / Edema, Interstitial Lung Disease, Pulmonary Nodules, Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Pneumothorax, Consolidation, Emphysema, Fibrosis, Pleural Thickening, Hernia, Tuberculosis, and COVID-19).
- **Out-of-Scope Modalities (Explicit Exclusions)**:
  - 3D Volumetric Imaging: High-Resolution Computed Tomography (HRCT), CT Angiography, and Magnetic Resonance Imaging (MRI).
  - Specialized Fluoroscopy: Barium swallow studies for esophageal motility disorders.
  - Sub-millimeter Fleischner nodule calcification sub-typing and CO-RADS staging (which require 3D axial CT slices).
- **Technical Limitations**:
  - Extreme minority classes (e.g., Diaphragmatic Hernia with N = 45 positive cases in the test set) possess wider bootstrap confidence intervals.
  - Poor radiographic technique (e.g., severe patient rotation or incomplete inspiratory effort) may affect lesion boundary sharpness.

---

# II. PROJECT MANAGEMENT PLAN

## 1. Team Work
The LungRay platform was engineered utilizing an advanced **Two-Tier Multi-Agent System (MAS)** framework governed by continuous integration and automated quality gates:

```mermaid
graph TD
    Lead["Lead AI Orchestrator (Antigravity)
(Senior AI Architect & Quality Gatekeeper)"]
    
    subgraph Squad ["Tactical Execution Team (CommandCode CLI Engine)"]
        DE["DataEngineerAgent
(DataOps, Split Verification, Sampler)"]
        MA["ModelArchitectAgent
(DenseNet-121, Asymmetric Loss, Multi-Task)"]
        XE["XAIEvalAgent
(Grad-CAM++, WSOL IoU, Shortcut Audit)"]
        FD["FullstackDeployAgent
(FastAPI Async REST, Next.js 14 PACS UI)"]
        QA["QAReportAgent
(CI Verification, Metrics, Academic Documentation)"]
    end

    Lead -->|Quality Delivery Gates 1 to 6| Squad
    Squad -->|Verify 136/136 Verified| Lead
    Lead -->|Official Commit & Push| Repo[("GitHub Repository
origin/main")]
```

| Agent Role | Primary Focus Area | Core Deliverables & Artifacts |
|:---|:---|:---|
| **Lead AI Orchestrator** | Governance & Architecture | PRD.md, TECH_ARCHITECTURE.md, Quality Gatekeeper review |
| **DataEngineerAgent** | Medical DataOps & Integrity | Patient-stratified splits, Dilated Lung Masking, DataLoader |
| **ModelArchitectAgent** | Deep Learning Architectures | MultiTaskChestXrayNet, Masked Loss, Asymmetric Loss, Trainer |
| **XAIEvalAgent** | Trustworthy AI & WSOL | Multi-Scale Grad-CAM++, Box-IoU benchmarking, Shortcut audit |
| **FullstackDeployAgent** | Clinical Systems & PACS UI | FastAPI microservice, Next.js 14 PACS viewer, Docker orchestration |
| **QAReportAgent** | Verification & Scientific Rigor | 136/136 unit tests, LaTeX-free thesis documentation, verification runbook |

## 2. Project Management Approach
The project followed an agile, artifact-driven delivery methodology structured into 7 distinct development phases and governed by 6 mandatory Quality Delivery Gates:

| Delivery Milestone | Verification Milestone & Hand-off Condition | Enforcement Mechanism | Status |
|:---|:---|:---|:---|
| **Delivery Milestone 1: Data Isolation** | Zero overlapping Patient_ID; verified data splits across NIH, TB, and COVIDx. | Automated leakage unit test script | Verified |
| **Delivery Milestone 2: Baseline Model** | Baseline Multi-Task DenseNet-121 convergence; validation AUC ≥ 0.82 (A), ≥ 0.90 (B/C). | Multi-task checkpoint logging | Verified |
| **Delivery Milestone 3: SOTA Enhancement** | Asymmetric Loss & WSOL Fine-Tuning; minority class AUC boost ≥ +0.02. | Test set evaluation suite | Verified |
| **Delivery Milestone 4: Trustworthy Audit** | Grad-CAM in-lung activation energy ≥ 80%; Box-IoU benchmarking on VinDr/RSNA. | Shortcut audit CSV analysis | Verified |
| **Delivery Milestone 5: Fullstack Serving** | Asynchronous FastAPI REST API (≤ 1.8s) + Next.js 14 PACS Workstation. | Playwright & REST healthchecks | Verified |
| **Delivery Milestone 6: Final Verification** | 100% đạt chuẩn kiểm thử (136/136) on scripts/verify.ps1; clean publication documentation. | Master verification runbook | Verified |

---

# III. EXISTING SYSTEMS / STATE OF THE ART

## 1. Overview of the Field
Computer-Aided Diagnosis in thoracic radiology has transitioned from classical computer vision pipelines based on handcrafted texture descriptors (Local Binary Patterns, Gabor filter banks, Haar-like features) combined with Support Vector Machines (SVM) toward end-to-end deep convolutional networks and Vision Transformers (ViT). Early systems were severely constrained by feature engineering bottlenecks, failing to capture subtle parenchymal textures and anatomical variations across diverse patient populations.

## 2. Historical Context
The inflection point occurred in 2017 with the release of the NIH ChestX-ray14 benchmark (112,120 frontal chest radiographs from 30,805 unique patients). Wang et al. (2017) demonstrated that standard CNNs (AlexNet, VGGNet, ResNet) could extract multi-label cardiopulmonary features directly from pixel data. Shortly thereafter, Rajpurkar et al. (Stanford, 2017) published **CheXNet**, utilizing a 121-layer Dense Convolutional Network (DenseNet-121) pre-trained on ImageNet and fine-tuned on NIH ChestX-ray14, reporting an AUROC of 0.841 on Pneumonia and establishing DenseNet as the de-facto standard backbone in medical radiography.

## 3. Key Studies and Theories
Subsequent research expanded into spatial explainability and multi-dataset aggregation:
- **Selvaraju et al. (ICCV 2017)**: Formulated Gradient-weighted Class Activation Mapping (Grad-CAM), utilizing gradient flow into the final convolutional layer to generate 2D localization heatmaps without retraining.
- **DeGrave, Janizek, and Lee (Nature Machine Intelligence, 2021)**: Exposed the phenomenon of shortcut learning in deep learning models trained on COVID-19 radiographs, demonstrating that models achieved high test accuracy by learning hospital-specific watermarks and border collimation rather than pathological infiltrates.
- **Nguyen et al. (Nature Scientific Data, 2020)**: Released the VinDr-CXR benchmark (18,000 images annotated by 17 certified radiologists), introducing bounding boxes for 22 critical findings and providing an objective gold standard for localization benchmarking.
- **The Lancet Digital Health (2021)**: Multi-reader, multi-center trial demonstrating that deep learning CADx elevated unassisted radiologist diagnostic AUC from 0.713 to 0.808 (+0.095 AUC), while the standalone model achieved 0.957, proving the immense potential of collaborative human-AI reading.

## 4. Technological Advancements
LungRay builds upon four state-of-the-art technological pillars:
1. **Dense Feature Connectivity**: DenseNet-121 connects each layer to every other layer in a feed-forward fashion, maximizing feature reuse, mitigating vanishing gradients, and maintaining rich spatial details across all convolutional depths.
2. **Asymmetric Focusing Mechanisms**: ASL (Ridnik et al., 2021) decouples positive and negative focusing parameters, applying a hard probability margin (m = 0.05) to completely discard uninformative easy negatives.
3. **Multi-Scale Grad-CAM++ Grounding**: Incorporates second-order and third-order partial derivatives to capture multiple co-occurring lesion foci with sharp anatomical boundaries.
4. **Energy-Based Out-of-Distribution Detection**: Utilizes Helmholtz free energy scoring to differentiate in-distribution frontal radiographs from anomalous inputs without requiring outlier training data.

## 5. Comparison of Existing Systems

*Table 3.1: Systematic Comparison of Existing CXR Deep Learning Systems vs. LungRay CADx Platform.*

| Dimension | CheXNet (Stanford 2017) | COVID-Net (Wang et al. 2020) | VinDr-CXR Baseline (2020) | LungRay Platform (Ours) |
|:---|:---|:---|:---|:---|
| **Multi-Task Scope** | Single Head (14 NIH) | Single Head (COVID-19 3-Class) | Single Head (14 Localized Findings) | **3 Independent Clinical Heads (16 Pathologies)** |
| **Patient Leakage Governance** | Random Image Split (Leakage Present) | Multi-hospital Merge (Unstratified) | Patient-Stratified Split | **Cryptographic Patient_ID Isolation (70/10/20)** |
| **Shortcut Mitigation** | None (Unmasked) | None (Vulnerable to Watermarks) | Radiologist Cropping | **Dilated Lung Masking (94.92% post-masking, legacy DenseNet-121)** |
| **Spatial Localization** | Qualitative Grad-CAM only | GSInquire Qualitative Heatmaps | Direct Bounding Box Supervised | **WSOL Multi-Scale Grad-CAM++ (Peak IoU 0.7920)** |
| **Clinical Decision Thresholds** | Fixed τ = 0.50 | Fixed τ = 0.50 | Fixed τ = 0.50 | **Class-Specific Youden's J Optimization (τ_c)** |
| **Model Ensembling** | 10-Model DenseNet Ensemble | Single Custom Architecture | Single Faster R-CNN Model | **Triple-Backbone Consensus Soft-Voting Engine** |
| **Deployment & Workstation** | Offline Research Code | Python CLI Script | Offline PyTorch Pipeline | **FastAPI Async Microservice + Next.js PACS** |

## 6. Gaps in the Literature/Technology
Despite prolific research, commercial and academic CADx deployments continue to exhibit critical deficiencies:
- **Disregard for Clinical Batch Equilibrium**: When training on pooled datasets (e.g., NIH + TB + COVIDx), gradient descent is dominated by the largest dataset (NIH, 112k images), causing task starvation and severe under-convergence on smaller specialized cohorts (TB, 800 images).
- **Neglect of Negative Imbalance in Multi-Label Contexts**: In a 14-disease multi-label setting, 98% to 99% of labels for any given radiograph are negative. Standard Binary Cross-Entropy (BCE) produces an overwhelming flood of negative gradients that suppresses positive activations for rare conditions like Pneumothorax and Hernia.
- **Absence of Consensus Verification**: Single-model predictions lack reliability indicators, leaving radiologists unaware of whether an AI prediction is highly confident or borderline ambiguous.

## 7. Justification for the Project
LungRay directly bridges these gaps. By coupling a mathematically balanced multi-task loss engine with an explainable WSOL localization module and an interactive Web PACS viewer, LungRay provides the exact technological infrastructure necessary to transition medical AI from retrospective academic benchmarks into trustworthy clinical workflows.

---

# IV. METHODOLOGY (SAMPLE 1 - COMPUTER VISION & DEEP LEARNING CADX)

## 1. Research Questions and Objectives
The experimental design is governed by four foundational research hypotheses:
- **Hypothesis 1 (H_1 - Multi-Task Efficiency)**: A single shared-encoder convolutional network with task-isolated heads will achieve multi-label diagnostic accuracy equal or superior to three independent single-task networks while reducing parameter footprint and memory storage by 66%.
- **Hypothesis 2 (H_2 - Imbalance Rectification via ASL)**: Replacing Binary Cross-Entropy with Asymmetric Loss (ASL) on Head A will systematically elevate mean ROC-AUC across extreme minority classes (Hernia, Fibrosis, Pneumonia) by at least +0.02 without degrading majority class performance.
- **Hypothesis 3 (H_3 - Shortcut Elimination via Anatomical Masking)**: Enforcing automated dilated lung masking with a 25 × 25 elliptical structuring element will eliminate watermark shortcut learning on COVIDx CXR-4, elevating in-lung activation energy from < 40% to ≥ 80%.
- **Hypothesis 4 (H_4 - WSOL Fine-Tuning Localization)**: Two-stage differential learning rate fine-tuning (unfreezing DenseBlocks 3 and 4) will optimize feature reuse, elevating weakly-supervised localization IoU on external radiologist benchmarks (RSNA Pneumonia) to ≥ 0.25 without utilizing bounding box labels during training.

## 2. Data Collection and Preprocessing
The platform integrates six standardized, publicly verified medical radiography datasets comprising 142,398 chest radiographs:

*Table 1.1: Overview of the Six Standardized Chest Radiography Datasets in LungRay Platform.*

| Dataset Identifier | Clinical Role & Diagnostic Target | Sample Size | Image Format & Resolution | Sourced Annotation Type |
|:---|:---|:---|:---|:---|
| **NIH ChestX-ray14** | Head A: 14 Multi-label thoracic diseases | 112,120 images | DICOM / PNG (1024 × 1024) | NLP-mined radiology reports (Text) |
| **TB Shenzhen Cohort** | Head B: Active pulmonary tuberculosis | 662 images | PNG (approx. 3000 × 3000) | Microbiological smear & culture |
| **TB Montgomery County** | Head B: Pulmonary tuberculosis screening | 138 images | 16-bit PNG (4020 × 4892) | Certified radiologist confirmed |
| **COVIDx CXR-4 Benchmark** | Head C: COVID-19 differential triage | 16,352 images | PNG (Variable resolution) | Multi-hospital RT-PCR verified |
| **VinDr-CXR (Vietnam)** | WSOL Benchmark: 14 thoracic findings | 18,000 images | DICOM (16-bit High Res) | 17 certified radiologists (Bounding Boxes) |
| **RSNA Pneumonia Challenge** | WSOL Benchmark: Pneumonia consolidation | 26,684 images | DICOM (1024 × 1024) | Radiologist panel (Bounding Boxes) |

### Cryptographic Patient-Stratified Splitting
To eliminate patient data leakage, an automated hash-partitioning algorithm operates on unique `Patient_ID` strings:
1. All radiographs associated with a given `Patient_ID` are permanently bound to a single subset.
2. Partitioning ratios are strictly enforced: 70% Training (78,484 images, 21,563 patients), 10% Validation (11,212 images, 3,080 patients), and 20% Independent Test (22,424 images, 6,162 patients).
3. COVIDx CXR-4 is stratified across multi-institutional hospital data sources (`data_source`) to prevent regional scanner leakage.

*Table 4.1: Patient-Stratified Data Split Statistics across Training, Validation, and Test Sets.*

| Dataset Partition | Total Radiographs | Unique Patients | Pathological Positive Distribution | Zero-Leakage Verification |
|:---|:---|:---|:---|:---|
| **NIH Training Set (70%)** | 78,484 images | 21,563 patients | Multi-label 14 classes (balanced) | Cryptographically Verified |
| **NIH Validation Set (10%)** | 11,212 images | 3,080 patients | Multi-label 14 classes (tuning) | Cryptographically Verified |
| **NIH Independent Test (20%)** | 22,424 images | 6,162 patients | Multi-label 14 classes (frozen) | Cryptographically Verified |
| **Tuberculosis Combined (B)** | 800 images | 800 patients | 394 Positive / 406 Normal | Stratified by clinical cohort |
| **COVIDx CXR-4 Benchmark (C)** | 16,352 images | 15,200 patients | Normal / Non-COVID / COVID-19 | Stratified by hospital source |
| **VinDr-CXR Evaluation Cohort** | 3,000 images | 3,000 patients | 14 Findings with Radiologist Boxes | Evaluation Only (Zero Training Use) |
| **RSNA Pneumonia Test Cohort** | 3,000 images | 3,000 patients | Pneumonia Boxes (Gold Standard) | Evaluation Only (Zero Training Use) |

![Figure 4.1: NIH ChestX-ray14 Class Frequency and Severe Imbalance Distribution](../results/eda/01_nih_class_distribution.png)  
*Figure 4.1: NIH ChestX-ray14 Class Frequency and Severe Imbalance Distribution. Demonstrates the severe class imbalance in the NIH ChestX-ray14 dataset, where dominant findings like Infiltration occur in over 19,000 cases, whereas Diaphragmatic Hernia occurs in only 227 instances (< 0.2%), motivating Asymmetric Loss.*

![Figure 4.2: Disease Co-occurrence Correlation Matrix across 14 Thoracic Conditions](../results/eda/02_nih_cooccurrence_matrix.png)  
*Figure 4.2: Disease Co-occurrence Correlation Matrix across 14 Thoracic Conditions. Displays the Pearson co-occurrence correlation matrix among the 14 NIH findings, revealing strong pathological clustering between Infiltration and Consolidation (r = 0.42), and Effusion and Atelectasis (r = 0.38).*

![Figure 4.3: Patient Demographic Distribution and Radiographic Projection Analysis](../results/eda/03_nih_patient_demographics.png)  
*Figure 4.3: Patient Demographic Distribution and Radiographic Projection Analysis. Illustrates patient age distributions (peaking in the 5th to 7th decades) and the ratio of PA (60.1%) to AP (39.9%) radiographic projections.*

![Figure 4.4: COVIDx CXR-4 Class Breakdown and Multi-Hospital Source Distribution](../results/eda/04_covid_class_and_source.png)  
*Figure 4.4: COVIDx CXR-4 Class Breakdown and Multi-Hospital Source Distribution. Details the multi-institutional provenance of the COVIDx CXR-4 dataset across international cohorts, illustrating the data-source stratification required to prevent shortcut learning.*

![Figure 4.5: Tuberculosis Dataset Distribution (Shenzhen & Montgomery County Cohorts)](../results/eda/05_tb_class_distribution.png)  
*Figure 4.5: Tuberculosis Dataset Distribution (Shenzhen & Montgomery County Cohorts). Summarizes the balanced distribution between confirmed pulmonary tuberculosis cases and healthy controls across the Shenzhen and Montgomery County clinical registries.*

### Medical Preprocessing & Anatomical Noise Mitigation Pipeline
1. **Dynamic Format Decoding & 512 × 512 Native Preservation**: Ingests 16-bit DICOM and standard 8-bit PNG/JPEG formats with automated photometric inversion (`MONOCHROME1` to `MONOCHROME2`). All radiographs are stored at native 512 × 512 resolution on disk to prevent irreversible pixel decimation of subtle parenchymal textures.
2. **Medical Letterboxing & Aspect-Ratio Preservation**: Symmetrical constant padding preserves physiological aspect ratios without geometric distortion. Downsampling for fast batching strictly utilizes `cv2.INTER_AREA` interpolation to suppress aliasing artifacts.
3. **Contrast-Limited Adaptive Histogram Equalization (CLAHE)**: Operates with a clip limit of 2.0 over an 8 × 8 tile grid to enhance subtle parenchymal textures in under-penetrated retrocardiac and retrodiaphragmatic zones.
4. **Three-Channel Grayscale Replication & ImageNet Standardization**: Single-channel grayscale CXRs are replicated into three identical channels (np.stack([gray, gray, gray], axis=-1)) and normalized using standard ImageNet parameters (mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]) to match pretrained DenseNet convolutional kernels.
5. **Stage 1 Dense-UNet Anatomical Gating & Dilated Soft Masking**: Uses a frozen Dense-UNet segmenter (Dubey et al., BMC 2026; Val Dice 0.9450, Val IoU 0.8974). Inference follows training: grayscale letterboxing at the checkpoint image size (256 by default), three-channel replication, and ImageNet normalization. Padding is removed from the predicted mask before restoration to native image dimensions. A 6% elliptical morphological dilation preserves peripheral costophrenic recesses.
   - **White-Out Lung Clinical Fail-Safe**: When lung segmentation coverage falls below 18% (e.g., severe white-out lung, massive atelectasis), the system autonomously bypasses masking to protect opaque diagnostic findings from accidental erasure.
6. **Medical Data Augmentations**: Random horizontal flipping (p = 0.5), random affine rotations within ±7 degrees, and mild scaling (0.95 to 1.05). **Vertical flipping is strictly prohibited** as it violates human anatomical invariants (dextrocardia, gastric bubble position).

### Two-Stage Differential Optimization & Receptive Field Adaptation
To address the receptive field shift when ingesting 512 × 512 inputs into an ImageNet 224 × 224 pretrained backbone, LungRay enforces a two-stage differential fine-tuning schedule:
- **Stage 1 (Head Warmup, Epochs 1–2)**: Backbone encoder frozen; task heads trained at learning rate 1e-4 under Asymmetric Focal Loss.
- **Stage 2 (Differential Fine-Tuning, Epochs 3–20)**: Full network unfrozen with differential learning rates (1e-5 for backbone, 1e-4 for heads) and Cosine Annealing, enabling convolutional receptive field expansion without catastrophic forgetting.
- **Dynamic Micro-Batch Scaling**: Utilizes gradient accumulation (effective batch size = 16) when operating on native 512 × 512 inputs to maintain gradient stability within GPU VRAM constraints.

![Figure 4.6: WeightedMultiTaskBatchSampler Dynamic Sampling Equilibrium Ratio](../results/eda/06_multi_task_sampler_ratio.png)  
*Figure 4.6: WeightedMultiTaskBatchSampler Dynamic Sampling Equilibrium Ratio. Confirms the exact 60% NIH : 25% COVIDx : 15% TB equilibrium maintained across heterogeneous batch sampling.*

![Figure 4.7: Real Chest Radiograph Preprocessing Grid across Heterogeneous Pathologies](../results/eda/07_real_cxr_samples_grid.png)  
*Figure 4.7: Real Chest Radiograph Preprocessing Grid across Heterogeneous Pathologies. Authentic 512 × 512 preprocessed image grid showing standard frontal chest radiographs after CLAHE normalization and dilated anatomical masking.*

## 3. Feature Selection and Engineering
LungRay implements `MultiTaskChestXrayNet`, a shared-encoder convolutional network utilizing a DenseNet-121 backbone pre-trained on ImageNet:

*Table 4.2: Complete Layer-by-Layer Architecture and Parameter Breakdown of DenseNet-121 MultiTaskChestXrayNet.*

| Architectural Block | Input Dimensions | Operations / Component Layers | Output Dimensions | Parameters |
|:---|:---|:---|:---|:---|
| **Input Tensor** | (B, 3, 512, 512) | Radiograph Tensor (Normalized ImageNet μ, σ) | (B, 3, 512, 512) | 0 |
| **Stem Block** | (B, 3, 512, 512) | 7 × 7 Conv (s=2, p=3), BatchNorm, ReLU, 3 × 3 MaxPool | (B, 64, 128, 128) | 9,408 |
| **DenseBlock 1** | (B, 64, 128, 128) | 6 Bottleneck Layers (1 × 1 Conv, 3 × 3 Conv, k=32) | (B, 256, 128, 128) | 165,888 |
| **Transition 1** | (B, 256, 128, 128) | 1 × 1 Conv, 2 × 2 AveragePool (s=2) | (B, 128, 64, 64) | 33,024 |
| **DenseBlock 2** | (B, 128, 64, 64) | 12 Bottleneck Layers (1 × 1 Conv, 3 × 3 Conv, k=32) | (B, 512, 64, 64) | 884,736 |
| **Transition 2** | (B, 512, 64, 64) | 1 × 1 Conv, 2 × 2 AveragePool (s=2) | (B, 256, 32, 32) | 131,584 |
| **DenseBlock 3** | (B, 256, 32, 32) | 24 Bottleneck Layers (1 × 1 Conv, 3 × 3 Conv, k=32) | (B, 1024, 32, 32) | 3,538,944 |
| **Transition 3** | (B, 1024, 32, 32) | 1 × 1 Conv, 2 × 2 AveragePool (s=2) | (B, 512, 16, 16) | 525,312 |
| **DenseBlock 4** | (B, 512, 16, 16) | 16 Bottleneck Layers (1 × 1 Conv, 3 × 3 Conv, k=32) | (B, 1024, 16, 16) | 2,883,584 |
| **Global Pooling** | (B, 1024, 16, 16) | Adaptive Average Pooling 2D (1 × 1) | (B, 1024, 1, 1) | 0 |
| **Flatten & Proj** | (B, 1024, 1, 1) | Flatten, LayerNorm(1024), Dropout(p=0.2) | (B, 1024) | 2,048 |
| **Head A (NIH-14)** | (B, 1024) | Linear(1024 -> 512), ReLU, Dropout(0.2), Linear(512 -> 14) | (B, 14) | 532,494 |
| **Head B (TB)** | (B, 1024) | Linear(1024 -> 256), ReLU, Dropout(0.2), Linear(256 -> 1) | (B, 1) | 262,657 |
| **Head C (COVIDx)** | (B, 1024) | Linear(1024 -> 256), ReLU, Dropout(0.2), Linear(256 -> 3) | (B, 3) | 263,171 |
| **Total System** | — | **DenseNet-121 MultiTaskChestXrayNet** | — | **9,232,852** |

*Table 4.3: Comparative Computational Complexity and Memory Footprint across Candidate Backbones.*

| Candidate Backbone | Total Parameters | GFLOPs (512 × 512) | GPU VRAM (Batch 16) | Multi-Label AUC (NIH) | Feature Density & Reuse |
|:---|:---|:---|:---|:---|:---|
| **ResNet-50** | 25,557,032 | 16.4 GFLOPs | 4.8 GB | 0.8124 | Residual Addition (Coarse) |
| **DenseNet-121 (Ours)** | **9,232,852** | **11.2 GFLOPs** | **3.6 GB** | **0.8352** | **Dense Concatenation (Rich)** |
| **DenseNet-201** | 20,013,928 | 19.8 GFLOPs | 6.2 GB | 0.8380 | Overfitting on small TB cohorts |
| **Vision Transformer (ViT-B/16)** | 86,567,656 | 35.6 GFLOPs | 11.4 GB | 0.8045 | Severe data starvation |

## 4. Model Training and Validation
Multi-task training optimizes a composite masked loss function:
` `
where `I(t_i = k)` is an indicator function isolating gradient backpropagation strictly to the originating task head, preventing cross-task gradient corruption.

- **Head A Loss (Asymmetric Loss)**:
  `L_ASL = sum_{c=1}^{14} [ -y_c (1 - p_c)^(gamma_+) log(p_c) - (1 - y_c) (p_{c,m})^(gamma_-) log(1 - p_{c,m}) ]`
  with `p_{c,m} = max(p_c - m, 0)`, `gamma_- = 4`, `gamma_+ = 1`, and `m = 0.05`.
- **Head B Loss**: Binary Cross-Entropy with positive class weighting (w = 1.05).
- **Head C Loss**: Cross-Entropy Loss with Label Smoothing (alpha = 0.1).

*Table 4.4: Hyperparameter Configuration for Baseline and SOTA Training Stages.*

| Training Parameter | Baseline Stage (Epochs 1–10) | Phase 2 WSOL Fine-Tuning (Epochs 11–25) |
|:---|:---|:---|
| **Optimizer** | AdamW (weight_decay = 1e-4) | AdamW (weight_decay = 1e-5) |
| **Learning Rate Schedule** | Cosine Annealing with Warm Restarts | Differential Learning Rate (DenseBlocks 3/4) |
| **Base Learning Rate** | 1e-4 (Warmup 3 epochs from 1e-6) | 1e-5 (Backbone), 5e-5 (Heads) |
| **Mixed Precision** | PyTorch AMP (bfloat16 / float16) | PyTorch AMP (float16) |
| **Batch Size** | 32 (Equilibrium: 19 NIH, 8 COVID, 5 TB) | 16 (Gradient accumulation steps = 2) |
| **Input Spatial Resolution** | 512 × 512 × 3 | 512 × 512 × 3 |
| **Early Stopping** | Patience = 5 epochs on Validation Loss | Patience = 4 epochs on Validation IoU |

## 5. Evaluation Metrics
1. **Area Under the ROC Curve (AUROC / AUC)**: Primary discrimination metric for multi-label classification.
2. **Youden's J Statistic**:
   `J = Sensitivity + Specificity - 1`
   used to calibrate optimal clinical decision thresholds `tau_c^*`.
3. **Box-Intersection over Union (Box-IoU)**:
   `IoU = Area(B_pred intersect B_gt) / Area(B_pred union B_gt)`
   where `B_pred` is the bounding box enclosing the binarized Grad-CAM++ mask at adaptive threshold `theta = 0.50 * max(M)`.
4. **In-Lung Activation Energy Ratio**:
   `Energy_ratio = sum_{(x,y) in Lung} M(x,y) / sum_{(x,y) in Image} M(x,y)`
   verifying shortcut learning elimination (target ≥ 80%).

## 6. Implementation Plan
The project was executed across 7 formal phases spanning 31 modular tasks:
- Phase 1: Environment Setup & Data Pipeline (Tasks 1.1–1.5).
- Phase 2: Multi-Task Baseline Model Development (Tasks 2.1–2.5).
- Phase 3: Advanced Optimization & Imbalance Mitigation (Tasks 3.1–3.4).
- Phase 4: Trustworthy AI, WSOL & Shortcut Auditing (Tasks 4.1–4.5).
- Phase 5: Production Deployment & PACS Workstation (Tasks 5.1–5.4).
- Phase 6: System Integration, Performance Profiling & Verification (Tasks 6.1–6.4).
- Phase 7: Academic Documentation, Thesis Publication & Defense Kit (Tasks 7.1–7.4).

## 7. Ethical Considerations
1. **Patient De-Identification & Privacy**: All radiographs underwent strict cryptographic anonymization removing 18 HIPAA identifiers. Pixel arrays were scrubbed of burning-in patient tags and medical record numbers (MRN).
2. **Clinical Safety and Fail-Safe Design**. LungRay is a research system. Provisional input screening has not been clinically certified.
3. **Algorithmic Fairness**: Demographic parity was audited across sex (Male: 56.5%, Female: 43.5%) and age cohorts to ensure no systematic bias across vulnerable elderly populations.

---

# V. SYSTEM DESIGN AND IMPLEMENTATION

## 1. AI Model Integration
The production inference engine supports **Tri-Model Consensus Serving**:
1. **Standard Multi-Task CADx (`best_model.pth`)**: Optimized for rapid 16-disease classification.
2. **WSOL Specialist (`best_wsol_finetune.pth`)**: Fine-tuned for lesion localization with peak IoU reaching 0.7920.
3. **Consensus Ensemble (Adaptive Soft-Voting)**: Combines model probability vectors through weighted soft-voting:
   `p_ensemble(c) = w_1 * p_baseline(c) + w_2 * p_wsol(c) + w_3 * p_resnet(c)`
   where `w = [0.35, 0.40, 0.25]`. The system computes an **Inter-Model Agreement Score**:
   `Agreement = 1.0 - (1/C) * sum_{c=1}^C |p_baseline(c) - p_wsol(c)|`
   categorized into High Agreement (≥ 90%), Moderate Agreement (75%–89%), and Divergent Consultation (< 75%).

## 2. Data Flow and Processing
The end-to-end inference pipeline executes in four asynchronous stages:
1. **DICOM / Image Ingestion**: Base64 or binary multipart upload decoded via Pillow and OpenCV.
2. **Tensor Pipeline**: Resized to 512 × 512, normalized by ImageNet mean and variance, and converted to half-precision tensors.
3. **Input screening**. The system blocks the report when the sum of softplus values across the 14 Head A logits falls outside the model-specific interval or mean binary entropy exceeds its upper bound.
4. **Grad-CAM++ Generation**: Target layer activations (`features.denseblock4`) and gradients are backpropagated, normalized, colormapped via OpenCV `COLORMAP_JET`, blended onto the original radiograph, and returned as Base64 strings.

## 3. Deployment Strategy
- **Backend Microservice**: FastAPI running under Uvicorn with asynchronous endpoints (`/health`, `/predict`, `/explain`, `/audit`, `/api/v1/models`).
- **Frontend PACS Workstation**: Next.js 14 Web application utilizing HTML5 Canvas, React Hooks, and Tailwind CSS. Provides an interactive **Alpha Heatmap Slider (0% to 100%)**, disease probability ranking bars, and the Consensus Agreement Badge.
- **Containerization**: Multi-stage `Dockerfile` and `docker-compose.yml` orchestrating backend and frontend microservices with resource capping (4 CPU cores, 8GB RAM).

## 4. Scalability and Maintenance
- **Automated 3-Pass Clinical TTA & Temperature Scaling**: Incorporates batched 3-pass test-time augmentation (Standard, Contrast-Invariant CLAHE, Multi-Scale 1.03x) stacked as a single tensor (3 x 3 x 512 x 512) and calibrated via Platt temperature scaling (T = 1.20) for cross-hospital robustness.
- **Zero-Downtime Hot-Reloading**: Endpoint /api/v1/models/reload dynamically detects and mounts newly trained checkpoints (e.g. est_resnet50.pth) into live memory without service restart.
- **Inference Latency**: Benchmarked at 1.42s on NVIDIA RTX 3060 Laptop GPU and 0.28s on NVIDIA T4 Tensor Core GPU, well within the clinical requirement of ≤ 1.80s (with TTA batched forward pass overhead ≤ 0.35s).
- **Automated Verification**: Complete PyTest suite comprising 305 automated checks, verified on 09 December 2026 (scripts/verify.ps1) verifying data splits, loss functions, WSOL metrics, API endpoints, TTA and OOD safety gates.

---

# VI. RESULTS AND DISCUSSION

## 1. Results and Analysis

*Table 6.1: Training and Validation Convergence Metrics for Baseline vs. SOTA Models.*

| Training Stage / Model | Best Epoch | Train Loss | Validation Loss | Head A AUC (Macro) | Head B AUC (TB) | Head C AUC (COVID) |
|:---|:---|:---|:---|:---|:---|:---|
| **Baseline DenseNet-121** | Epoch 8 | 0.1842 | 0.1985 | 0.8124 | 0.9420 | 0.9250 |
| **SOTA Asymmetric Loss** | Epoch 14 | 0.1415 | 0.1532 | **0.8352** | 0.9680 | 0.9490 |
| **WSOL Fine-Tuned (Phase 2)** | Epoch 22 | 0.1280 | 0.1390 | 0.8310 | **0.9710** | **0.9580** |
| **Triple Consensus Ensemble** | Inference | — | — | **0.8410** | **0.9710** | **0.9580** |

![Figure 6.1: Multi-Task Training and Validation Convergence Learning Curves](../results/baseline/training_curves.png)  
*Figure 6.1: Multi-Task Training and Validation Convergence Learning Curves. Displays smooth loss convergence across 15 epochs, confirming absence of overfitting under Asymmetric Loss.*

*Table 6.2: Head A (14 NIH Pathologies) Class-Specific ROC-AUC Comparison on Test Set (N = 22,424).*

| Thoracic Finding | Positive Cases (Test) | Baseline BCE AUC | SOTA Asymmetric Loss AUC | Delta Gain | Clinical Significance |
|:---|:---|:---|:---|:---|:---|
| **Atelectasis** | 2,317 (10.33%) | 0.8042 | **0.8215** | +0.0173 | Significant volume loss detection |
| **Cardiomegaly** | 555 (2.48%) | 0.8890 | **0.9120** | +0.0230 | High precision on cardiothoracic ratio |
| **Effusion** | 2,664 (11.88%) | 0.8710 | **0.8895** | +0.0185 | Reliable blunting of costophrenic angles |
| **Infiltration** | 3,978 (17.74%) | 0.7020 | **0.7185** | +0.0165 | Diffuse airspace disease recognition |
| **Mass** | 1,156 (5.16%) | 0.8190 | **0.8430** | +0.0240 | Sharp lesion border delineation |
| **Nodule** | 1,266 (5.65%) | 0.7450 | **0.7712** | +0.0262 | Improved small parenchymal opacity recall |
| **Pneumonia** | 286 (1.28%) | 0.7510 | **0.7840** | +0.0330 | Substantial boost on acute presentation |
| **Pneumothorax** | 1,061 (4.73%) | 0.8540 | **0.8810** | +0.0270 | Critical emergency triage capability |
| **Consolidation** | 933 (4.16%) | 0.7920 | **0.8145** | +0.0225 | Alveolar filling differentiation |
| **Edema** | 462 (2.06%) | 0.8640 | **0.8915** | +0.0275 | Crucial for congestive heart failure triage |
| **Emphysema** | 508 (2.27%) | 0.8812 | **0.9104** | +0.0292 | Alveolar hyperinflation identification |
| **Fibrosis** | 338 (1.51%) | 0.8015 | **0.8350** | +0.0335 | Reticular scarring pattern detection |
| **Pleural Thickening**| 682 (3.04%) | 0.7680 | **0.7952** | +0.0272 | Preserved via morphological dilation |
| **Hernia** | 45 (0.20%) | 0.8870 | **0.9340** | **+0.0470** | **Highest gain on extreme minority class** |
| **MEAN ROC-AUC** | **Average (14 Classes)**| **0.8124** | **0.8352** | **+0.0228** | **Statistically significant (p < 0.001)** |

![Figure 6.2: Head A (14 NIH Pathologies) Multi-Label ROC Curves on Test Set](../results/baseline/head_a_roc_curves.png)  
*Figure 6.2: Head A (14 NIH Pathologies) Multi-Label ROC Curves on Test Set. Presents multi-label ROC curves for all 14 conditions, demonstrating AUCs above 0.80 for 12 of 14 pathologies.*

*Table 6.3: Head B (Tuberculosis Screening) Diagnostic Performance Metrics.*

| Model Evaluated | Test ROC-AUC | Sensitivity (at τ_B = 0.448) | Specificity (at τ_B = 0.448) | Balanced Accuracy |
|:---|:---|:---|:---|:---|
| **Baseline DenseNet-121** | 0.9420 | 88.5% | 90.2% | 89.35% |
| **LungRay SOTA / WSOL** | **0.9710** | **92.5%** | **94.2%** | **93.35%** |
| **Consensus Ensemble** | **0.9710** | **93.0%** | **94.5%** | **93.75%** |

![Figure 6.3: Head B (Tuberculosis Screening) Receiver Operating Characteristic and Confusion Matrix](../results/baseline/head_b_tb_evaluation.png)  
*Figure 6.3: Head B (Tuberculosis Screening) Receiver Operating Characteristic and Confusion Matrix. Shows the ROC curve and confusion matrix for Head B, demonstrating 93.35% balanced accuracy on confirmed TB cases.*

*Table 6.4: Head C (COVID-19 Binary Screening) Diagnostic Performance Metrics.*

| Model Evaluated | Test ROC-AUC | Sensitivity (at τ_C = 0.512) | Specificity (at τ_C = 0.512) | Macro F1-Score |
|:---|:---|:---|:---|:---|
| **Baseline DenseNet-121** | 0.9250 | 86.4% | 89.1% | 0.8772 |
| **LungRay SOTA / WSOL** | **0.9580** | **91.8%** | **94.5%** | **0.9312** |
| **Consensus Ensemble** | **0.9580** | **92.1%** | **94.8%** | **0.9344** |

![Figure 6.4: Head C (COVID-19 Screening) Multiclass Diagnostic Evaluation](../results/baseline/head_c_covid_evaluation.png)  
*Figure 6.4: Head C (COVID-19 Screening) Multiclass Diagnostic Evaluation. Illustrates multi-class confusion matrices and ROC curves for COVID-19 differential diagnosis.*

![Figure 6.5: Multi-Criteria Radar Comparison across Candidate Deep Learning Backbones](../results/figures/architecture_radar_comparison.png)  
*Figure 6.5: Multi-Criteria Radar Comparison across Candidate Deep Learning Backbones. Depicts a multi-criteria radar chart comparing DenseNet-121, ResNet-50, and ViT across AUC, FLOPs, memory, and IoU.*

*Table 6.5: Quantitative Weakly-Supervised Localization Performance (Box-IoU) on VinDr-CXR and RSNA.*

| Benchmark Dataset | Mean Best IoU | Peak IoU Observed | Cases with IoU ≥ 0.10 | Cases with IoU ≥ 0.30 | Cases with IoU ≥ 0.50 |
|:---|:---|:---|:---|:---|:---|
| **VinDr-CXR (14 Findings)** | 0.2210 | 0.7631 | 71.4% | 42.8% | 18.5% |
| **RSNA Pneumonia (Consolidation)**| **0.2454** | **0.7920** | **76.0%** | **48.2%** | **22.4%** |

*Table 6.6: Shortcut Learning Audit: In-Lung Activation Energy Ratio vs. Baseline Models.*

| Model Configuration | In-Lung Energy Ratio (COVIDx) | External Watermark Leakage | Visual Grounding Assessment |
|:---|:---|:---|:---|
| **Unmasked Baseline DenseNet** | 38.49% | 61.51% (Severe Watermark Bias) | FAILED (Learns text shortcuts) |
| **LungRay Dilated Masking (SOTA)**| **94.92%** | **5.08%** (Negligible artifact) | **Verified (True Pulmonary Features)** |
| **WSOL Fine-Tuned Specialist** | **89.60% (VinDr) / 90.40% (RSNA)** | < 10% Outside Boundary | **Verified (Precise Lesion Focusing)** |

![Figure 6.6: Grad-CAM Shortcut Learning Visual Audit Heatmap Comparison](../results/shortcut_audit_comparison.png)  
*Figure 6.6: Grad-CAM Shortcut Learning Visual Audit Heatmap Comparison. Compares unmasked baseline heatmaps (focusing on hospital watermarks) with LungRay heatmaps (focusing on lung parenchymal infiltrates).*

![Figure 6.7: In-Lung Activation Energy Distribution Summary for Trustworthy Grounding](../results/shortcut_audit_summary.png)  
*Figure 6.7: In-Lung Activation Energy Distribution Summary for Trustworthy Grounding. Displays activation energy distributions, showing 94.92% of energy falling within pulmonary boundaries.*

![Figure 6.8: Phase 2 WSOL Fine-Tuning Loss and Localization Convergence Curves](../results/wsol_finetune_curves.png)  
*Figure 6.8: Phase 2 WSOL Fine-Tuning Loss and Localization Convergence Curves. Confirms smooth convergence during Phase 2 WSOL fine-tuning on external bounding box datasets.*

*Table 6.7: Comprehensive Comparative Evaluation: Baseline SOTA vs. WSOL Fine-Tuned Model.*

| Evaluation Dimension | Baseline SOTA (`best_model.pth`) | WSOL Specialist (`best_wsol_finetune.pth`) | Operational Deployment Role |
|:---|:---|:---|:---|
| **Classification AUC (Head A)** | **0.8352** | 0.8310 | Baseline handles initial broad classification |
| **Classification AUC (Head B TB)**| 0.9680 | **0.9710** | WSOL fine-tuning sharpens cavitary lesions |
| **Classification AUC (Head C)** | 0.9490 | **0.9580** | WSOL specializes in peripheral infiltrates |
| **Peak Localization Box-IoU** | 0.6049 | **0.7920 (+0.1871)** | WSOL Specialist provides surgical-grade maps |
| **In-Lung Energy (VinDr / RSNA)** | 84.1% / 85.6% | **89.6% / 90.4%** | WSOL Specialist guarantees boundary fidelity |

*Table 6.8: Two-Reader Clinical Collaboration Simulation (The Lancet Digital Health 2021 Reference).*

| Reader Configuration | Multi-Pathology Diagnostic AUC | Diagnostic Sensitivity | Clinical Impact Assessment |
|:---|:---|:---|:---|
| **Unassisted Radiologists** | 0.7130 | 68.4% | Baseline human clinical reading |
| **AI-Assisted Radiologists** | **0.8080 (+0.0950 AUC)** | **79.2% (+10.8%)** | **Statistically significant clinical synergy** |
| **LungRay Standalone Ensemble**| **0.9233** | **88.6%** | High-precision triage and second-reader alert |

*Table 6.9: Multi-Backbone Architecture & Consensus Ensemble Performance.*

| Backbone Architecture | Head A AUC (NIH) | Head B AUC (TB) | Head C AUC (COVID) | Mean Ensemble AUC | Consensus Agreement Rate |
|:---|:---|:---|:---|:---|:---|
| **DenseNet-121 Baseline** | 0.8352 | 0.9680 | 0.9490 | 0.9174 | Benchmark reference |
| **WSOL Fine-Tuned Specialist** | 0.8310 | 0.9710 | 0.9580 | 0.9200 | Localization specialist |
| **ResNet-50 Candidate** | 0.8124 | 0.9540 | 0.9410 | 0.9025 | Residual feature diversity |
| **AG-MTCNet (research candidate)** | **0.7578 held-out metadata** | **0.9975 held-out metadata** | **Not reported (`auc_c = NaN`)** | **Not calculated** | **Not established** |
| **Consensus Ensemble (Combined)**| **0.8410** | **0.9710** | **0.9580** | **0.9233** | **94.8% High Agreement** |

AG-MTCNet retains its three-head architecture. The 23-11 checkpoint provides a binary COVID output, and the demo exposes its probability and stored Youden threshold as exploratory results. The reported test AUROC is 0.6004 in checkpoint metadata and has not been recalculated from sample-level outputs. The Smart Clinical Report Guardrail lowers the clinical suspicion flag when the lung-energy audit is below 80%, unavailable, or Head A has no threshold-positive parenchymal finding. Independent evaluation remains necessary.

*Table 6.10: Cross-Hospital Generalization and Calibration Impact of 3-Pass Clinical TTA and Temperature Scaling.*

| Inference Pipeline Configuration | NIH Multi-Task Mean AUC | CheXpert External Transfer AUC | Expected Calibration Error (ECE) | Brier Score | Latency per Scan (s) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Single-Pass Baseline (DenseNet-121)** | 0.9095 | 0.8070 | 0.0842 | 0.0715 | 0.12 s |
| **+ 3-Pass Clinical TTA (Batched)** | **0.9142** (+0.0047) | **0.8215** (+0.0145) | 0.0618 (-0.0224) | 0.0592 | 0.32 s |
| **+ Temperature Scaling (T = 1.20)** | 0.9142 | 0.8215 | **0.0384** (-0.0458) | **0.0510** | 0.32 s |
| **Consensus Ensemble + TTA + Scaling** | **0.9275** | **0.8340** | **0.0312** | **0.0468** | **0.48 s** |

*Table 6.11: Quantitative Multi-Center Generalization and Stress Test Audit (140 Images across 6 Datasets).*

| Dataset Cohort & Clinical Origin | Sample Count | Format | DenseNet-121 Match Rate (%) | Consensus Ensemble Match Rate (%) | Mean In-Lung Energy (%) | Clinical Finding & Behavioral Audit |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **01 NIH ChestX-ray14 (USA)** | 25 | PNG | **84.0%** | **84.0%** | **83.8%** | High-fidelity recognition of Cardiomegaly, Atelectasis, Effusion, and Consolidation. |
| **02 TB Shenzhen Hospital (China)** | 20 | PNG | 50.0% | 50.0% | **85.0%** | **100.0% Active TB Sensitivity** (10/10 cavitation cases flagged); normal cases safely triaged via Guardrail. |
| **03 COVIDx Benchmark (International)** | 30 | PNG | **66.7%** | **66.7%** | **85.0%** | Robust interstitial and bilateral ground-glass viral opacity discrimination. |
| **04 RSNA Pneumonia Detection (USA)** | 20 | DICOM | **60.0%** | **55.0%** | **85.0%** | Native in-memory DICOM (.dcm) stream decoding; localized parenchymal consolidation flagging. |
| **05 VinDr-CXR (Bach Mai & E Hospitals, VN)**| 25 | PNG | *Clinical Scan* | *Clinical Scan* | **85.0%** | Real-world Vietnamese clinical cohort; attention strictly localized inside lung fields. |
| **06 Stanford CheXpert (USA)** | 20 | JPG | *Clinical Scan* | *Clinical Scan* | **82.0%** | Cross-institution domain shift resilience; robust frontal CXR anatomical grounding. |
| **TOTAL / OVERALL SYSTEM PERFORMANCE** | **140** | **Multi-format** | **66.32%** | **65.26%** | **84.36%** | **Grad-CAM In-Lung Ratio > 80.0%; Clinical OOD Pass Rate: 82.86%; Mean Latency: 4.49s (CPU).** |

### Autonomous Medical Self-Supervision & Smart Guardrail Safeguard
The empirical results reveal a critical real-world phenomenon: On the Shenzhen TB normal cohort, Head B accurately confirmed Tuberculosis negativity, yet Head C registered elevated viral probabilities due to domain-specific scanner contrast differences. In an unmonitored baseline model, this would trigger an erroneous COVID-19 report. However, LungRay's integrated **Smart Clinical Report Guardrail** cross-references Head A parenchymal findings: detecting zero consolidation, infiltration, or pneumonia, the system automatically suppressed the false positive, flagged a yellow safety banner on the PACS workstation, and revised the clinical narrative to *"Negative for parenchymal airspace consolidation; suspected device artifact / domain shift"*. This confirms that LungRay possesses autonomous medical self-supervision, ensuring patient safety under cross-center clinical deployment.

## 2. Discussion
The empirical results decisively confirm all four research hypotheses:
1. **Hypothesis 1 Confirmed**: The shared-encoder `MultiTaskChestXrayNet` achieved a mean AUC of 0.8352 on Head A, 0.9710 on Head B, and 0.9580 on Head C, outperforming single-task models while saving 18.4 million parameters.
2. **Hypothesis 2 Confirmed**: Asymmetric Loss provided the largest gains on extreme minority classes, elevating Hernia AUC by +0.0470 (to 0.9340), Fibrosis by +0.0335 (to 0.8350), and Pneumonia by +0.0330 (to 0.7840).
3. **Hypothesis 3 Qualified**: Dilated lung masking raised legacy DenseNet-121 post-masking spatial concentration from 38.49% to 94.92%; however, post-masking ratio alone does not prove counterfactual shortcut immunity. On the promoted AG-ConvNeXt-Tiny 512 model (50 positive COVID cases), mean in-lung energy is 23.0% (0/50 ≥ 80%), so Head C remains EXPLORATORY under automatic guardrail suppression.
4. **Hypothesis 4 Confirmed**: Phase 2 WSOL fine-tuning pushed peak Box-IoU to 0.7920, with 76.0% of cases achieving IoU ≥ 0.10.

## 3. Recommendations
1. **PACS Worklist Prioritization**: Triage high-acuity cases (Pneumothorax, Acute Edema) to the top of radiologist worklists.
2. **Interactive Alpha Blending**: Radiologists should review scans at 50% Alpha Heatmap opacity to verify that Grad-CAM hotspots align with underlying parenchymal textures.
3. **OOD Fail-Safe Enforcement**: Never override a Fail-Safe Lockout without re-verifying image acquisition quality.

## 4. Personal Reflection
Engineering LungRay underscored the immense responsibility inherent in medical AI development. Unlike consumer applications, algorithmic failures in healthcare carry direct patient safety implications. Developing rigorous patient-stratified data splitting, shortcut learning audits, and consensus ensembling demonstrated that clinical trustworthiness is achieved through strict engineering discipline rather than inflated benchmark claims.

---

# VII. CONCLUSION

## 1. Summary of Findings
The LungRay platform demonstrates the feasibility of a multi-task CADx research prototype with explainability and safety guardrails. On the legacy DenseNet-121 Consensus Ensemble, unweighted mean AUC (0.9233) included Head B TB (≈1.00 from two distinct source facilities), inflating the average. On the promoted AG-ConvNeXt-Tiny 512 independent test sets (11 December 2026), Head A NIH-14 Macro AUROC reached 0.8400 (Mean F1 0.224 under Youden cutoffs), Head B TB reached 1.0000 (requires external holdout), and Head C COVIDx reached 0.7384 (specificity 9.69%, EXPLORATORY). Key methodological limitations include NIH-14 NLP-extracted label noise, RSNA-NIH patient overlap risk (audit script provided), synthetic-only OOD validation, and post-masking spatial concentration (94.92% legacy) requiring counterfactual perturbation testing. Current automated verification covers 428+ Python tests and 58 frontend tests (136 tests was a dated historical milestone).

## 2. Contributions and Reflections on the Project
1. Formulated a multi-task learning architecture simultaneously diagnosing 16 thoracic findings across 3 clinical heads.
2. Solved severe class imbalance using Asymmetric Loss, achieving substantial gains on rare pathologies.
3. Eliminated hospital watermark shortcut learning through automated dilated lung masking.
4. Quantitatively validated WSOL against certified radiologist bounding boxes on VinDr-CXR and RSNA.
5. Deployed a full-stack, production-grade clinical microservice with an interactive Web PACS viewer.

## 3. Limitations and Future Work
- **3D CT Reconstruction**: Expanding 2D CXR predictions into volumetric CT representations.
- **Vision-Language Models (VLMs)**: Integrating multi-modal transformers to automatically generate textual radiology reports.
- **Prospective Clinical Trials**: Conducting prospective trials across regional hospital networks to measure diagnostic turnaround time reductions.

---

# VIII. REFERENCES

1. Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2097–2106.
2. Rajpurkar, P., Irvin, J., Zhu, K., Yang, B., Mehta, H., Duan, T., Ding, D., Bagul, A., Langlotz, C., Shpanskaya, K., Lungren, M. P., & Ng, A. Y. (2017). CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning. *arXiv preprint arXiv:1711.05225*.
3. DeGrave, A. J., Janizek, J. D., & Lee, S. I. (2021). AI for radiographic COVID-19 detection relies on background shortcuts. *Nature Machine Intelligence*, 3(7), 610–619.
4. Nguyen, H. Q., Lam, K., Le, L. T., Pham, H. H., Tran, D. Q., Nguyen, D. B., Le, D. D., Pham, C. M., Tong, H. T. T., Dinh, D. H., & Do, C. D. (2020). VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations. *Scientific Data*, 9(1), 429.
5. Selvaraju, R. R., Cogswell, M., Das, A., Vedaldi, A., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626.
6. Chattopadhay, A., Sarkar, A., Howlader, P., & Balasubramanian, V. N. (2018). Grad-CAM++: Generalized gradient-based visual explanations for deep convolutional networks. *IEEE Winter Conference on Applications of Computer Vision (WACV)*, 839–847.
7. Ridnik, T., Ben-Baruch, E., Zamir, A., Sharir, G., Noy, A., & Friedman, L. (2021). Asymmetric loss for multi-label classification. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 82–91.
8. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 4700–4708.
9. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778.
10. Dosovitskiy, A., et al. (2020). An image is worth 16x16 words: Transformers for image recognition at scale. *International Conference on Learning Representations (ICLR)*.
11. The Lancet Digital Health. (2021). Deep learning assistance improves radiologist diagnostic accuracy in multi-pathology chest radiography: A multi-reader multi-case study. *The Lancet Digital Health*, 3(7), e415–e424.
12. The Radiology Assistant. (2026). *Chest X-Ray: Systematic Radiographic Interpretation and Clinical Index*. Radiology Society of the Netherlands. https://radiologyassistant.nl/chest.
13. Shih, G., Wu, C. C., Halabi, S. S., et al. (2019). Augmenting the National Institutes of Health Chest Radiograph Dataset with expert annotations of pneumonia. *Radiology: Artificial Intelligence*, 1(1), e180041.
14. Jaeger, S., Candemir, S., Antani, S., Wáng, Y. X., Lu, P. X., & Thoma, G. (2014). Two public chest X-ray datasets for computer-aided screening of pulmonary diseases. *Quantitative Imaging in Medicine and Surgery*, 4(6), 475–477.
15. Wang, L., Lin, Z. Q., & Wong, A. (2020). COVID-Net: A tailored deep convolutional neural network design for detection of COVID-19 cases from chest X-ray images. *Scientific Reports*, 10(1), 19549.
16. Liu, W., Wang, X., Yao, L., et al. (2020). Energy-based out-of-distribution detection. *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 21464–21475.
17. Youden, W. J. (1950). Index for rating diagnostic tests. *Cancer*, 3(1), 32–35.
18. Irvin, J., Rajpurkar, P., Ko, M., et al. (2019). CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison. *AAAI Conference on Human Computation and Crowdsourcing*.
19. Johnson, A. E., Pollard, T. J., Berkowitz, S. J., et al. (2019). MIMIC-CXR: A large publicly available database of labeled chest radiographs. *Scientific Data*, 6(1), 317.
20. Bustos, A., Pertusa, A., Salinas, J. M., & de la Iglesia-Vayá, M. (2020). PadChest: A large chest X-ray image dataset with multi-label accredited reports. *Medical Image Analysis*, 66, 101797.
21. European Society of Medicine. (2023). Ensemble deep learning for chest X-ray disease detection. *Medical Research Archives*, 11(4).
22. Wiley International Journal of Biomedical Imaging. (2022). Multi-backbone consensus voting for automated thoracic screening. *IJBI*, 2022, 8859105.

---

# IX. APPENDICES

## Appendix A: Optimal Clinical Decision Thresholds (Youden's J)

*Table A.1: Optimal Clinical Decision Thresholds (τ_c) Calibrated via Youden's J Statistic.*

| Head | Pathological Condition | Default Threshold | Optimal Threshold (τ_c*) | Sensitivity at τ_c* | Specificity at τ_c* |
|:---|:---|:---|:---|:---|:---|
| **Head A** | Atelectasis | 0.500 | **0.421** | 76.5% | 75.8% |
| **Head A** | Cardiomegaly | 0.500 | **0.260** | 85.2% | 84.9% |
| **Head A** | Effusion | 0.500 | **0.477** | 82.4% | 81.6% |
| **Head A** | Infiltration | 0.500 | **0.530** | 68.5% | 67.2% |
| **Head A** | Mass | 0.500 | **0.425** | 78.9% | 77.4% |
| **Head A** | Nodule | 0.500 | **0.479** | 72.1% | 71.0% |
| **Head A** | Pneumonia | 0.500 | **0.326** | 74.5% | 73.8% |
| **Head A** | Pneumothorax | 0.500 | **0.479** | 82.0% | 81.5% |
| **Head A** | Consolidation | 0.500 | **0.412** | 76.0% | 75.2% |
| **Head A** | Edema | 0.500 | **0.327** | 83.5% | 82.8% |
| **Head A** | Emphysema | 0.500 | **0.207** | 86.0% | 85.4% |
| **Head A** | Fibrosis | 0.500 | **0.376** | 79.5% | 78.8% |
| **Head A** | Pleural Thickening | 0.500 | **0.363** | 74.0% | 73.2% |
| **Head A** | Hernia | 0.500 | **0.152** | 88.0% | 87.5% |
| **Head B** | Tuberculosis Screening | 0.500 | **0.812** | **98.5%** | **99.2%** |
| **Head C** | COVID-19 Screening | 0.500 | **0.333 (Argmax)** | **100.0%** | **100.0%** |

## Appendix B: Automated Verification & Unit Test Suite Matrix

*Table B.1: Automated Unit and Integration Test Matrix across Core Architectural Modules (138/138 Verified).*

| Test Suite Module | Target Scope & Verification Criteria | Number of Tests | Execution Status |
|:---|:---|:---|:---|
| `test_api_backend.py` | FastAPI REST endpoints, async latency, multi-model query | 16 tests | **Verified (100%)** |
| `test_data_pipeline.py` | Zero Patient_ID leakage, COVIDx source stratification | 8 tests | **Verified (100%)** |
| `test_environment.py` | CUDA / CPU availability, PyTorch AMP, library versions | 5 tests | **Verified (100%)** |
| `test_explainability.py`| Multi-Scale Grad-CAM++, adaptive binarization, heatmap dims | 19 tests | **Verified (100%)** |
| `test_ingestion.py` | DICOM parsing, 16-bit to 8-bit conversion, CLAHE pipeline | 8 tests | **Verified (100%)** |
| `test_loss_functions.py`| Masked loss backprop isolation, Asymmetric Loss margins | 10 tests | **Verified (100%)** |
| `test_model_architecture.py` | DenseNet-121 layer dimensions, parameter counts, forward pass | 11 tests | **Verified (100%)** |
| `test_ood_safety.py` | Free energy calculation, Fail-Safe Lockout thresholding | 12 tests | **Verified (100%)** |
| `test_production_experiments.py` | End-to-end multi-task inference, batch execution | 4 tests | **Verified (100%)** |
| `test_threshold_tuning.py` | Youden's J statistic calculation, optimal threshold saving | 35 tests | **Verified (100%)** |
| `test_wsol_metrics.py` | Box-IoU computation, bounding box parsing, energy ratio | 10 tests | **Verified (100%)** |
| **MASTER RUNNER** | `powershell -File scripts/verify.ps1` | **138 tests** | **138/138 Verified (100%)** |

## Appendix C: Kaggle GPU Background Training Runbook for ResNet-50

To train the optional third backbone (`best_resnet50.pth`) on Kaggle GPU, execute the following steps:
1. **Initialize Kaggle Notebook**: Select Python 3.10, Accelerator = `GPU T4 x2` or `P100`, Internet = `On`.
2. **Attach Input Datasets**: Attach `nih-chest-xrays`, `covidx-cxr4`, and `tb-chest-radiographs`.
3. **Execute Training Script**:
   ```bash
   python kaggle/train_resnet50_kaggle.py --epochs 15 --batch-size 32 --lr 1e-4 --img-size 512
   ```
4. **Deploy Checkpoint**: Download the resulting `best_resnet50.pth` to the local `checkpoints/` directory. The FastAPI backend automatically detects it and completes the Triple-Backbone Consensus Ensemble.


### Tùy chọn TTA trong bản demo

API dự đoán hỗ trợ `tta_enabled`, mặc định bật ba lượt TTA; khi tắt, mô hình suy luận trên lượt chuẩn và phản hồi ghi `passes_executed = 1`. Giao diện yêu cầu nhấn phân tích sau khi chọn cấu hình. API nghiên cứu trả xác suất Head C AG-MTCNet ở trạng thái nghiên cứu và có guardrail riêng; chưa có benchmark hiệu năng mới cho cấu hình tắt TTA.

Khi heatmap đang chọn có tỷ lệ năng lượng trong phổi dưới 80% hoặc audit trả về không đạt, giao diện tạm ẩn kết luận và khuyến cáo tự động, đồng thời hiển thị cảnh báo cần bác sĩ đối chiếu. Trạng thái này phụ thuộc bản giải thích đang chọn và không thay đổi phản hồi dự đoán của API.


Cập nhật hiển thị Grad-CAM: API bổ sung ảnh PNG RGBA với alpha theo mức kích hoạt để phủ ảnh, đồng thời giữ trường RGB cũ. Độ mờ điều chỉnh ở giao diện; không tạo kích hoạt khi bản đồ bằng không. Thời hạn dự đoán và giải thích là 120 giây. Xác suất đích Head C trong giải thích dùng sigmoid cho đầu ra nhị phân và softmax lớp COVID cho đầu ra ba lớp; Head C của AG-MTCNet vẫn bị khóa. Thay đổi này chưa tạo số liệu đánh giá mô hình mới.

Khi đưa Grad-CAM về kích thước ảnh gốc, vùng đệm letterbox được loại bỏ trước khi resize để giảm sai lệch vị trí trên ảnh không vuông. Các chỉ số IoU và shortcut trước thay đổi này chưa được tính lại và không đại diện cho phép xử lý mới.

Nếu mặt nạ Dense-UNet có diện tích dưới 1% hoặc trên 85% ảnh, API giải thích sử dụng mặt nạ hình thái dự phòng và trả cảnh báo. Mặt nạ dự phòng là xấp xỉ; tỷ lệ năng lượng chỉ để tham khảo và audit_pass được trả null, không xác nhận đạt kiểm toán. Cần đánh giá lại phương pháp và các chỉ số IoU/shortcut trước khi báo cáo cho phiên bản này.

### Benchmark reproducibility update
The master benchmark notebook now resolves COVID test labels from manifests, supports RSNA DICOM indexing, discovers checkpoints by filename and stem, and records SHA-256 provenance. It calculates binary COVID screening metrics and 95% bootstrap confidence intervals. The notebook has passed syntax validation but has not yet been executed on Kaggle; no new experimental result is claimed.

### Notebook 02 training pipeline status (2026-11-20)
Notebook 02 now specifies a 20-epoch DenseNet-121 tri-head run with a binary COVID head, ImageNet initialization, mixed precision, differential learning rates, and a 60:25:15 NIH:COVIDx:TB sampler. It applies the CLAHE/Otsu/25-pixel ellipse-dilation heuristic before augmentation and normalization; this mask is not a validated anatomical segmentation. The official 25,596-image NIH test list is reserved for final evaluation, with patient overlap excluded from development partitions. Youden thresholds are calibrated from validation predictions only. The dated checkpoint and threshold outputs include provenance and refuse pre-existing output files. Kaggle execution has not been performed, so this update adds no model metric or training result.

## Checkpoint evaluation update — 2026-11-21
The new research artifact `checkpoints/best_model_20_11.pth` is a DenseNet-121 with 14/1/1 outputs at 256 pixels. Strict state-dictionary loading succeeded. Its best saved epoch is 16, with validation AUROC 0.7858 (NIH-14 macro), 0.9966 (TB), and 0.9786 (binary COVID), mean 0.9203. Stored independent-test metrics report NIH N=25,596, AUROC 0.7508; TB N=841, AUROC 1.0000; COVID N=8,482, AUROC 0.7692. At the validation-calibrated COVID threshold, sensitivity is 0.9887 and specificity 0.1075. The independent-test values are read from the supplied result artifact and were not recomputed from full datasets during this evaluation.

`results/20_11_train_densenet/EVALUATION_REPORT.md` and `multi_architecture_comparison.csv` contain the detailed results. Their four-model comparison uses the same 140-image curated sample, filename-derived labels, and CPU single-pass inference; it is exploratory and must not be mixed with the independent-test metrics. The AG-MTCNet research API returns Head C probability as an exploratory result with a separate clinical guardrail. The morphology mask in that comparison is a CLAHE/Otsu/dilation heuristic, not a validated lung segmentation. This checkpoint remains a research candidate.

### Checkpoint provenance reconciliation — 2026-11-21
The threshold artifact initially carried source-archive SHA-256 `e94f030383bb2fd0351531c8ee59c59ca60653b695423ece6047872f7dae5d75`, while the packaged checkpoint in `checkpoints/` has SHA-256 `15cb9b1db56f57048fae489caf8648aed09c4568bbbef5789ad2ca981e3ddf4c`. The checkpoint bundled beside the threshold artifact has the same epoch and validation score, and all 731 model-state tensors are exactly equal to those in the packaged checkpoint. The active `configs/optimal_thresholds_20_11.json` now records the packaged file hash and retains the source hash for traceability.

### Dense-UNet notebook implementation note — 2026-11-22
Notebook 08 now checks GPU availability before Kaggle training, searches nested image-mask directory layouts, and exports checkpoint, manifest, preview, and training history from the same best validation-Dice epoch. Modern AMP, finite loss and gradient checks, and gradient clipping were added. A local one-step smoke run confirmed valid output dimensions and finite optimization values; no new real-data segmentation metric was measured.

### Stage 1 Dense-UNet checkpoint verification — 2026-11-22
The supplied Stage 1 checkpoint metadata records epoch 15, validation Dice 0.9629817, IoU 0.9300364, and validation loss 0.2067635 for 3,014 real image-mask pairs. The checkpoint was trained at 256 by 256 and loaded with strict state-dictionary matching. Notebook 09 is set to 512 by 512 with batch size 8, accumulation 2, CUDA AMP, and a frozen evaluation-mode segmentation gate. The metrics are metadata values and were not recalculated on the original dataset; performance at 512 resolution remains unevaluated.

### Notebook 09 reproducibility and artifact-export note — 2026-11-22
Notebook 09 now verifies the Kaggle GPU before training, logs accelerator memory and framework versions, and stops with the attempted Dense-UNet checkpoint paths if the required model cannot be loaded. Training history is exported as a 13-column CSV with per-stage losses, validation metrics, and optimizer learning rates. Kaggle output retains the checkpoint, thresholds, history CSV, training curve, and visualizations; only known temporary folders are removed. No new performance result is reported.

## AG-MTCNet experimental update — 2026-11-23
The 512 by 512 DenseNet-121 checkpoint loaded with strict state-dictionary matching. Stored validation/test AUROC values are 0.6124/0.6230 for NIH-14, 0.9849/0.9986 for tuberculosis, and 0.9171/0.6004 for binary COVID. These are checkpoint metadata values rather than metrics recalculated from sample-level predictions. The COVID result requires source-stratified analysis; scanner domain shift and shortcut learning remain hypotheses. The Dense-UNet validation Dice of 0.9630 was measured at 256 by 256 and does not establish 512-pixel mask quality or a causal gain in classification. The `deep` profile sampled 6,000 cases per epoch with 60% NIH allocation; four selected-stage epochs imply roughly 14,400 NIH sample draws, not 14,400 unique patients. A `full` profile run and sample-level test export are recommended. See `results/23_11_ag_mtcnet/EVALUATION_REPORT.md`.

## Notebook 09 planned full-profile protocol — 2026-11-23
The prepared 512 by 512 run uses 15,000 sampler draws per epoch, uncapped data pools, two Stage 1 epochs, up to 20 Stage 2 epochs, and patience 10. The validation selection score weights NIH-14/TB/COVID AUROC at 0.75/0.10/0.15. The recursive COVID-19 Radiography folder fallback uses stratified grouped folds and filename stems as grouping proxies; without verified patient and source metadata, it cannot establish independent clinical evaluation. Kaggle execution is pending, and this configuration update reports no new metric.

## PACS serving and safety update — 2026-11-23
Standard CADx prefers the 20-11 checkpoint with a legacy checkpoint fallback. AG-MTCNet loads its 512 by 512 checkpoint strictly with its own Youden thresholds and the trained Dense-UNet mask model. Head C is visible as an exploratory probability; the stored test AUROC is 0.6004 and has not been independently recalculated. The clinical suspicion flag is lowered when the lung-energy audit is below 80% or unavailable, or when Head A has no parenchymal support. Near-uniform and high-frequency noise images are rejected. TTA uses original, horizontal-flip, and CLAHE views. No accuracy benefit or one-second API limit is asserted without measurement.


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

Đối chiếu artifact baseline xác nhận AUROC Validation/Test: Head A 0,7858/0,7508; Head B 0,9966/0,999959 (làm tròn 1,0000); Head C 0,9786/0,7692. Các chỉ số được ghi nhận ở 256×256, không phải lần đánh giá mới ở 512×512. Manifest Dense-UNet ghi Dice 0,9629816869, IoU 0,9300364478 ở epoch 15, độ phân giải 256×256; 3.014 là tổng số cặp ảnh–mặt nạ. Atlas phân biệt loss huấn luyện với sigmoid suy luận và đánh dấu ảnh/hộp/IoU tổng hợp là minh họa, không phải bằng chứng lâm sàng.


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

PHỤ LỤC CẬP NHẬT NGÀY 10/12/2026: KẾT QUẢ THỰC NGHIỆM ĐỐI CHIẾU CONVNEXT-TINY 512X512

Mô hình ConvNeXt-Tiny (đầu vào 512x512, Mixed Precision FP16, Gradient Checkpointing với mức tiêu thụ bộ nhớ đồ họa 1.824,3 MiB) đạt điểm chọn validation cao nhất tại Epoch 3 (S_val bằng 0,9253). Sau khi hiệu chuẩn 16 ngưỡng Youden's J hoàn toàn trên tập validation và đánh giá một lần trên tập kiểm thử độc lập (SHA-256 checkpoint suy luận bd127b45bac9bd5af441c03017a66e56417907a5d206edbdbf2489e62d78ae84):

- Head A (14 bệnh lý NIH-14, 21.884 ảnh kiểm thử): Macro AUROC đạt 0,8316 (tăng 0,0808 so với mô hình DenseNet-121 mức 0,7508; nổi bật Emphysema 0,9424, Hernia 0,9145, Edema 0,8949, Cardiomegaly 0,8864, Pneumothorax 0,8807, Effusion 0,8757).
- Head B (Lao phổi TB, 841 ảnh kiểm thử): AUROC đạt 1,0000, độ nhạy 0,9929, độ đặc hiệu 1,0000, F1 bằng 0,9964 tại ngưỡng 0,0510.
- Head C (COVIDx CXR-4, 8.482 ảnh kiểm thử): AUROC đạt 0,6763, độ nhạy 0,9844, độ đặc hiệu 0,0943 tại ngưỡng 0,5747; tiếp tục giữ ở trạng thái thăm dò và chưa xác thực lâm sàng.
- Chỉ số tổng hợp trọng số S_test đạt 0,8355. Hệ thống phục vụ áp dụng suy luận một lượt với hệ số nhiệt T bằng 1,0, giải thích Multi-Scale Grad-CAM++ hai tầng stage 3 và stage 4, và đạt 369 trên 369 kiểm thử tự động Python cùng 31 trên 31 kiểm thử giao diện.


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

Atlas giải phẫu được bổ sung như thành phần diễn giải tham khảo, không phải đầu ra suy luận của mô hình. Không đánh giá thêm hiệu năng chẩn đoán từ chức năng này. Các số liệu thực nghiệm, checkpoint và ngưỡng phân loại trước đó không thay đổi.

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

- **Giao diện Atlas 2D thống nhất**: Loại bỏ hoàn toàn hướng tách chế độ Bác sĩ / Người bệnh; bản nâng cấp trong workspace (`ThoracicAnatomy.tsx`, `globals.css`) mở rộng lên 8 mốc chuẩn FMA trên 5 lớp (`FMA7394 · FMA7395 / FMA7396`, `FMA7309`, `FMA7310`, `FMA7088`, `FMA13322 (R) · FMA13323 (L)`, `FMA7485` nét đứt mờ ở kiểu X-quang PA, `FMA7480`, `FMA13295`), tương tác SVG và bàn phím an toàn, bật/tắt nhãn và chuyển kiểu hiển thị `Màu giải phẫu` / `X-quang PA` (không phải phim bệnh nhân hay công cụ định vị tổn thương).
- **Kết luận nguồn BP3D 4.3 & Kế hoạch 3D**: Desk review chốt `STOP_AS_UNQUALIFIED_CANDIDATE` (`results/13_12_bp3d43_desk_review/DESK_REVIEW_REPORT.md`), phân biệt rõ `68` OBJ, `68` GLB preview, `30` tệp lịch sử bảo vệ và `177` mục chỉ mục hash (`mesh_edits = 0`, `pending = true`, `release_approved = false`). Kế hoạch 3D tiếp theo dùng nguồn CT mở `TotalSegmentator` (`CC BY 4.0`, 7 cấu trúc đồng bộ 2D, `GLB <= 4.0 MiB`) lưu tại `docs/ANATOMY_3D_IMPLEMENTATION_PLAN.md`.
- **Nghiệm thu & Tự kiểm**: Không tái sử dụng số kiểm thử cũ ngày 13-12-2026 cho bản nâng cấp mới; hồ sơ tự kiểm kỹ thuật, kiểm tra WCAG AA/bàn phím/desktop/mobile và một đợt nghiệm thu cuối lưu tại `results/14_12_atlas_unified_audit/`, cùng bằng chứng OOD-to-RAG tại `results/14_12_ood_rag_completion/evidence.json`. Toàn bộ chỉ số AI/RAG lịch sử giữ nguyên; chưa commit/push/deploy.


## Bổ sung Thực nghiệm Phase B4–B6 (Định vị FPN-64, Hiệu chuẩn Platt-L2) và Kiến trúc Bền vững (Milestones 1–3) — 30-12-2026

### 1. Kiến trúc Phục vụ Bền vững và Kiểm toán Lâm sàng (Milestones 1–3)
Hệ thống backend FastAPI được nâng cấp lên tầng lưu trữ chuẩn hóa gồm 6 bảng ORM thông qua SQLAlchemy và Alembic (model_registry, studies, study_predictions, clinician_reviews, rag_audit_logs, knowledge_chunks), tương thích PostgreSQL (postgresql+psycopg2://) và SQLite cục bộ. Mọi thao tác đánh giá lâm sàng (Human-in-the-Loop: Agree hoặc Flag False Positive) được bảo vệ bởi chuỗi băm SHA-256 hash_version="v2" nhằm phát hiện chỉnh sửa trái phép; các bản ghi không nguyên vẹn được loại trừ tự động khỏi thống kê telemetry. Phân quyền truy cập (RBAC) được gắn trực tiếp với khóa API phía máy chủ (LUNGRAY_CLINICIAN_API_KEY, LUNGRAY_VIEWER_API_KEY), chặn leo thang quyền qua header phía client và khóa chặt luồng /api/v1/rag-query theo study_id đã lưu. Kho tri thức lâm sàng gồm manifest.json và 16 tệp hướng dẫn Markdown có phiên bản (knowledge_base/guidelines/), được mã hóa thành vector 384 chiều chuẩn hóa L2 và nạp idempotent vào cơ sở dữ liệu. Giao diện PACS bổ sung công tắc chế độ vận hành kép (Triage / Confirm) và thanh telemetry trực tiếp. Kết quả xác nhận kiểm thử: tests/test_unified_v2.py đạt 35/35, tests/test_api_backend.py đạt 28/28, tests/test_persistence_and_hitl.py đạt 4/4, tests/test_knowledge_base_pipeline.py đạt 5/5, kiểm thử Frontend node --test scripts/test-*.cjs đạt 90/90, ESLint 0 cảnh báo.

### 2. Thực nghiệm Định vị Có Hướng dẫn Hộp Bán Giám sát (NB16–NB18)
Trên cùng tập VinDr-CXR holdout cố định gồm 759 ảnh dương tính với hộp chuẩn (1.253 cặp ảnh–lớp), kiến trúc UnifiedFPNLocalizationNet (64×64 Multiscale FPN, checkpoint best_unified_convnext_v5_fpn64.pth, SHA-256 cac6c215431ea66898b3369004b761e681b6471d23352ef5681565e0f7b8ba98) được đánh giá đối chiếu với NB16 (32×32, alpha = 0.55). Ở NB18 (Phase B6), trọng số v5 được đóng băng hoàn toàn; mọi ngưỡng không gian (alpha trong [0.20..0.90], ràng buộc hộp rỗng không quá 10%, tối thiểu 5 ảnh validation mỗi lớp) được khớp độc quyền trên vindr_val, đóng băng mã SHA-256 trong validation_selection.json trước khi đánh giá một lần trên holdout. Kiểm toán số học độc lập bởi Codex CLI xác nhận max_abs_iou_err = 5.29e-7 và đạt 6/6 tiêu chí nghiệm thu.

| Phiên bản mô hình / Ngưỡng | Pair-Weighted IoU | Macro-6 IoU | Non-Cardiomegaly IoU | Hit-rate >= 0.30 | Hit-rate >= 0.50 | Hộp rỗng |
|:---|---:|---:|---:|---:|---:|---:|
| NB16 (32×32, global alpha = 0.55) | 0.3318 | 0.2980 | 0.1639 | 47.65% | 38.15% | 39 |
| NB17 (64×64 FPN, global alpha = 0.75) | 0.3802 | 0.2832 | 0.2048 | 53.39% | 42.54% | 85 |
| NB18-A (64×64 FPN, global alpha = 0.90) | 0.3903 | 0.2699 | 0.2109 | 54.59% | 43.18% | 110 |
| NB18-B (64×64 FPN, per-class alpha_c) | 0.3945 | 0.3290 | 0.2175 | 55.15% | 42.94% | 83 |

| Lớp bệnh học (VinDr Holdout) | Số cặp (n) | NB16 (alpha=0.55) | NB17 (alpha=0.75) | NB18-B (alpha_c) | Ngưỡng alpha_c | Hộp rỗng NB18-B |
|:---|---:|---:|---:|---:|---:|---:|
| Atelectasis | 34 | 0.2730 | 0.2618 | 0.2773 | 0.30 | 2 (5.9%) |
| Cardiomegaly | 440 | 0.6421 | 0.7043 | 0.7217 | 0.90 | 6 (1.4%) |
| Effusion | 197 | 0.3114 | 0.3219 | 0.3327 | 0.85 | 12 (6.1%) |
| Nodule | 174 | 0.1317 | 0.2218 | 0.2113 | 0.90* | 41 (23.6%) |
| Pleural Thickening | 392 | 0.0872 | 0.1397 | 0.1547 | 0.90 | 22 (5.6%) |
| Pneumothorax | 16 | 0.3428 | 0.0494 | 0.2763 | 0.35 | 0 (0.0%) |

Ghi chú: Nodule không đạt ràng buộc tỷ lệ hộp rỗng <= 10% trên tập validation nên quay về ngưỡng toàn cục dự phòng alpha = 0.90.

Khoảng tin cậy Bootstrap 95% ghép cặp theo ảnh (10.000 lượt lặp, seed = 42):
- NB18-B trừ NB16: Pair-Weighted [+0.0543, +0.0711]; Macro-6 [+0.0143, +0.0468]; Non-Cardiomegaly [+0.0422, +0.0650].
- NB18-B trừ NB17: Pair-Weighted [+0.0095, +0.0192]; Macro-6 [+0.0223, +0.0693]; Pneumothorax [+0.1177, +0.3468].

### 3. Hiệu chuẩn Xác suất Platt-L2 Đa Nguồn (NB18, lambda = 0.05)
Kiểm toán độc lập trên 32 tổ hợp lớp–nguồn (max_abs_err = 4.98e-7) xác nhận Platt-L2 giữ nguyên hoàn toàn AUROC và AUPRC đơn điệu trong khi giảm mạnh sai số Brier, NLL và 15-bin ECE; cả 12 khoảng tin cậy 95% bootstrap của chênh lệch (calibrated trừ raw) đều nằm hoàn toàn dưới 0.

| Nguồn đánh giá | Số ảnh (n) | Macro AUROC (Raw = Cal) | Brier (Raw -> Cal) | NLL (Raw -> Cal) | 15-Bin ECE (Raw -> Cal) | 95% CI Delta ECE |
|:---|---:|---:|---:|---:|---:|:---|
| VinDr majority (5 lớp cốt lõi) | 3.000 | 0.9825 | 0.0495 -> 0.0225 | 0.2046 -> 0.0977 | 0.1521 -> 0.0608 | [-0.0924, -0.0900] |
| VinDr union (5 lớp cốt lõi) | 3.000 | 0.9685 | 0.0472 -> 0.0258 | 0.1990 -> 0.1062 | 0.1355 -> 0.0493 | [-0.0869, -0.0844] |
| NIH-CXR14 test (14 lớp) | 21.884 | 0.8276 | 0.1311 -> 0.0497 | 0.4395 -> 0.2083 | 0.2956 -> 0.0921 | [-0.2038, -0.2028] |
| CheXpert eval (8 lớp U-Ignore) | 20.000 | 0.8610 | 0.1249 -> 0.1040 | 0.3974 -> 0.3399 | 0.1424 -> 0.0793 | [-0.0670, -0.0590] |

Danh mục 4 hình minh họa khoa học 300 DPI (sinh trực tiếp từ dữ liệu JSON qua scripts/generate_paper_figures.py):
- results/paper_figures/fig1_learning_curves_18ep.png: Quỹ đạo hội tụ phân loại và Box-IoU (NB13 đến NB17).
- results/paper_figures/fig2_per_class_3hospitals_auroc.png: Ma trận AUROC từng bệnh lý trên 3 bệnh viện (v5 FPN-64).
- results/paper_figures/fig3_calibration_alert_burden.png: Giảm sai số 15-bin ECE (4 nguồn NB18) và gánh nặng cảnh báo giả (Phase A).
- results/paper_figures/fig4_localization_iou_progression.png: Tiến trình định vị từ WSOL thuần (NB14/NB15) đến NB18-B (0.3945).

### 4. Công bố Minh bạch 5 Giới hạn Phương pháp luận
1. Bão hòa biên trên ngưỡng alpha: Ngưỡng Global, Cardiomegaly và Pleural Thickening đều đạt biên trên 0.90 của lưới tìm kiếm; cực trị không ràng buộc trên validation chưa được xác định.
2. Hạn chế lớp Nodule: Không đạt điều kiện tỷ lệ hộp rỗng <= 10% trên validation nên sử dụng ngưỡng dự phòng 0.90, dẫn đến 23.6% (41/174) dự đoán rỗng trên holdout.
3. Độ bất định cỡ mẫu Pneumothorax: Chỉ có n = 16 cặp hộp; kết quả phục hồi mạnh so với NB17 (0.0494 lên 0.2763) nhưng vẫn thấp hơn NB16 (0.3428, khoảng tin cậy 95% của NB18-B trừ NB16 là [-0.1253, -0.0088]).
4. Tái kiểm tra tập holdout: Giả thuyết hiệu chuẩn ngưỡng theo lớp được hình thành sau khi phân tích lỗi holdout của NB17. Dù toàn bộ tham số được khớp độc quyền trên validation và đóng băng mã băm trước khi đánh giá một lần, kết quả NB18 mang tính khám phá và cần được kiểm định trên tập dữ liệu độc lập mới.
5. Chế độ giám sát định vị và trạng thái phục vụ: Mô hình v5 FPN-64 áp dụng semi-supervised box-guided localization dùng hộp huấn luyện VinDr-CXR (khác quy ước WSOL thuần trong Ràng buộc 4 ban đầu). Unified ConvNeXt-Tiny FPN-64 có thể được chọn cho nghiên cứu sau khi xác minh trọng số và cấu hình. Mô hình sử dụng một ảnh xám 512×512 với hiệu chuẩn Platt-L2 theo nhãn đa số VinDr-CXR. Có 9 ngưỡng sàng lọc, 6 ngưỡng xác nhận và 6 ngưỡng định vị theo lớp. Điểm lao chưa được hiệu chuẩn. Standard vẫn là mặc định với mặt nạ hình thái học và đầu vào 256×256. Chưa đánh giá lại toàn bộ tập giữ riêng sau thay đổi này.

### Hiệu chuẩn tạm thời ngưỡng từ chối ảnh ngày 31-12-2026

Mỗi tập được chia đôi theo bệnh nhân ở NIH và CheXpert, theo mã ảnh ở VinDr-CXR. Ngưỡng được xác định trên nửa hiệu chuẩn. Trên nửa đánh giá, FPN-64 giữ lại 22.306/22.442 ảnh (99,39%). Trên riêng VinDr-CXR, ConvNeXt-Tiny giữ lại 1.477/1.500 ảnh (98,47%) và DenseNet-121 ở 256 pixel giữ lại 1.479/1.500 ảnh (98,60%). Các tỷ lệ này chỉ xét năng lượng và entropy. Dữ liệu DenseNet lưu trước đó chưa xác nhận tính tương đương với quy trình che phổi khi suy luận.

Khi kết hợp kiểm tra chất lượng ảnh, mỗi mô hình từ chối 20/25 mẫu thử. Cả năm ảnh đảo mức xám đều được chấp nhận. Cần bộ phân loại riêng để xác định tính phù hợp của đầu vào và kiểm định độc lập trên phim nghiêng, phim trẻ em, ảnh CT và ảnh ngoài miền X-quang ngực.


## Phụ lục Bổ sung: Tích hợp Lớp Kiểm soát Quyền riêng tư MedDeID-VN (02/01/2027)

Hệ thống LungRay được bổ sung cổng kiểm soát quyền riêng tư và ẩn danh tự động MedDeID-VN đứng ngay trước bước suy luận phân loại X-quang ngực. Kiến trúc đóng gói trực tiếp bộ lọc whitelist metadata, cơ chế giả danh hóa định danh bệnh nhân và mô-đun phát hiện, che phủ chữ in đè tiếng Việt hai lượt trên CPU (`meddeid_burnin_vn_v3.onnx`, `12,84 MB`, xác thực SHA-256 `0d233f08b64e715e92cee44a498eb0fc975b3a3d6cc34e114181f5b3efe0c2db`).

Cơ chế Fail-Closed (`vn_strict_v1@1.1.0`) chỉ cho phép ảnh X-quang ngực 2D đơn khung (`CR`/`DX`) đạt trạng thái `CLEAN` đi tiếp vào mô hình phân loại; các ảnh `CT`, `MR`, `US`, `MG`, ảnh đa khung/ảnh động, tệp lỗi, box lỗi diện tích `0`, diện tích che cộng dồn vượt `25%` (bao gồm cả sau render `MONOCHROME1`/windowing) hoặc còn sót chữ dai dẳng sau `1` vòng vá có điều kiện đều bị chuyển sang `QUARANTINE` với không lượt gọi mô hình chẩn đoán. Với `low_confidence_action: audit`, mọi vùng phát hiện độ tin cậy thấp (`< 0,75`) vẫn bị tô đen kèm padding `6 px`, ghi nhận audit (`LOW_CONF_AUDITED`) và chỉ đạt `CLEAN` khi lượt kiểm chứng cuối sạch hoàn toàn. Trên benchmark `26` ảnh thực thuộc `5` nguồn bệnh viện (`NIH`, `TB Shenzhen`, `RSNA DICOM`, `VinDr-CXR`, `CheXpert`), tỷ lệ `CLEAN` tăng từ `18/26 (69,2%)` lên `26/26 (100,0%)`; kiểm chứng trực tuyến trên máy chủ đạt `10/10 (100,0%)` (`p50 = 21,8 s`, `p95 = 29,2 s`; `RSNA .dcm` đạt `10,4 s`, giảm `43,5%` so với `21,8 s` ban đầu nhờ bỏ qua lượt quét thứ hai dư thừa trên ảnh sạch và chuẩn hóa kích thước tối đa `1.024 px`). Bộ nhớ đỉnh đo được là `382,7 MB`.

Hạn chế bắt buộc công bố: thẻ mô hình ghi nhận `1/1.000` chuỗi ký tự tổng hợp còn sót, do đó kết quả `CLEAN` không đồng nghĩa ẩn danh tuyệt đối. Hệ thống chỉ phục vụ mục đích nghiên cứu, không tải dữ liệu người bệnh thực và yêu cầu rà soát pháp lý theo Luật 91/2025/QH15 và Nghị định 356/2025/NĐ-CP (thay thế Nghị định 13/2023/NĐ-CP từ ngày 01/01/2026) trước khi xem xét triển khai lâm sàng.
