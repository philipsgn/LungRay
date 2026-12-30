"use client";

import React from "react";
import type { PaperLang } from "../data/paperData";

interface DiagramProps {
  lang: PaperLang;
}

/**
 * Fig. 1 — Stage 1 Architecture (inspired by arXiv:2509.24165v1 Fig. 1):
 * Pastel functional blocks, real X-ray thumbnail input, ConvNeXt-Tiny 4-stage pyramid,
 * Top-Down 64x64 FPN fusion, and bottom inset explaining MaskedBoxDiceFocalLoss.
 */
export function Stage1ArchitectureDiagram({ lang }: DiagramProps) {
  const isVi = lang === "vi";
  return (
    <svg
      viewBox="0 0 980 430"
      className="w-full h-auto block bg-white"
      role="img"
      aria-label={isVi ? "Sơ đồ kiến trúc Giai đoạn 1: ConvNeXt-Tiny và Multiscale FPN 64x64" : "Stage 1 architecture diagram: ConvNeXt-Tiny and Multiscale 64x64 FPN"}
    >
      <defs>
        <marker id="arr-s1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#1E293B" />
        </marker>
        <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#0F766E" />
        </marker>
      </defs>

      {/* Outer Top Stage Frame */}
      <rect x="10" y="10" width="960" height="252" rx="6" fill="#F1F5F9" stroke="#334155" strokeWidth="1.2" strokeDasharray="6 4" />
      <rect x="10" y="10" width="960" height="28" rx="6" fill="#CBD5E1" stroke="#334155" strokeWidth="1.2" />
      <text x="24" y="29" fontFamily="Georgia, serif" fontSize="13" fontWeight="700" fill="#0F172A">
        {isVi ? "Giai đoạn 1 · Mã hóa ConvNeXt-Tiny & Định vị Multiscale FPN 64×64 (v5)" : "Stage 1 · ConvNeXt-Tiny Backbone & Multiscale 64×64 FPN Localization (v5)"}
      </text>

      {/* Input X-ray thumbnail */}
      <rect x="28" y="88" width="84" height="96" rx="4" fill="#0F172A" stroke="#334155" strokeWidth="1.2" />
      <image href="/demo_samples/02_effusion_cardiomegaly.png" x="31" y="91" width="78" height="78" preserveAspectRatio="xMidYMid slice" />
      <text x="70" y="180" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#F8FAFC">512×512 CXR</text>
      <text x="70" y="200" textAnchor="middle" fontSize="9.5" fill="#334155">{isVi ? "Letterbox RGB" : "Letterbox RGB"}</text>

      {/* Encoder Stage Container */}
      <rect x="138" y="64" width="232" height="162" rx="6" fill="#DCE8F8" stroke="#1E3A5F" strokeWidth="1.2" />
      <text x="254" y="82" textAnchor="middle" fontSize="11" fontWeight="700" fill="#1E3A5F">ConvNeXt-Tiny Encoder</text>

      {[
        { x: 152, w: 46, h: 112, y: 94, lbl: "S1", ch: "96", sz: "128²", fill: "#BAE6FD" },
        { x: 206, w: 46, h: 92, y: 114, lbl: "S2", ch: "192", sz: "64²", fill: "#A5F3FC" },
        { x: 260, w: 46, h: 72, y: 134, lbl: "S3", ch: "384", sz: "32²", fill: "#99F6E4" },
        { x: 314, w: 46, h: 54, y: 152, lbl: "S4", ch: "768", sz: "16²", fill: "#A7F3D0" },
      ].map((b) => (
        <g key={b.lbl}>
          <rect x={b.x} y={b.y} width={b.w} height={b.h} rx="3" fill={b.fill} stroke="#0F766E" strokeWidth="1" />
          <text x={b.x + b.w / 2} y={b.y + 18} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#0F172A">{b.lbl}</text>
          <text x={b.x + b.w / 2} y={b.y + 32} textAnchor="middle" fontSize="8.8" fill="#334155">{b.ch}ch</text>
          <text x={b.x + b.w / 2} y={b.y + 45} textAnchor="middle" fontSize="8.5" fill="#475569">{b.sz}</text>
        </g>
      ))}
      <line x1="112" y1="136" x2="150" y2="136" stroke="#1E293B" strokeWidth="1.4" markerEnd="url(#arr-s1)" />

      {/* Top-Down FPN Fusion Block */}
      <rect x="406" y="56" width="290" height="122" rx="6" fill="#DCFCE7" stroke="#166534" strokeWidth="1.2" />
      <text x="551" y="74" textAnchor="middle" fontSize="11" fontWeight="700" fill="#166534">Top-Down Multiscale FPN (128ch)</text>

      {[
        { x: 424, lbl: "P5", sub: "16²", fill: "#FDE68A" },
        { x: 492, lbl: "P4", sub: "32²", fill: "#FCD34D" },
        { x: 560, lbl: "P3", sub: "64²", fill: "#FDBA74" },
        { x: 628, lbl: "P2↓", sub: "64²", fill: "#FB923C" },
      ].map((p, i) => (
        <g key={p.lbl}>
          <rect x={p.x} y={96} width="50" height="52" rx="4" fill={p.fill} stroke="#9A3412" strokeWidth="1" />
          <text x={p.x + 25} y={118} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#0F172A">{p.lbl}</text>
          <text x={p.x + 25} y={134} textAnchor="middle" fontSize="8.8" fill="#431407">{p.sub}</text>
          {i < 3 && (
            <>
              <line x1={p.x + 50} y1={122} x2={p.x + 66} y2={122} stroke="#1E293B" strokeWidth="1.2" markerEnd="url(#arr-s1)" />
              <text x={p.x + 58} y={113} textAnchor="middle" fontSize="8.5" fontWeight="700" fill="#166534">{i < 2 ? "↑2×" : "©"}</text>
            </>
          )}
        </g>
      ))}
      <text x="551" y="168" textAnchor="middle" fontSize="8.6" fill="#14532D">
        {isVi ? "P2: Conv3×3 s2→GN→GELU (64²) · Concat(P3,P2↓)→256ch" : "P2: Conv3×3 s2→GN→GELU (64²) · Concat(P3,P2↓)→256ch"}
      </text>

      {/* Arrows Encoder -> FPN */}
      <path d="M 175 94 L 175 50 L 653 50 L 653 94" fill="none" stroke="#0F766E" strokeWidth="1.1" strokeDasharray="4 3" markerEnd="url(#arr-teal)" />
      <path d="M 229 114 L 229 58 L 585 58 L 585 94" fill="none" stroke="#0F766E" strokeWidth="1.1" strokeDasharray="4 3" markerEnd="url(#arr-teal)" />
      <path d="M 283 134 L 283 108 L 517 108 L 517 96" fill="none" stroke="#0F766E" strokeWidth="1.1" strokeDasharray="4 3" />
      <line x1="370" y1="122" x2="422" y2="122" stroke="#1E293B" strokeWidth="1.4" markerEnd="url(#arr-s1)" />

      {/* Spatial Head Output */}
      <rect x="734" y="60" width="132" height="114" rx="6" fill="#FEF3C7" stroke="#B45309" strokeWidth="1.2" />
      <text x="800" y="79" textAnchor="middle" fontSize="10.2" fontWeight="700" fill="#92400E">Refine + Out Head</text>
      <text x="800" y="95" textAnchor="middle" fontSize="8.3" fill="#334155">1×1→GN→GELU</text>
      <text x="800" y="109" textAnchor="middle" fontSize="8.3" fill="#334155">DW3×3→1×1→GN→GELU</text>
      <text x="800" y="123" textAnchor="middle" fontSize="8.3" fill="#334155">Conv1×1 → σ(logits)</text>
      <rect x="754" y="133" width="92" height="28" rx="3" fill="#FFFBEB" stroke="#B45309" strokeWidth="1" />
      <text x="800" y="151" textAnchor="middle" fontSize="10" fontWeight="700" fill="#92400E">15 × 64 × 64</text>
      <line x1="696" y1="122" x2="732" y2="122" stroke="#1E293B" strokeWidth="1.4" markerEnd="url(#arr-s1)" />

      {/* Per-class α threshold box */}
      <rect x="886" y="76" width="68" height="82" rx="4" fill="#CCFBF1" stroke="#0F766E" strokeWidth="1.2" />
      <text x="920" y="99" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#0F766E">α_c</text>
      <text x="920" y="114" textAnchor="middle" fontSize="8.3" fill="#134E4A">{isVi ? "theo lớp" : "per-class"}</text>
      <text x="920" y="130" textAnchor="middle" fontSize="8.5" fontWeight="700" fill="#0F172A">NB18-B</text>
      <text x="920" y="145" textAnchor="middle" fontSize="8.3" fill="#0F766E">IoU 0.395</text>
      <line x1="866" y1="117" x2="884" y2="117" stroke="#1E293B" strokeWidth="1.4" markerEnd="url(#arr-s1)" />

      {/* Classification Head Branch (bottom of Stage 1) */}
      <rect x="406" y="196" width="290" height="50" rx="6" fill="#FCE7F3" stroke="#9D174D" strokeWidth="1.2" />
      <text x="551" y="217" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#831843">
        {isVi ? "Đầu phân loại 15 lớp (GAP + LayerNorm + Linear)" : "15-Class Classification Head (GAP + LayerNorm + Linear)"}
      </text>
      <text x="551" y="234" textAnchor="middle" fontSize="9.1" fill="#475569">
        {isVi ? "Logits z ∈ ℝ¹⁵ · warm-start NB16 (parity tol ≤ 1e−5)" : "Logits z ∈ ℝ¹⁵ · warm-start NB16 (parity tol ≤ 1e−5)"}
      </text>
      <path d="M 337 206 L 337 221 L 404 221" fill="none" stroke="#1E293B" strokeWidth="1.4" markerEnd="url(#arr-s1)" />
      <line x1="696" y1="221" x2="884" y2="221" stroke="#9D174D" strokeWidth="1.4" markerEnd="url(#arr-s1)" />
      <rect x="886" y="200" width="68" height="42" rx="4" fill="#FDF2F8" stroke="#9D174D" strokeWidth="1.2" />
      <text x="920" y="218" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#831843">z → GĐ2</text>
      <text x="920" y="233" textAnchor="middle" fontSize="8" fill="#475569">Platt-L2</text>

      {/* Bottom Inset Panels (like arXiv:2509.24165v1 Fig. 1 bottom detail boxes) */}
      <rect x="10" y="276" width="510" height="142" rx="6" fill="#FFEDD5" stroke="#9A3412" strokeWidth="1.2" strokeDasharray="5 3" />
      <rect x="10" y="276" width="510" height="24" rx="6" fill="#FDBA74" stroke="#9A3412" strokeWidth="1.2" />
      <text x="24" y="292" fontSize="11" fontWeight="700" fill="#431407">
        {isVi ? "Cận cảnh: Hàm mất mát MaskedBoxDiceFocalLoss (Semi-Supervised)" : "Detail: MaskedBoxDiceFocalLoss (Semi-Supervised Box-Guided)"}
      </text>
      <rect x="26" y="314" width="150" height="42" rx="4" fill="#FFFFFF" stroke="#9A3412" strokeWidth="1" />
      <text x="101" y="332" textAnchor="middle" fontSize="10" fontWeight="700" fill="#0F172A">Focal BCE (γ = 2.0)</text>
      <text x="101" y="347" textAnchor="middle" fontSize="8.8" fill="#475569">{isVi ? "Cả hộp + và hộp −" : "Positive & negative maps"}</text>
      <text x="190" y="340" textAnchor="middle" fontSize="15" fontWeight="700" fill="#9A3412">+</text>
      <rect x="206" y="314" width="150" height="42" rx="4" fill="#FFFFFF" stroke="#9A3412" strokeWidth="1" />
      <text x="281" y="332" textAnchor="middle" fontSize="10" fontWeight="700" fill="#0F172A">Soft Dice (w = 0.5)</text>
      <text x="281" y="347" textAnchor="middle" fontSize="8.8" fill="#475569">{isVi ? "Chỉ trên mẫu có hộp GT" : "Positive GT boxes only"}</text>
      <rect x="372" y="314" width="132" height="88" rx="4" fill="#FFF7ED" stroke="#C2410C" strokeWidth="1" />
      <text x="438" y="332" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#9A3412">{isVi ? "Trọng số lớp hiếm" : "Rare-Class Weights"}</text>
      <text x="382" y="350" fontSize="8.8" fill="#0F172A">• Nodule: ×2.0</text>
      <text x="382" y="365" fontSize="8.8" fill="#0F172A">• Pleural Thick.: ×2.0</text>
      <text x="382" y="380" fontSize="8.8" fill="#0F172A">• Atelectasis: ×1.5</text>
      <text x="382" y="395" fontSize="8.8" fill="#0F172A">• Pneumothorax: ×1.5</text>
      <text x="192" y="382" textAnchor="middle" fontSize="9.3" fill="#431407">
        {isVi ? "Mask = 0 cho NIH & CheXpert → gradient định vị = 0 tuyệt đối" : "box_mask = 0 for NIH & CheXpert → strictly zero spatial gradient"}
      </text>
      <text x="192" y="398" textAnchor="middle" fontSize="8.8" fill="#7C2D12">
        {isVi ? "Không rò rỉ nhãn vị trí giả sang nguồn không có hộp" : "Prevents fabricated box gradients on image-level datasets"}
      </text>

      {/* Legend / Notation Inset */}
      <rect x="536" y="276" width="434" height="142" rx="6" fill="#F8FAFC" stroke="#475569" strokeWidth="1.2" strokeDasharray="5 3" />
      <rect x="536" y="276" width="434" height="24" rx="6" fill="#E2E8F0" stroke="#475569" strokeWidth="1.2" />
      <text x="550" y="292" fontSize="11" fontWeight="700" fill="#0F172A">
        {isVi ? "Cận cảnh: Ký hiệu & Kiểm soát Chống Tụt Phân loại" : "Detail: Operators & Cross-Source Regression Guard"}
      </text>
      <text x="554" y="324" fontSize="9.5" fill="#0F172A">©  {isVi ? "Nối kênh Concat(P3, P2↓) → 256ch (P4/P5 dùng cộng)" : "Concat(P3, P2↓) → 256ch (P4/P5 use addition)"}</text>
      <text x="554" y="344" fontSize="9.5" fill="#0F172A">↑2× {isVi ? "Nội suy song tuyến tăng gấp đôi độ phân giải" : "Bilinear Upsampling (2× resolution)"}</text>
      <text x="554" y="364" fontSize="9.5" fill="#0F172A">α_c {isVi ? "Ngưỡng hộp theo lớp (Validation-only, rỗng ≤10%)" : "Per-class box cutoff (Val-only, empty ≤10%)"}</text>
      <rect x="554" y="376" width="398" height="28" rx="4" fill="#FFFFFF" stroke="#0F766E" strokeWidth="1" />
      <text x="753" y="394" textAnchor="middle" fontSize="9.1" fontWeight="700" fill="#0F766E">
        {isVi ? "Guard Stage 2: Δ macro AUROC ≥ −0.005 trên VinDr / NIH / CheXpert" : "Stage 2 Guard: Δ macro AUROC ≥ −0.005 on VinDr / NIH / CheXpert"}
      </text>
    </svg>
  );
}

/**
 * Fig. 2 — Stage 2 Safety, Calibration & Corrective RAG Pipeline (inspired by arXiv:2509.24165v1 Fig. 2):
 * Platt-L2 -> Triage/Confirm, Helmholtz Free-Energy OOD decision diamond,
 * Corrective RAG over 16 versioned Markdown docs, and SHA-256 v2 HITL audit chain.
 */
export function Stage2SafetyRagDiagram({ lang }: DiagramProps) {
  const isVi = lang === "vi";
  return (
    <svg
      viewBox="0 0 980 315"
      className="w-full h-auto block bg-white"
      role="img"
      aria-label={isVi ? "Sơ đồ Giai đoạn 2: Hiệu chuẩn Platt-L2, Cổng OOD và Corrective RAG" : "Stage 2 diagram: Platt-L2 calibration, OOD gate, and Corrective RAG"}
    >
      <defs>
        <marker id="arr-s2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#1E293B" />
        </marker>
        <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#991B1B" />
        </marker>
      </defs>

      {/* Top Frame: Safety & Calibration Gate */}
      <rect x="10" y="10" width="960" height="148" rx="6" fill="#F1F5F9" stroke="#334155" strokeWidth="1.2" strokeDasharray="6 4" />
      <rect x="10" y="10" width="960" height="26" rx="6" fill="#CBD5E1" stroke="#334155" strokeWidth="1.2" />
      <text x="24" y="28" fontFamily="Georgia, serif" fontSize="13" fontWeight="700" fill="#0F172A">
        {isVi ? "Giai đoạn 2 · Hiệu chuẩn Platt-L2, Khóa An toàn OOD & Điều phối Ngưỡng Kép" : "Stage 2 · Platt-L2 Calibration, OOD Fail-Safe Gate & Dual Operating Points"}
      </text>

      {/* Raw Logits */}
      <rect x="28" y="64" width="118" height="62" rx="5" fill="#FDF2F8" stroke="#9D174D" strokeWidth="1.2" />
      <text x="87" y="88" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#831843">Logits z ∈ ℝ¹⁵</text>
      <text x="87" y="105" textAnchor="middle" fontSize="8.8" fill="#475569">Free-Energy E(z)</text>
      <text x="87" y="118" textAnchor="middle" fontSize="8.2" fill="#64748B">{isVi ? "từ Giai đoạn 1" : "from Stage 1"}</text>

      {/* Decision Diamond (inspired by Fig 2 'Is D Correct?') */}
      <polygon points="248,50 326,95 248,140 170,95" fill="#FFFFFF" stroke="#0F172A" strokeWidth="1.4" strokeDasharray="4 3" />
      <text x="248" y="91" textAnchor="middle" fontSize="10" fontWeight="700" fill="#0F172A">OOD Gate</text>
      <text x="248" y="106" textAnchor="middle" fontSize="9.2" fill="#334155">{isVi ? "Ảnh hợp lệ?" : "In-Dist?"}</text>
      <line x1="146" y1="95" x2="168" y2="95" stroke="#1E293B" strokeWidth="1.4" markerEnd="url(#arr-s2)" />

      {/* REJECT path -> BLOCKED_OOD */}
      <line x1="248" y1="140" x2="248" y2="178" stroke="#991B1B" strokeWidth="1.5" strokeDasharray="4 3" markerEnd="url(#arr-red)" />
      <text x="260" y="170" fontSize="8.8" fontWeight="700" fill="#991B1B">REJECT</text>

      {/* ACCEPT path -> Platt-L2 */}
      <line x1="326" y1="95" x2="366" y2="95" stroke="#1E293B" strokeWidth="1.4" markerEnd="url(#arr-s2)" />
      <text x="345" y="86" textAnchor="middle" fontSize="8.5" fontWeight="700" fill="#0F766E">OK</text>

      <rect x="368" y="64" width="144" height="62" rx="5" fill="#CCFBF1" stroke="#0F766E" strokeWidth="1.2" />
      <text x="440" y="86" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#115E59">Platt-L2 (λ = 0.05)</text>
      <text x="440" y="103" textAnchor="middle" fontSize="9" fill="#0F172A">p = σ(a·z + b), a &gt; 0</text>
      <text x="440" y="118" textAnchor="middle" fontSize="8.4" fill="#134E4A">{isVi ? "Giảm 44–69% ECE" : "−44 to 69% ECE"}</text>

      {/* Triage / Confirm */}
      <rect x="540" y="58" width="186" height="74" rx="5" fill="#DBEAFE" stroke="#1E3A5F" strokeWidth="1.2" />
      <text x="633" y="77" textAnchor="middle" fontSize="10.2" fontWeight="700" fill="#1E3A5F">Triage / Confirm (Val OOF)</text>
      <text x="633" y="92" textAnchor="middle" fontSize="8.3" fill="#334155">T: Rec≥0.90 · C: PPV≥0.70</text>
      <text x="633" y="105" textAnchor="middle" fontSize="8.3" fill="#334155">Spec≥0.98 · pos≥20 · C≥T</text>
      <text x="633" y="120" textAnchor="middle" fontSize="7.9" fill="#475569">{isVi ? "Thiếu→null · Nodule C PPV 0.375" : "Unmet→null · Nodule C PPV 0.375"}</text>
      <line x1="512" y1="95" x2="538" y2="95" stroke="#1E293B" strokeWidth="1.4" markerEnd="url(#arr-s2)" />

      {/* XAI Guardrail */}
      <rect x="756" y="64" width="194" height="62" rx="5" fill="#FEF3C7" stroke="#B45309" strokeWidth="1.2" />
      <text x="853" y="86" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#92400E">XAI In-Lung Guardrail</text>
      <text x="853" y="103" textAnchor="middle" fontSize="8.8" fill="#334155">{isVi ? "Năng lượng phổi ∈ [0.80, 1.0]" : "Lung energy ∈ [0.80, 1.0]"}</text>
      <text x="853" y="118" textAnchor="middle" fontSize="8.3" fill="#78350F">{isVi ? "Khớp SHA-256 ảnh /explain" : "SHA-256 bound to /explain"}</text>
      <line x1="726" y1="95" x2="754" y2="95" stroke="#1E293B" strokeWidth="1.4" markerEnd="url(#arr-s2)" />

      {/* Bottom Frame: RAG & Durable Audit Chain */}
      <rect x="10" y="170" width="960" height="134" rx="6" fill="#FAF5FF" stroke="#581C87" strokeWidth="1.2" />
      <rect x="10" y="170" width="960" height="24" rx="6" fill="#E9D5FF" stroke="#581C87" strokeWidth="1.2" />
      <text x="24" y="186" fontFamily="Georgia, serif" fontSize="12" fontWeight="700" fill="#3B0764">
        {isVi ? "Corrective Clinical RAG, Kho tri thức 16 Markdown & Chuỗi Kiểm toán Bền vững (Milestones 1–3)" : "Corrective Clinical RAG, 16 Versioned Markdown Guidelines & Durable Audit Chain (Milestones 1–3)"}
      </text>

      {/* BLOCKED_OOD box */}
      <rect x="166" y="212" width="164" height="68" rx="5" fill="#FEE2E2" stroke="#991B1B" strokeWidth="1.3" />
      <text x="248" y="236" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#991B1B">BLOCKED_OOD</text>
      <text x="248" y="253" textAnchor="middle" fontSize="8.8" fill="#7F1D1D">{isVi ? "0 thẻ · 0 trích dẫn · 0 chunks" : "0 cards · 0 citations · 0 chunks"}</text>
      <text x="248" y="268" textAnchor="middle" fontSize="8.2" fill="#991B1B">{isVi ? "Khóa theo study_id backend" : "Locked by persisted study_id"}</text>

      {/* KB Box */}
      <rect x="356" y="210" width="184" height="72" rx="5" fill="#FFFFFF" stroke="#581C87" strokeWidth="1.2" />
      <text x="448" y="230" textAnchor="middle" fontSize="9.8" fontWeight="700" fill="#3B0764">16 Markdown Guidelines</text>
      <text x="448" y="246" textAnchor="middle" fontSize="8.2" fill="#334155">Online: BM25 + TF-IDF RRF</text>
      <text x="448" y="261" textAnchor="middle" fontSize="8.0" fill="#64748B">Ingest: 384D SQL (idempotent)</text>
      <text x="448" y="274" textAnchor="middle" fontSize="7.7" fill="#64748B">chunk_sha256 verified</text>

      {/* Verifier Box */}
      <rect x="562" y="210" width="186" height="72" rx="5" fill="#ECFDF5" stroke="#0F766E" strokeWidth="1.2" />
      <text x="655" y="229" textAnchor="middle" fontSize="9.6" fontWeight="700" fill="#065F46">Citation Verifier (Offline)</text>
      <text x="655" y="245" textAnchor="middle" fontSize="7.9" fill="#334155">40 golden (36 ret): R@3 1.00, CP 0.90</text>
      <text x="655" y="260" textAnchor="middle" fontSize="7.9" fill="#334155">24 adv (5 ret): R@3 0.90, CP 1.00</text>
      <text x="655" y="274" textAnchor="middle" fontSize="7.6" fill="#475569">Deterministic lexical retriever</text>
      <line x1="540" y1="246" x2="560" y2="246" stroke="#1E293B" strokeWidth="1.4" markerEnd="url(#arr-s2)" />

      {/* HITL Audit Chain */}
      <rect x="770" y="210" width="180" height="72" rx="5" fill="#E0E7FF" stroke="#1E3A5F" strokeWidth="1.2" />
      <text x="860" y="234" textAnchor="middle" fontSize="10" fontWeight="700" fill="#1E3A5F">HITL · SQLAlchemy/Alembic</text>
      <text x="860" y="250" textAnchor="middle" fontSize="8.8" fill="#334155">SHA-256 v2 Audit Chain</text>
      <text x="860" y="266" textAnchor="middle" fontSize="8.2" fill="#475569">Server-bound RBAC · Telemetry</text>
      <line x1="748" y1="246" x2="768" y2="246" stroke="#1E293B" strokeWidth="1.4" markerEnd="url(#arr-s2)" />
      <path d="M 853 126 L 853 210" fill="none" stroke="#1E3A5F" strokeWidth="1.2" strokeDasharray="4 3" markerEnd="url(#arr-s2)" />

      {/* Left Label inside Bottom */}
      <rect x="28" y="212" width="118" height="68" rx="5" fill="#F1F5F9" stroke="#64748B" strokeWidth="1" />
      <text x="87" y="238" textAnchor="middle" fontSize="9.6" fontWeight="700" fill="#0F172A">FastAPI + SQL</text>
      <text x="87" y="254" textAnchor="middle" fontSize="8.5" fill="#475569">6 ORM tables</text>
      <text x="87" y="268" textAnchor="middle" fontSize="8.2" fill="#64748B">X-Request-ID</text>
    </svg>
  );
}
