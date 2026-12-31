import { NIH_THRESHOLDS, resolveOperatingThreshold } from "./pacsUtils";
import type { OperatingMode, PredictionResponse } from "../types";
import type { Locale } from "./locale";

export type SummaryTab = "viewport" | "findings" | "report" | "rag";
export type SummaryTone = "safe" | "caution" | "locked" | "idle";

export interface PlainSummaryResult {
  tone: SummaryTone;
  title: string;
  text: string;
}

const RETIRED_RE = /covid|head_c|sars-?cov/i;

export const PLAIN_DISEASE_NAMES: Record<string, { vi: string; en: string }> = {
  Atelectasis: { vi: "xẹp một phần nhu mô phổi", en: "partial lung collapse (atelectasis)" },
  Cardiomegaly: { vi: "bóng tim to", en: "enlarged heart silhouette (cardiomegaly)" },
  Effusion: { vi: "tràn dịch màng phổi", en: "fluid around the lung (effusion)" },
  Infiltration: { vi: "vùng mờ nhu mô phổi", en: "hazy lung opacity (infiltration)" },
  Mass: { vi: "khối mờ ở phổi", en: "lung mass" },
  Nodule: { vi: "nốt mờ nhỏ ở phổi", en: "small lung nodule" },
  Pneumonia: { vi: "dấu hiệu viêm phổi", en: "pneumonia pattern" },
  Pneumothorax: { vi: "tràn khí màng phổi", en: "air around the lung (pneumothorax)" },
  Consolidation: { vi: "đông đặc nhu mô phổi", en: "dense lung consolidation" },
  Edema: { vi: "phù phổi", en: "fluid in the lung tissue (edema)" },
  Emphysema: { vi: "khí phế thũng", en: "emphysema" },
  Fibrosis: { vi: "xơ phổi", en: "lung scarring (fibrosis)" },
  Pleural_Thickening: { vi: "dày màng phổi", en: "pleural thickening" },
  Hernia: { vi: "thoát vị hoành", en: "diaphragmatic hernia" },
  Tuberculosis: { vi: "dấu hiệu nghi lao phổi", en: "tuberculosis screening signal" },
};

export function plainDiseaseLabel(id: string | undefined | null, locale: Locale): string {
  if (!id || RETIRED_RE.test(id)) return locale === "vi" ? "vùng đang kiểm tra" : "selected finding";
  const normalized = id.trim();
  const entry = PLAIN_DISEASE_NAMES[normalized] ?? PLAIN_DISEASE_NAMES[normalized.replace(/\s+/g, "_")];
  if (entry) return locale === "vi" ? entry.vi : entry.en;
  return normalized.replace(/_/g, " ").toLowerCase();
}

function isCaseSafe(prediction: PredictionResponse | null | undefined): boolean {
  return Boolean(
    prediction &&
    prediction.safety?.decision === "ACCEPT" &&
    prediction.safety?.is_safe === true &&
    prediction.inference_source !== "unavailable"
  );
}

export function collectPositivePlainFindings(
  prediction: PredictionResponse | null | undefined,
  fallbackThresholds: Record<string, number> = NIH_THRESHOLDS,
  mode: OperatingMode = "confirm",
  locale: Locale = "vi"
): string[] {
  if (!isCaseSafe(prediction) || !prediction) return [];
  const scored: { label: string; score: number }[] = [];

  if (prediction.head_a_prediction) {
    for (const [id, score] of Object.entries(prediction.head_a_prediction)) {
      if (RETIRED_RE.test(id)) continue;
      if (typeof score !== "number" || !Number.isFinite(score) || score < 0 || score > 1) continue;
      const cutoff = resolveOperatingThreshold(id, mode, prediction, fallbackThresholds);
      if (Number.isFinite(cutoff) && score >= cutoff) {
        scored.push({ label: plainDiseaseLabel(id, locale), score });
      }
    }
  }

  const tb = prediction.head_b_tb_screening;
  if (
    tb &&
    tb.fitted !== false &&
    tb.is_positive === true &&
    typeof tb.tb_probability === "number" &&
    Number.isFinite(tb.tb_probability) &&
    typeof tb.threshold === "number" &&
    Number.isFinite(tb.threshold)
  ) {
    scored.push({ label: plainDiseaseLabel("Tuberculosis", locale), score: tb.tb_probability });
  }

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, 3).map((item) => item.label);
}

function formatList(items: string[], locale: Locale): string {
  if (items.length <= 1) return items[0] ?? "";
  if (items.length === 2) return locale === "vi" ? `${items[0]} và ${items[1]}` : `${items[0]} and ${items[1]}`;
  const head = items.slice(0, -1).join(", ");
  const tail = items[items.length - 1];
  return locale === "vi" ? `${head} và ${tail}` : `${head}, and ${tail}`;
}

function isValidRatio(value: number | null | undefined): boolean {
  return value === undefined || value === null || (typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1);
}

function summarizeCoverage(
  prediction: PredictionResponse,
  fallbackThresholds: Record<string, number>,
  mode: OperatingMode
): { evaluatedCount: number; skippedCount: number } {
  let evaluatedCount = 0;
  let skippedCount = 0;
  const preds = prediction.head_a_prediction;
  if (preds && typeof preds === "object") {
    for (const [id, score] of Object.entries(preds)) {
      if (RETIRED_RE.test(id)) continue;
      if (typeof score !== "number" || !Number.isFinite(score) || score < 0 || score > 1) {
        skippedCount += 1;
        continue;
      }
      const cutoff = resolveOperatingThreshold(id, mode, prediction, fallbackThresholds);
      if (Number.isFinite(cutoff)) evaluatedCount += 1;
      else skippedCount += 1;
    }
  }
  const tb = prediction.head_b_tb_screening;
  if (tb) {
    const validTb =
      tb.fitted !== false &&
      typeof tb.tb_probability === "number" &&
      Number.isFinite(tb.tb_probability) &&
      typeof tb.threshold === "number" &&
      Number.isFinite(tb.threshold);
    if (validTb) evaluatedCount += 1;
    else skippedCount += 1;
  }
  return { evaluatedCount, skippedCount };
}

export interface PlainSummaryContext {
  prediction: PredictionResponse | null;
  locale: Locale;
  operatingMode?: OperatingMode;
  selectedDiseaseName?: string;
  isExplaining?: boolean;
  auditPass?: boolean | null;
  inLungRatio?: number | null;
  maskWarning?: string;
  noActivation?: boolean;
  withheldReason?: string | null;
  canShowImpression?: boolean;
  fallbackThresholds?: Record<string, number>;
}

export function buildTabSummary(tab: SummaryTab, ctx: PlainSummaryContext): PlainSummaryResult {
  const { prediction, locale } = ctx;
  const vi = locale === "vi";
  const t = (viText: string, enText: string) => (vi ? viText : enText);

  if (!prediction) {
    return {
      tone: "idle",
      title: t("Hướng dẫn nhanh", "Quick guide"),
      text: t(
        "Hãy chọn một ảnh X-quang ngực rồi bấm phân tích để xem phần tóm tắt dễ hiểu cùng các chi tiết chuyên môn bên dưới.",
        "Select a chest X-ray and run analysis to see a clear plain-language takeaway alongside the detailed metrics below."
      ),
    };
  }

  if (!isCaseSafe(prediction)) {
    const lockedByTab: Record<SummaryTab, string> = {
      viewport: t(
        "Ảnh này chưa vượt qua bước kiểm tra an toàn nên hệ thống tạm khóa bản đồ vùng nghi ngờ. Bạn nên kiểm tra lại chất lượng phim gốc hoặc trao đổi trực tiếp với bác sĩ.",
        "This image did not pass safety verification, so the highlight overlay is locked. Please check the original scan quality or consult a physician directly."
      ),
      findings: t(
        "Hệ thống tạm dừng liệt kê dấu hiệu bệnh vì ảnh chưa đạt chuẩn kiểm tra an toàn. Điều này không có nghĩa là phim bình thường — vui lòng xem phim gốc cùng bác sĩ.",
        "Automated findings are paused because this scan did not pass safety checks. This does not mean the scan is normal — please review the original film with a clinician."
      ),
      report: t(
        "Bản kết luận tự động đang được tạm khóa để đảm bảo an toàn vì ảnh chưa đạt kiểm tra đầu vào. Bác sĩ cần đọc trực tiếp phim X-quang gốc thay cho bản tóm tắt tự động.",
        "The automated summary is locked for safety because the input did not pass verification. A clinician should read the original radiograph directly."
      ),
      rag: t(
        "Tài liệu tham khảo theo ca đang tạm khóa vì ảnh chưa vượt qua kiểm tra an toàn. Hãy thử lại với phim X-quang ngực thẳng rõ nét hơn.",
        "Case-grounded references are locked because this scan did not pass safety verification. Please retry with a clear frontal chest X-ray."
      ),
    };
    return {
      tone: "locked",
      title: t("Tạm khóa để đảm bảo an toàn", "Paused for safety"),
      text: lockedByTab[tab],
    };
  }

  const mode = ctx.operatingMode ?? "confirm";
  const fallback = ctx.fallbackThresholds ?? NIH_THRESHOLDS;
  const positives = collectPositivePlainFindings(prediction, fallback, mode, locale);
  const { evaluatedCount, skippedCount } = summarizeCoverage(prediction, fallback, mode);
  const findingText = formatList(positives, locale);

  if (tab === "viewport") {
    if (ctx.isExplaining) {
      return {
        tone: "idle",
        title: t("Đang làm nổi bật vùng cần xem", "Preparing visual highlight"),
        text: t(
          "Hệ thống đang khoanh vùng những vị trí mô hình chú ý nhất trên phim để bạn và bác sĩ dễ đối chiếu.",
          "The system is highlighting the regions the model focuses on so you and your doctor can inspect them side by side."
        ),
      };
    }
    const target = plainDiseaseLabel(ctx.selectedDiseaseName, locale);
    if (!isValidRatio(ctx.inLungRatio) || ctx.auditPass === false || Boolean(ctx.maskWarning) || ctx.noActivation) {
      return {
        tone: "caution",
        title: t("Cần xem kỹ phim gốc", "Inspect the original film"),
        text: t(
          `Bản đồ màu khi kiểm tra ${target} chưa tập trung rõ trong vùng phổi hoặc dữ liệu kiểm tra vùng chưa hợp lệ. Bạn nên đối chiếu trực tiếp trên ảnh gốc và không dựa riêng vào lớp màu này.`,
          `The highlight map for ${target} did not focus clearly inside the lung field or focus data is invalid. Please review the original radiograph directly rather than relying on the overlay alone.`
        ),
      };
    }
    if (ctx.auditPass !== true) {
      return {
        tone: "caution",
        title: t("Bản đồ tham khảo chưa xác nhận vùng tập trung", "Focus check pending"),
        text: t(
          `Vùng màu đang minh họa vị trí mô hình chú ý khi kiểm tra ${target}, nhưng bước kiểm tra độ tập trung trong phổi chưa xác nhận xong. Hãy luôn đối chiếu trực tiếp với phim gốc.`,
          `The overlay illustrates where the model looks when checking ${target}, though the lung-focus check is not yet confirmed. Always compare directly with the original film.`
        ),
      };
    }
    return {
      tone: "safe",
      title: t("Cách đọc nhanh vùng màu", "How to read this view"),
      text: t(
        `Vùng màu sáng cho biết nơi mô hình chú ý khi kiểm tra ${target} — không phải chẩn đoán khẳng định. Kéo thanh độ đậm hoặc chia đôi màn hình để so sánh trực tiếp với phim gốc.`,
        `Highlighted areas show where the model focused when checking ${target}, not a confirmed diagnosis. Use the opacity slider or split view to compare directly with the original film.`
      ),
    };
  }

  if (tab === "findings") {
    if (evaluatedCount === 0) {
      return {
        tone: "caution",
        title: t("Chưa đủ dữ liệu để tóm tắt", "Insufficient data to summarize"),
        text: t(
          "Các chỉ số hoặc ngưỡng đánh giá cho ca này hiện chưa đầy đủ. Vui lòng xem trực tiếp phim gốc cùng bác sĩ chuyên khoa.",
          "Scores or decision cutoffs are incomplete for this study. Please review the original radiograph directly with a specialist."
        ),
      };
    }
    const partialNote = skippedCount > 0
      ? t(
          " Một số mục chưa có ngưỡng đánh giá riêng nên cần bác sĩ xem thêm trực tiếp.",
          " Some items do not have an active cutoff yet and require direct physician review."
        )
      : "";
    if (positives.length > 0) {
      return {
        tone: "caution",
        title: t("Tóm tắt dấu hiệu nổi bật", "Key signal summary"),
        text: t(
          `Ở chế độ ${mode === "triage" ? "sàng lọc" : "xác nhận"}, hệ thống ghi nhận tín hiệu cần chú ý ở ${findingText}; các dấu hiệu đã có ngưỡng còn lại hiện chưa vượt ngưỡng. Đây chỉ là gợi ý ban đầu — hãy bấm vào từng thẻ để xem vị trí trên phim và trao đổi cùng bác sĩ.`,
          `In ${mode} view, the system flags signals worth reviewing for ${findingText}; the remaining evaluated items are below cutoff. These are preliminary cues — click any card to inspect its region and discuss with a doctor.`
        ) + partialNote,
      };
    }
    if (skippedCount > 0) {
      return {
        tone: "caution",
        title: t("Tóm tắt dấu hiệu nổi bật", "Key signal summary"),
        text: t(
          `Ở chế độ ${mode === "triage" ? "sàng lọc" : "xác nhận"}, các mục đã có ngưỡng chưa ghi nhận tín hiệu vượt ngưỡng.` ,
          `In ${mode} view, evaluated items with active cutoffs did not cross the threshold.`
        ) + partialNote,
      };
    }
    return {
      tone: "safe",
      title: t("Tóm tắt dấu hiệu nổi bật", "Key signal summary"),
      text: t(
        `Ở chế độ ${mode === "triage" ? "sàng lọc" : "xác nhận"}, hệ thống chưa ghi nhận dấu hiệu bất thường nổi bật nào vượt ngưỡng. Tuy nhiên công cụ hỗ trợ không thay thế thăm khám — nếu bạn vẫn có triệu chứng, hãy hỏi ý kiến bác sĩ.`,
        `In ${mode} view, no screening signal crossed the cutoff on this film. Automated review never replaces clinical evaluation — if you still have symptoms, please consult a doctor.`
      ),
    };
  }

  if (tab === "report") {
    if (ctx.isExplaining) {
      return {
        tone: "idle",
        title: t("Đang cập nhật bản tóm tắt", "Updating summary"),
        text: t(
          "Hệ thống đang hoàn thiện bản đồ vùng chú ý trước khi chốt tóm tắt cho bản báo cáo này.",
          "The system is finishing the visual highlight before finalizing the summary for this report."
        ),
      };
    }
    const reportBlocked =
      prediction.report?.is_blocked !== false || prediction.report?.status !== "GENERATED";
    if (ctx.withheldReason || ctx.canShowImpression === false || reportBlocked) {
      return {
        tone: "caution",
        title: t("Chưa tự động đưa ra kết luận", "Automated conclusion withheld"),
        text: t(
          "Bản kết luận tự động đang được tạm giữ vì vùng chú ý hoặc trạng thái báo cáo chưa đủ điều kiện xác nhận. Bác sĩ nên xem trực tiếp phim gốc trước khi nhận định.",
          "The automated impression is withheld because focus verification or report clearance is incomplete. A clinician should inspect the original film before drawing conclusions."
        ),
      };
    }
    if (evaluatedCount === 0) {
      return {
        tone: "caution",
        title: t("Chưa đủ dữ liệu để kết luận ngắn", "Insufficient data for takeaway"),
        text: t(
          "Ca này chưa đủ dữ liệu điểm số hoặc ngưỡng đánh giá để tạo câu tóm tắt ngắn gọn. Vui lòng xem chi tiết bên dưới cùng bác sĩ.",
          "This study lacks complete scores or cutoffs for a plain-language takeaway. Please review the details below with a clinician."
        ),
      };
    }
    if (positives.length > 0) {
      return {
        tone: "caution",
        title: t("Kết luận ngắn gọn dễ hiểu", "Plain-language takeaway"),
        text: t(
          `Phim này có tín hiệu gợi ý cần bác sĩ xem thêm ở ${findingText}. Bạn có thể mang bản tham khảo và phim X-quang gốc khi đi khám; kết luận cuối cùng luôn do bác sĩ chuyên khoa quyết định.`,
          `This film shows signals worth physician review for ${findingText}. You can bring this reference sheet and original radiograph to your appointment; final diagnosis always belongs to your doctor.`
        ),
      };
    }
    if (skippedCount > 0) {
      return {
        tone: "caution",
        title: t("Kết luận ngắn gọn dễ hiểu", "Plain-language takeaway"),
        text: t(
          "Các mục đã có ngưỡng hiện chưa vượt ngưỡng cảnh báo, nhưng một số mục chưa có ngưỡng riêng nên cần bác sĩ đối chiếu trực tiếp phim gốc.",
          "Evaluated items with active cutoffs are below threshold, but some items lack an active cutoff and require direct review of the original radiograph."
        ),
      };
    }
    return {
      tone: "safe",
      title: t("Kết luận ngắn gọn dễ hiểu", "Plain-language takeaway"),
      text: t(
        "Hiện chưa thấy dấu hiệu bất thường nổi bật vượt ngưỡng trong bản đọc tham khảo này. Bạn vẫn nên lưu phim gốc để bác sĩ đối chiếu khi khám định kỳ hoặc khi có triệu chứng khó chịu.",
        "No prominent screening signal crossed the cutoff in this reference summary. Keep your original radiograph for your doctor to review during routine care or if symptoms persist."
      ),
    };
  }

  // tab === "rag"
  if (!isValidRatio(ctx.inLungRatio)) {
    return {
      tone: "locked",
      title: t("Tạm khóa để đảm bảo an toàn", "Paused for safety"),
      text: t(
        "Tài liệu tham khảo theo ca đang tạm khóa vì dữ liệu kiểm tra vùng phổi không hợp lệ. Vui lòng phân tích lại ca bệnh trước khi tra cứu.",
        "Case-grounded references are locked because the lung-focus audit value is invalid. Please rerun the study before querying references."
      ),
    };
  }
  const topic = positives.length > 0
    ? findingText
    : plainDiseaseLabel(ctx.selectedDiseaseName, locale);
  return {
    tone: "safe",
    title: t("Tài liệu này giúp ích gì?", "What these references cover"),
    text: t(
      `Phần dưới tổng hợp các đoạn trích y khoa đáng tin cậy liên quan tới ${topic}, giữ nguyên văn nguồn để bác sĩ và người bệnh cùng đối chiếu dễ dàng. Đây là thông tin nền tảng, không phải phác đồ điều trị cá nhân.`,
      `Below are verbatim medical reference extracts related to ${topic}, preserved in their original wording so doctors and patients can check trusted context together. This is background information, not personalized treatment advice.`
    ),
  };
}
