"""Audit RSNA Pneumonia vs NIH ChestX-ray14 split overlap.

RSNA Pneumonia Detection is a subset drawn from NIH ChestX-ray14. Any patient
or image shared between NIH training splits and RSNA evaluation renders RSNA
IoU/classification scores non-external.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _pick_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {col.strip().lower(): col for col in fieldnames}
    for name in candidates:
        if name in lower_map:
            return lower_map[name]
    return None


def _normalize_id(val: Any) -> str:
    text = str(val or "").strip()
    if text.lower().endswith((".png", ".jpg", ".jpeg", ".dcm")):
        text = text.rsplit(".", 1)[0]
    return text.lower()


def load_nih_splits(splits_csv: Path | str) -> list[dict[str, str]]:
    path = Path(splits_csv)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        img_col = _pick_column(fields, ("image index", "image_id", "filename", "image", "img_id"))
        pat_col = _pick_column(fields, ("patient id", "patient_id", "patientid"))
        split_col = _pick_column(fields, ("split", "subset", "fold"))
        if not img_col or not split_col:
            raise ValueError(f"Missing required image/split columns in {path}: {fields}")
        rows: list[dict[str, str]] = []
        for row in reader:
            rows.append(
                {
                    "image_id": _normalize_id(row.get(img_col, "")),
                    "patient_id": str(row.get(pat_col, "")).strip() if pat_col else "",
                    "split": str(row.get(split_col, "")).strip().lower(),
                }
            )
    return rows


def load_rsna_mapping(rsna_csv: Path | str, mapping_csv: Path | str | None = None) -> list[dict[str, str]]:
    path = Path(rsna_csv)
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rsna_col = _pick_column(fields, ("patientid", "patient_id", "rsna_id", "image_id"))
        nih_img_col = _pick_column(fields, ("nih_image", "image index", "nih_image_id"))
        nih_pat_col = _pick_column(fields, ("nih_patient_id", "patient id"))
        if not rsna_col:
            raise ValueError(f"Missing RSNA patientId column in {path}: {fields}")
        for row in reader:
            rows.append(
                {
                    "rsna_id": _normalize_id(row.get(rsna_col, "")),
                    "nih_image_id": _normalize_id(row.get(nih_img_col, "")) if nih_img_col else "",
                    "nih_patient_id": str(row.get(nih_pat_col, "")).strip() if nih_pat_col else "",
                }
            )

    if mapping_csv is not None:
        mpath = Path(mapping_csv)
        lookup: dict[str, tuple[str, str]] = {}
        with mpath.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or [])
            m_rsna = _pick_column(fields, ("patientid", "rsna_id", "rsna_patient_id"))
            m_img = _pick_column(fields, ("nih_image", "image index", "nih_image_id", "orig_image"))
            m_pat = _pick_column(fields, ("nih_patient_id", "patient id", "orig_patient_id"))
            if not m_rsna or (not m_img and not m_pat):
                raise ValueError(f"Mapping CSV {mpath} lacks RSNA/NIH bridge columns: {fields}")
            for row in reader:
                key = _normalize_id(row.get(m_rsna, ""))
                lookup[key] = (
                    _normalize_id(row.get(m_img, "")) if m_img else "",
                    str(row.get(m_pat, "")).strip() if m_pat else "",
                )
        for item in rows:
            if item["rsna_id"] in lookup:
                mapped_img, mapped_pat = lookup[item["rsna_id"]]
                if mapped_img:
                    item["nih_image_id"] = mapped_img
                if mapped_pat:
                    item["nih_patient_id"] = mapped_pat

    return rows


def compute_rsna_nih_overlap(
    nih_rows: list[dict[str, str]],
    rsna_rows: list[dict[str, str]],
    sample_limit: int = 20,
) -> dict[str, Any]:
    by_split_imgs: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    by_split_pats: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    img_to_pat: dict[str, str] = {}

    for row in nih_rows:
        sp = row.get("split", "")
        if sp in ("validation", "dev"):
            sp = "val"
        if sp not in by_split_imgs:
            by_split_imgs[sp] = set()
            by_split_pats[sp] = set()
        img_id = _normalize_id(row.get("image_id", ""))
        pat_id = str(row.get("patient_id", "")).strip()
        if img_id:
            by_split_imgs[sp].add(img_id)
            if pat_id:
                img_to_pat[img_id] = pat_id
        if pat_id:
            by_split_pats[sp].add(pat_id)

    rsna_img_candidates: set[str] = set()
    rsna_pat_candidates: set[str] = set()
    unresolved = set()
    unique_ids = set()
    for row in rsna_rows:
        nih_img = _normalize_id(row.get("nih_image_id", ""))
        raw_id = _normalize_id(row.get("rsna_id", ""))
        if nih_img:
            rsna_img_candidates.add(nih_img)
            if nih_img in img_to_pat:
                rsna_pat_candidates.add(img_to_pat[nih_img])
        elif raw_id:
            rsna_img_candidates.add(raw_id)
            if raw_id in img_to_pat:
                rsna_pat_candidates.add(img_to_pat[raw_id])
        nih_pat = str(row.get("nih_patient_id", "")).strip()
        unique_ids.add(raw_id)
        if nih_pat:
            rsna_pat_candidates.add(nih_pat)
        elif (nih_img or raw_id) not in img_to_pat:
            unresolved.add(raw_id)

    split_summary: dict[str, dict[str, Any]] = {}
    for sp in ("train", "val", "test"):
        img_hits = sorted(rsna_img_candidates & by_split_imgs.get(sp, set()))
        pat_hits = sorted(rsna_pat_candidates & by_split_pats.get(sp, set()))
        denom = len(rsna_img_candidates) or 1
        split_summary[sp] = {
            "overlap_images": len(img_hits),
            "overlap_image_rate": round(len(img_hits) / denom, 6),
            "overlap_patients": len(pat_hits),
            "sample_image_ids": img_hits[:sample_limit],
            "sample_patient_ids": pat_hits[:sample_limit],
        }

    train_leak = (
        split_summary["train"]["overlap_images"] > 0
        or split_summary["train"]["overlap_patients"] > 0
    )
    return {
        "rsna_unique_ids": len(unique_ids),
        "unresolved_ids": len(unresolved),
        "rsna_mapped_patients": len(rsna_pat_candidates),
        "nih_total_rows": len(nih_rows),
        "train_leakage_detected": train_leak if train_leak or (unique_ids and not unresolved and by_split_pats["train"]) else None,
        "splits": split_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit RSNA vs NIH-14 patient/image overlap.")
    parser.add_argument("--nih-splits", required=True, help="Path to NIH patient splits CSV.")
    parser.add_argument("--rsna-csv", required=True, help="Path to RSNA metadata/labels CSV.")
    parser.add_argument("--mapping-csv", default=None, help="Optional official RSNA-to-NIH mapping CSV.")
    parser.add_argument("--output-json", required=True, help="Destination JSON report path.")
    args = parser.parse_args()

    nih_rows = load_nih_splits(args.nih_splits)
    rsna_rows = load_rsna_mapping(args.rsna_csv, args.mapping_csv)
    report = compute_rsna_nih_overlap(nih_rows, rsna_rows)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved RSNA-NIH overlap audit to {out_path} (train_leakage_detected={report['train_leakage_detected']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
