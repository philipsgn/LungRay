"""Build a grouped 70/10/20 TB manifest and an adjacent split audit."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

META = "dataset/tb_meta/TB_Chest_Radiography_Database"
OUTPUT = "dataset/splits/tb_splits.csv"
SPLITS = ("train", "val", "test")
RATIOS = (.7, .1, .2)


def patient_stem(filename: str) -> str:
    """Remove repeated view/copy suffixes without collapsing Normal-1 and Normal-2."""
    stem = Path(filename.replace("\\", "/")).stem.strip().casefold()
    stem = re.sub(r"^copy[\s_-]+of[\s_-]+", "", stem)
    suffix = r"(?:[\s_.-]+(?:pa|ap|lat(?:eral)?|frontal|view|copy|dup(?:licate)?|repeat|study|image|img)[\s_-]*\d*|\s*\(\d+\))$"
    while (shorter := re.sub(suffix, "", stem)) != stem:
        stem = shorter
    if not stem:
        raise ValueError("Empty TB image identifier")
    return stem


def read_metadata(meta_dir: Path) -> pd.DataFrame:
    rows = []
    known = defaultdict(set)
    for label, diagnosis in enumerate(("Normal", "Tuberculosis")):
        path = meta_dir / f"{diagnosis}.metadata.xlsx"
        if not path.is_file():
            continue
        frame = pd.read_excel(path, dtype=str, keep_default_na=False)
        frame.columns = [re.sub("[^a-z0-9]", "", c.casefold()) for c in frame.columns]
        for record in frame.to_dict("records"):
            def first(*keys):
                return next((str(record[k]).strip() for k in keys if str(record.get(k, "")).strip()), "")

            name = first("filename", "imageindex", "image", "imagename", "filepath")
            if not name:
                raise ValueError(f"Missing filename in {path}")
            if not Path(name).suffix:
                name += ".png"
            stem = patient_stem(name)
            pid = first("patientid", "patientidentifier", "patient", "subjectid", "pid", "mrn", "patientnumber").casefold()
            if pid:
                known[stem].add(pid)
            source = first("datasource", "site", "source", "hospital", "institution", "center")
            if not source:
                url = first("url")
                source = "url:" + url.rstrip("/") if url else "unknown"
            rows.append({"Image Index": name, "label": label, "diagnosis": diagnosis,
                         "patient_id": pid, "data_source": source, "_stem": stem})
    if not rows:
        raise ValueError(f"No TB metadata rows in {meta_dir}")
    for row in rows:
        stem = row.pop("_stem")
        if not row["patient_id"]:
            if len(known[stem]) > 1:
                raise ValueError("Ambiguous patient for a partially identified study")
            row["patient_id"] = next(iter(known[stem]), stem)
            row["id_origin"] = "linked" if known[stem] else "stem"
        else:
            row["id_origin"] = "explicit"
    return pd.DataFrame(rows)


def assign_splits(frame: pd.DataFrame, seed: int) -> pd.Series:
    """Allocate whole patients, accounting for every label/site of mixed groups."""
    patients = defaultdict(Counter)
    totals = Counter()
    remaining = Counter()
    for pid, label, source in frame[["patient_id", "label", "data_source"]].itertuples(index=False, name=None):
        patients[pid][label, source] += 1
        totals[label, source] += 1
    for counts in patients.values():
        remaining.update(counts.keys())
    order = sorted(patients)
    np.random.default_rng(seed).shuffle(order)
    # Resolve multi-site patients and large groups before flexible singletons.
    order.sort(key=lambda p: (len(patients[p]), sum(patients[p].values())), reverse=True)
    assigned = {}
    used = [Counter() for _ in SPLITS]
    for pid in order:
        counts = patients[pid]

        def cost(i: int) -> tuple[int, float]:
            # Reserve the last available groups for unrepresented splits.
            coverage = 0
            delta = 0.
            for key, n in counts.items():
                missing = sum(u[key] == 0 for u in used)
                if remaining[key] == missing and not used[i][key]:
                    coverage += 1
                deficit = totals[key] * RATIOS[i] - used[i][key]
                delta += (n * n - 2 * n * deficit) / totals[key]
            return -coverage, delta

        choice = min(range(3), key=cost)
        used[choice].update(counts)
        remaining.subtract(counts.keys())
        assigned[pid] = SPLITS[choice]
    return frame.patient_id.map(assigned)


def summarize(frame: pd.DataFrame) -> dict:
    def stats(part):
        return {"count": len(part), "patients": int(part.patient_id.nunique()),
                "positives": int(part.label.sum()), "positive_rate": float(part.label.mean()) if len(part) else None}

    summary = {}
    for split in SPLITS:
        sub = frame[frame.split == split]
        summary[split] = {**stats(sub), "by_source": {
            source: stats(part) for source, part in sub.groupby("data_source")}}
    return summary


def generate_tb_split(meta_dir: str = META, output_csv: str = OUTPUT, seed: int = 42) -> pd.DataFrame:
    frame = read_metadata(Path(meta_dir))
    frame["split"] = assign_splits(frame, seed)
    if frame.groupby("patient_id").split.nunique().max() != 1:
        raise AssertionError("TB patient leakage between partitions")
    train, val, test = (set(frame.loc[frame.split == s, "patient_id"]) for s in SPLITS)
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    summary = {"seed": seed, "splits": summarize(frame), "id_origin": frame.id_origin.value_counts().to_dict(),
               "limitations": "Stems approximate identities. Source URLs are provenance proxies, not verified sites."}
    frame.attrs["summary"] = summary
    path = Path(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta-dir", default=META)
    parser.add_argument("--output-csv", default=OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(generate_tb_split(**vars(parser.parse_args())).attrs["summary"], indent=2))
