"""Loader, validator, and deterministic 384D embedder for LungRay's versioned Markdown knowledge base."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_KB_DIR = Path("knowledge_base")
REQUIRED_FRONTMATTER = ("disease", "slug", "icd10", "version", "effective_date", "aliases", "citations")
REQUIRED_SECTIONS = ("hallmarks", "differential", "followup", "coding_note")
_SECTION_RE = re.compile(r"^##\s+([a-zA-Z0-9_]+)\s*$", re.MULTILINE)


def parse_guideline_markdown(md_path: Path) -> dict[str, Any]:
    """Parse and strictly validate a single versioned guideline Markdown document."""
    text = md_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    if not text.startswith("---\n"):
        raise ValueError(f"Guideline {md_path} is missing YAML-style frontmatter opening delimiter.")
    parts = text.split("\n---\n", 1)
    if len(parts) != 2:
        raise ValueError(f"Guideline {md_path} is missing frontmatter closing delimiter.")
    front_raw, body = parts[0][4:], parts[1]

    meta: dict[str, Any] = {}
    for line in front_raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            raise ValueError(f"Invalid frontmatter line in {md_path}: {stripped}")
        key, val = stripped.split(":", 1)
        key = key.strip()
        val = val.strip()
        try:
            meta[key] = json.loads(val)
        except json.JSONDecodeError:
            meta[key] = val.strip("\"'")

    for req_key in REQUIRED_FRONTMATTER:
        if req_key not in meta or (isinstance(meta[req_key], (str, list)) and not meta[req_key]):
            raise ValueError(f"Guideline {md_path} is missing required frontmatter key '{req_key}'.")

    matches = list(_SECTION_RE.finditer(body))
    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        name = match.group(1).strip().lower()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        sections[name] = body[start:end].strip()

    for req_sec in REQUIRED_SECTIONS:
        if req_sec not in sections or not sections[req_sec]:
            raise ValueError(f"Guideline {md_path} is missing required section '## {req_sec}'.")

    return {
        "disease": str(meta["disease"]),
        "slug": str(meta["slug"]),
        "icd10": str(meta["icd10"]),
        "version": str(meta["version"]),
        "effective_date": str(meta["effective_date"]),
        "aliases": [str(a) for a in meta["aliases"]],
        "citations": [str(c) for c in meta["citations"]],
        "hallmarks": sections["hallmarks"],
        "differential": sections["differential"],
        "followup": sections["followup"],
        "coding_note": sections["coding_note"],
        "source_doc": f"guidelines/{md_path.name}",
    }


def load_knowledge_base_dir(kb_dir: Path | str = DEFAULT_KB_DIR) -> dict[str, Any]:
    """Load `manifest.json` and all referenced guideline Markdown files into corpus dict format."""
    base = Path(kb_dir)
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Knowledge base manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    guidelines: dict[str, str] = dict(manifest["guidelines"])

    diseases: list[dict[str, Any]] = []
    docs = manifest.get("documents") or []
    if not docs:
        raise ValueError(f"Knowledge base manifest {manifest_path} contains no documents.")

    for doc_meta in docs:
        md_path = base / str(doc_meta["path"])
        if not md_path.is_file():
            raise FileNotFoundError(f"Referenced guideline document not found: {md_path}")
        entry = parse_guideline_markdown(md_path)
        for cite_key in entry["citations"]:
            if cite_key not in guidelines:
                raise ValueError(f"Unknown citation key '{cite_key}' in {md_path}")
        diseases.append(entry)

    return {
        "schema_version": manifest.get("schema_version", "2.1.0"),
        "kb_version": manifest.get("kb_version", "2.2.0"),
        "effective_date": manifest.get("effective_date", ""),
        "language": manifest.get("language", "en"),
        "description": manifest.get("description", ""),
        "provenance_note": manifest.get("provenance_note", ""),
        "coding_note_default": manifest.get("coding_note_default", ""),
        "guidelines": guidelines,
        "diseases": diseases,
    }


def compute_hashed_dense_embedding(text: str, dim: int = 384) -> np.ndarray:
    """Compute a deterministic L2-normalized 384D signed random-projection vector.

    Runs 100% offline with zero external model downloads; uses word unigrams,
    bigrams, and character 3-4 grams for lexical+subword semantic overlap.
    """
    vec = np.zeros(dim, dtype=np.float32)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    tokens = [t for t in cleaned.split() if len(t) >= 2]
    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 1.5))
    for i in range(len(tokens) - 1):
        features.append((f"bg:{tokens[i]}_{tokens[i + 1]}", 1.2))
    joined = " ".join(tokens)
    for n in (3, 4):
        for i in range(max(0, len(joined) - n + 1)):
            features.append((f"c{n}:{joined[i : i + n]}", 0.35))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = float(math.sqrt(float(np.dot(vec, vec))))
    if norm > 0.0:
        vec /= norm
    return vec


def build_canonical_embedding_text(
    disease: str,
    aliases: list[str],
    icd10: str,
    text: str,
) -> str:
    """Single canonical embedding-text builder (sorted aliases match chunk_sha256)."""
    return f"{disease} {' '.join(sorted(str(a) for a in aliases))} {icd10} {text}"


def chunk_sha256(
    *,
    disease: str,
    facet: str,
    icd10: str,
    aliases: list[str],
    source_doc: str,
    doc_version: str,
    effective_date: str,
    citations: list[str],
    text: str,
) -> str:
    """Hash all persisted metadata and embedding inputs so updates always re-embed."""
    payload = json.dumps(
        {
            "disease": disease,
            "facet": facet,
            "icd10": icd10,
            "aliases": sorted(str(a) for a in aliases),
            "source_doc": source_doc,
            "doc_version": doc_version,
            "effective_date": effective_date,
            "citations": list(citations),
            "text": text,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
