"""Idempotent ingestion CLI for LungRay's versioned Markdown clinical knowledge base.

Usage:
    python scripts/ingest_knowledge_base.py --kb-dir knowledge_base
    python scripts/ingest_knowledge_base.py --database-url postgresql+psycopg://...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import delete, select

from app.backend.database import KnowledgeChunkRecord, create_db_engine, init_database, utc_now
from src.safety.kb_loader import (
    build_canonical_embedding_text,
    chunk_sha256,
    compute_hashed_dense_embedding,
    load_knowledge_base_dir,
)


def _build_chunks_from_kb(kb_data: dict[str, Any]) -> list[dict[str, Any]]:
    guidelines = kb_data["guidelines"]
    rows: list[dict[str, Any]] = []
    for entry in kb_data["diseases"]:
        disease = entry["disease"]
        slug = entry["slug"]
        icd10 = entry["icd10"]
        citations = [guidelines[k] for k in entry["citations"]]
        version = entry.get("version", kb_data.get("kb_version", "2.2.0"))
        effective_date = entry.get("effective_date", kb_data.get("effective_date", ""))
        source_doc = entry.get("source_doc", f"guidelines/{slug}.md")

        facet_specs = (
            ("hallmarks", "imaging_hallmarks", f"{disease} imaging hallmarks: {entry['hallmarks']}"),
            (
                "differential",
                "differential_diagnosis",
                f"{disease} differential diagnosis (editorial reference): {entry['differential']}",
            ),
            (
                "workup",
                "clinical_workup_and_coding",
                f"{disease} follow-up and clinical workup (ICD-10 {icd10}): {entry['followup']}",
            ),
        )
        aliases = list(entry.get("aliases", []))
        for suffix, facet, text in facet_specs:
            embed_text = build_canonical_embedding_text(disease, aliases, icd10, text)
            rows.append(
                {
                    "chunk_id": f"{slug}_{suffix}",
                    "disease": disease,
                    "facet": facet,
                    "icd10": icd10,
                    "source_doc": source_doc,
                    "doc_version": version,
                    "effective_date": effective_date,
                    "content": text,
                    "citations": citations,
                    "embedding": [round(float(x), 6) for x in compute_hashed_dense_embedding(embed_text)],
                    "content_sha256": chunk_sha256(
                        disease=disease,
                        facet=facet,
                        icd10=icd10,
                        aliases=aliases,
                        source_doc=source_doc,
                        doc_version=version,
                        effective_date=effective_date,
                        citations=citations,
                        text=text,
                    ),
                }
            )
    return rows


def ingest_knowledge_base(
    kb_dir: Path | str = "knowledge_base",
    database_url: str | None = None,
) -> dict[str, int]:
    """Validate Markdown guidelines and idempotently upsert chunks into `knowledge_chunks`."""
    kb_data = load_knowledge_base_dir(kb_dir)
    rows = _build_chunks_from_kb(kb_data)

    engine = create_db_engine(database_url)
    session_factory = init_database(engine)
    stats = {"inserted": 0, "updated": 0, "unchanged": 0, "deleted": 0, "total_chunks": len(rows)}
    valid_ids = {row["chunk_id"] for row in rows}

    now = utc_now()
    try:
        with session_factory() as session:
            existing_ids = set(session.execute(select(KnowledgeChunkRecord.chunk_id)).scalars().all())
            obsolete_ids = existing_ids - valid_ids
            if obsolete_ids:
                session.execute(
                    delete(KnowledgeChunkRecord).where(KnowledgeChunkRecord.chunk_id.in_(obsolete_ids))
                )
                stats["deleted"] = len(obsolete_ids)

            for row in rows:
                existing = session.get(KnowledgeChunkRecord, row["chunk_id"])
                if existing is None:
                    session.add(
                        KnowledgeChunkRecord(
                            chunk_id=row["chunk_id"],
                            disease=row["disease"],
                            facet=row["facet"],
                            icd10=row["icd10"],
                            source_doc=row["source_doc"],
                            doc_version=row["doc_version"],
                            effective_date=row["effective_date"],
                            content=row["content"],
                            citations_json=json.dumps(row["citations"], ensure_ascii=False),
                            embedding_json=json.dumps(row["embedding"]),
                            content_sha256=row["content_sha256"],
                            updated_at=now,
                        )
                    )
                    stats["inserted"] += 1
                elif existing.content_sha256 != row["content_sha256"]:
                    existing.disease = row["disease"]
                    existing.facet = row["facet"]
                    existing.icd10 = row["icd10"]
                    existing.source_doc = row["source_doc"]
                    existing.doc_version = row["doc_version"]
                    existing.effective_date = row["effective_date"]
                    existing.content = row["content"]
                    existing.citations_json = json.dumps(row["citations"], ensure_ascii=False)
                    existing.embedding_json = json.dumps(row["embedding"])
                    existing.content_sha256 = row["content_sha256"]
                    existing.updated_at = now
                    stats["updated"] += 1
                else:
                    stats["unchanged"] += 1
            session.commit()
    finally:
        engine.dispose()

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest LungRay versioned Markdown guidelines into SQL DB.")
    parser.add_argument("--kb-dir", default="knowledge_base", help="Path to knowledge_base directory")
    parser.add_argument("--database-url", default=None, help="Optional PostgreSQL/SQLite DATABASE_URL override")
    args = parser.parse_args()
    stats = ingest_knowledge_base(kb_dir=args.kb_dir, database_url=args.database_url)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
