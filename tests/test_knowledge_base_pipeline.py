"""Tests for LungRay's versioned Markdown knowledge base loader and idempotent SQL ingestion."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import select

from app.backend.database import KnowledgeChunkRecord, create_db_engine, init_database
from scripts.ingest_knowledge_base import ingest_knowledge_base
from src.safety.kb_loader import (
    compute_hashed_dense_embedding,
    load_knowledge_base_dir,
    parse_guideline_markdown,
)
from src.safety.rag_retriever import HybridClinicalRetriever


def test_markdown_kb_loads_all_16_pathologies_and_48_chunks() -> None:
    kb = load_knowledge_base_dir("knowledge_base")
    assert len(kb["diseases"]) == 16
    assert kb["kb_version"] == "2.2.0"

    retriever = HybridClinicalRetriever()
    assert retriever.kb_source == "markdown_kb"
    assert len(retriever.knowledge_base) == 16
    assert len(retriever.chunks) == 48
    assert not hasattr(retriever, "_dense_matrix")


def test_markdown_kb_matches_legacy_json_corpus_content() -> None:
    json_retriever = HybridClinicalRetriever(corpus_path="configs/clinical_rag_corpus.json")
    md_retriever = HybridClinicalRetriever(kb_dir="knowledge_base")

    assert set(json_retriever.knowledge_base.keys()) == set(md_retriever.knowledge_base.keys())
    for disease in json_retriever.knowledge_base:
        assert json_retriever.knowledge_base[disease]["icd10"] == md_retriever.knowledge_base[disease]["icd10"]
        assert json_retriever.knowledge_base[disease]["hallmarks"] == md_retriever.knowledge_base[disease]["hallmarks"]
        assert json_retriever.knowledge_base[disease]["differential"] == md_retriever.knowledge_base[disease]["differential"]
        assert json_retriever.knowledge_base[disease]["followup"] == md_retriever.knowledge_base[disease]["followup"]
        assert json_retriever.knowledge_base[disease]["citations"] == md_retriever.knowledge_base[disease]["citations"]


def test_parse_guideline_rejects_missing_section(tmp_path: Path) -> None:
    bad = tmp_path / "broken.md"
    bad.write_text(
        '---\ndisease: "Test"\nslug: "test"\nicd10: "R91"\nversion: "1.0"\n'
        'effective_date: "2026-12-29"\naliases: ["test"]\ncitations: ["ICD"]\n---\n\n'
        "## hallmarks\nOnly hallmarks.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required section"):
        parse_guideline_markdown(bad)


def test_dense_embedding_deterministic_and_unit_normalized() -> None:
    from src.safety.kb_loader import build_canonical_embedding_text

    v1 = compute_hashed_dense_embedding(
        build_canonical_embedding_text("Cardiomegaly", ["beta", "alpha"], "I51.7", "enlarged heart silhouette")
    )
    v2 = compute_hashed_dense_embedding(
        build_canonical_embedding_text("Cardiomegaly", ["alpha", "beta"], "I51.7", "enlarged heart silhouette")
    )
    assert v1.shape == (384,)
    assert np.allclose(v1, v2)
    assert np.linalg.norm(v1) == pytest.approx(1.0, abs=1e-5)


def test_ingest_knowledge_base_is_idempotent_and_detects_updates(tmp_path: Path) -> None:
    kb_copy = tmp_path / "kb"
    shutil.copytree("knowledge_base", kb_copy)
    db_url = f"sqlite:///{(tmp_path / 'kb_test.db').as_posix()}"

    first = ingest_knowledge_base(kb_dir=kb_copy, database_url=db_url)
    assert first == {"inserted": 48, "updated": 0, "unchanged": 0, "deleted": 0, "total_chunks": 48}

    second = ingest_knowledge_base(kb_dir=kb_copy, database_url=db_url)
    assert second == {"inserted": 0, "updated": 0, "unchanged": 48, "deleted": 0, "total_chunks": 48}

    # Edit alias metadata line ONLY (leave slug untouched) -> ALL 3 chunks re-hash & update!
    cardio = kb_copy / "guidelines" / "cardiomegaly.md"
    lines = cardio.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.startswith("aliases:"):
            lines[i] = line.replace(']', ', "enlarged heart test"]', 1)
            break
    cardio.write_text("\n".join(lines) + "\n", encoding="utf-8")
    third = ingest_knowledge_base(kb_dir=kb_copy, database_url=db_url)
    assert third["inserted"] == 0
    assert third["updated"] == 3
    assert third["deleted"] == 0
    assert third["unchanged"] == 45

    # Remove one document from manifest -> its 3 obsolete chunks are deleted transactionally!
    manifest_p = kb_copy / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest["documents"] = [d for d in manifest["documents"] if d["slug"] != "cardiomegaly"]
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    fourth = ingest_knowledge_base(kb_dir=kb_copy, database_url=db_url)
    assert fourth["deleted"] == 3
    assert fourth["total_chunks"] == 45

    eng = create_db_engine(db_url)
    sf = init_database(eng)
    with sf() as session:
        rows = session.execute(select(KnowledgeChunkRecord)).scalars().all()
        assert len(rows) == 45
        emb = json.loads(rows[0].embedding_json)
        assert len(emb) == 384
    eng.dispose()
