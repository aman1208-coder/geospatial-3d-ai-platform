"""RAG: provenance, versioning, approved-source allowlist, persistence, relevance."""

from pathlib import Path

from agent.rag.chunking import chunk_markdown, sha256_hex
from agent.rag.pipeline import RagPipeline, approved_documents
from agent.rag.store import VectorStore


def _pipeline(tmp_path: Path, root: Path) -> RagPipeline:
    return RagPipeline(VectorStore(tmp_path / "i"), root, 400, 60)


def test_chunks_carry_provenance_and_are_deterministic() -> None:
    md = "# Title\n\n## Alpha\n\nfirst para.\n\n## Beta\n\nsecond para.\n"
    a = chunk_markdown("docs/x.md", md)
    b = chunk_markdown("docs/x.md", md)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert {c.section_heading for c in a} == {"Title > Alpha", "Title > Beta"}
    assert all(c.file_path == "docs/x.md" and c.doc_sha256 == sha256_hex(md) for c in a)


def test_headings_inside_code_fences_are_not_sections() -> None:
    md = "# T\n\n```\n# not a heading\n```\n\ntext\n"
    assert {c.section_heading for c in chunk_markdown("a.md", md)} == {"T"}


def test_only_approved_documents_are_ingested(tmp_path: Path, docs_root: Path) -> None:
    rel = {p.relative_to(docs_root).as_posix() for p in approved_documents(docs_root)}
    assert "README.md" in rel and "docs/phase3-vision.md" in rel
    assert "docs/model-cards/yolo-detection.md" in rel
    assert "CONTRIBUTING.md" not in rel
    assert "docs/secret.txt" not in rel
    assert "docs/nested/deep.md" not in rel


def test_ingest_is_versioned_and_incremental(tmp_path: Path, docs_root: Path) -> None:
    p = _pipeline(tmp_path, docs_root)
    first = p.ingest()
    assert first["unchanged"] == [] and first["chunks_total"] > 0
    second = p.ingest()
    assert second["ingested"] == [] and len(second["unchanged"]) == first["documents_total"]
    (docs_root / "docs" / "phase3-vision.md").write_text("# Vision\n\n## New\n\nchanged", "utf-8")
    third = p.ingest()
    assert third["ingested"] == ["docs/phase3-vision.md"]
    assert p.store.documents["docs/phase3-vision.md"] == sha256_hex("# Vision\n\n## New\n\nchanged")
    (docs_root / "docs" / "phase3-vision.md").unlink()
    assert p.ingest()["removed"] == ["docs/phase3-vision.md"]


def test_index_persists_across_instances(tmp_path: Path, docs_root: Path) -> None:
    _pipeline(tmp_path, docs_root).ingest()
    reopened = _pipeline(tmp_path, docs_root)
    assert reopened.store.chunks and reopened.retrieve("YOLO detection", 3, 0.0)


def test_retrieval_relevance(tmp_path: Path, docs_root: Path) -> None:
    p = _pipeline(tmp_path, docs_root)
    p.ingest()
    top = p.retrieve("How does the YOLO object detector work?", 3, 0.05)
    assert top and top[0].file_path in {
        "docs/phase3-vision.md",
        "docs/model-cards/yolo-detection.md",
    }
    route = p.retrieve("lowest_predicted_eta LSTM XGBoost fallback", 3, 0.05)
    assert route[0].file_path == "docs/phase4-routing.md"
    assert p.retrieve("zzqx plorb wumpus", 3, 0.2) == []
