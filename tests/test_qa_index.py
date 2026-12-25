import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from app.services import qa_index as qa


class CandidateTests(TestCase):
    def setUp(self):
        qa.clear_cache()
        self.addCleanup(qa.clear_cache)

    def test_strict_auto_and_legacy(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, QA_BGE_PATH=folder):
            with patch.dict(os.environ, QA_RETRIEVAL="auto"):
                self.assertIsNone(qa.models())
            qa.clear_cache()
            with patch.dict(os.environ, QA_RETRIEVAL="mixed-32"):
                with self.assertRaises(FileNotFoundError):
                    qa.models()
            (Path(folder)/"model.safetensors").write_bytes(b"wrong weights")
            with patch.dict(os.environ, QA_RETRIEVAL="auto"):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    qa.models()
            with patch.dict(os.environ, QA_RETRIEVAL="legacy"):
                self.assertEqual(qa.status()["retrieval"], "legacy")

    def test_legacy_docstore(self):
        doc = Document(page_content="old text")
        store = SimpleNamespace(index=SimpleNamespace(ntotal=1), index_to_docstore_id={0:"old"},
                                docstore=Mock())
        store.docstore.search.return_value = doc
        chunks = qa.source_chunks(store, "file")
        self.assertEqual(chunks[0].metadata["document_id"], "file")
        self.assertEqual(chunks[0].metadata["chunk_id"], "file:legacy:0")
        self.assertFalse(doc.metadata)
        store.docstore.search.return_value = "missing"
        with self.assertRaises(ValueError):
            qa.source_chunks(store, "file")

    def test_retrievalqa_and_direct_search_preserve_source(self):
        index = Mock(spec=qa.HybridIndex)
        docs = [Document(page_content=str(i), metadata={"page": i+1}) for i in range(15)]
        index.similarity_search_with_score.side_effect = lambda q,k: [(d,1.) for d in docs[:k]]
        store = qa.QAIndex(index=index, scorer=lambda q, texts: list(map(float, texts)))
        direct = store.similarity_search("ask", 5)
        self.assertEqual(store.invoke("ask"), direct)
        self.assertEqual([d.metadata["page"] for d in direct], [10,9,8,7,6])
        self.assertTrue(all("relevance_logit" not in d.metadata for d in docs))
        self.assertEqual(len(store.similarity_search("ask", 12)), 12)
        with self.assertRaises(ValueError):
            store.similarity_search("ask", 21)

    def test_cache_is_path_and_artifact_specific(self):
        with TemporaryDirectory() as folder, patch.object(qa, "models", return_value=(None, None)), \
                patch("app.processing.generate_vector_db.load_vector_store", return_value=Mock()) as load, \
                patch.object(qa, "source_chunks", return_value=[]), \
                patch.object(qa, "HybridIndex", return_value=Mock(spec=qa.HybridIndex)):
            paths = [Path(folder)/s/"index" for s in ("session1", "session2")]
            for path in paths:
                path.mkdir(parents=True)
                (path/"index.pkl").touch()
                (path/"index.faiss").touch()
            first = qa.load_qa_store(paths[0])
            self.assertIs(first, qa.load_qa_store(paths[0]))
            self.assertIsNot(first, qa.load_qa_store(paths[1]))
            (paths[0]/"index.faiss").write_bytes(b"new")
            self.assertIsNot(first, qa.load_qa_store(paths[0]))
            self.assertEqual(load.call_count, 3)
