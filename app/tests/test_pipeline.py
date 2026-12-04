"""Offline regression tests; run with python3 -m unittest discover -s app/tests."""
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))


def load(name):
    spec = importlib.util.spec_from_file_location(name, APP / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# These tests exercise local logic without requiring the services or packages.
models = MagicMock()
stubs = {
    'ollama': MagicMock(),
    'qdrant_client': types.SimpleNamespace(QdrantClient=MagicMock(), models=models),
    'langchain_text_splitters': types.SimpleNamespace(RecursiveCharacterTextSplitter=MagicMock()),
    'pypdf': types.SimpleNamespace(PdfReader=MagicMock()),
}
with patch.dict(sys.modules, stubs):
    rag = load('rag_v3')
    ingest = load('ingest')


def point(index, text, page=1, doc='doc'):
    return types.SimpleNamespace(id=index, payload={'document_id': doc, 'version': 'v1',
        'chunk_index': index, 'page': page, 'filename': 'a.pdf', 'text': text})


class RagTests(unittest.TestCase):
    def test_natural_language_table_lookup_and_missing_diameter(self):
        with patch.object(rag, 'print_table_result', return_value=True) as lookup:
            self.assertEqual(rag.handle_table_question('What is the C3 clearance for a deep groove ball bearing with a 30 mm bore?', 'test.db'), (True, True))
            lookup.assert_called_once_with('test.db', 'deep_groove_ball', 30.0, 'C3')
        with patch.object(rag, 'print_table_result') as lookup:
            self.assertEqual(rag.handle_table_question('What is the clearance for C3 in deep groove ball family?', 'test.db'), (True, False))
            lookup.assert_not_called()
            self.assertEqual(rag.handle_table_question('Compare C3 and C4 clearance for a deep groove ball bearing with 30 mm bore', 'test.db'), (True, False))
            lookup.assert_not_called()
    def test_retrieved_chunk_precedes_neighbor_when_truncated(self):
        previous = point(0, 'old ' * 100, 1)
        selected = point(1, 'important answer', 2)
        lookup = {(p.payload['document_id'], 'v1', p.payload['chunk_index']): p
                  for p in (previous, selected)}
        body = rag.source_body(selected, 'dense', None, lookup, 50)
        self.assertIn('important answer', body)
        self.assertTrue(body.startswith('[PDF page 2]'))

    def test_deduplication_refills_from_later_candidates(self):
        candidates = [(point(0, 'a', 1), 1), (point(1, 'b', 1), .9),
                      (point(2, 'c', 2), .8)]
        result = rag.select_sources(candidates, [], {}, dense_count=2)
        self.assertEqual([item[1].id for item in result], [0, 2])


class IngestTests(unittest.TestCase):
    def test_stable_identity_and_revision_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'a.pdf'
            path.write_bytes(b'first')
            doc, version = ingest.document_identity(path, root)
            self.assertEqual((doc, version), ingest.document_identity(path, root))
            path.write_bytes(b'second')
            next_doc, next_version = ingest.document_identity(path, root)
            self.assertEqual(doc, next_doc)
            self.assertNotEqual(version, next_version)

    def test_embedding_failure_does_not_activate_revision(self):
        client = MagicMock()
        client.count.return_value.count = 0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'a.pdf'
            path.write_bytes(b'pdf')
            with patch.object(ingest, 'extract_chunks', return_value=[(1, 'text')]), \
                 patch.object(ingest.ollama, 'embed', side_effect=RuntimeError('offline')):
                with self.assertRaisesRegex(RuntimeError, 'offline'):
                    ingest.ingest_document(client, path, root, None, 32)
        client.set_payload.assert_not_called()
        client.upsert.assert_not_called()


if __name__ == '__main__':
    unittest.main()
