import unittest
from types import SimpleNamespace
from unittest.mock import patch

import app as keyword_app
from rag.evaluation import EvaluationReport, GoldenSample


class AppTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.client = keyword_app.app.test_client()

    def test_query_still_returns_results_without_sarvam_key(self) -> None:
        with patch.object(keyword_app, "SARVAM_API_KEY", ""):
            response = self.client.post(
                "/",
                data={
                    "pasted_text": (
                        "Photosynthesis converts light into chemical energy in plants. "
                        "Chlorophyll helps absorb light."
                    ),
                    "query": "What is photosynthesis?",
                    "retrieval_method": "tfidf",
                    "chunk_method": "fixed",
                    "chunk_size": "50",
                    "chunk_overlap": "10",
                    "summary_language": "en-IN",
                    "speaker": "shubh",
                },
            )

        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Supporting Chunks", html)
        self.assertIn("Set `SARVAM_API_KEY` to enable Sarvam summary and text-to-speech.", html)

    def test_evaluation_shows_missing_ollama_model_error(self) -> None:
        with patch.object(
            keyword_app,
            "parse_golden_dataset",
            return_value=[GoldenSample(question="What is photosynthesis?")],
        ), patch.object(
            keyword_app,
            "ensure_ollama_models_available",
            side_effect=RuntimeError(
                "Ollama model not installed: chat model `qwen2.5:3b`."
            ),
        ):
            response = self.client.post(
                "/",
                data={
                    "pasted_text": (
                        "Photosynthesis converts light into chemical energy in plants. "
                        "Chlorophyll helps absorb light."
                    ),
                    "run_evaluation": "on",
                    "golden_dataset_text": (
                        '[{"question":"What is photosynthesis?","ground_truth":"Photosynthesis converts light into chemical energy."}]'
                    ),
                    "retrieval_method": "tfidf",
                    "chunk_method": "fixed",
                    "chunk_size": "50",
                    "chunk_overlap": "10",
                    "ollama_generator_model": "qwen2.5:3b",
                    "ollama_evaluator_model": "qwen2.5:3b",
                    "ollama_embeddings_model": "nomic-embed-text",
                },
            )

        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Ollama model not installed", html)
        self.assertIn("qwen2.5:3b", html)

    def test_reference_evaluation_path_uses_local_scorer(self) -> None:
        fake_report = EvaluationReport(
            overall_metrics={"answer_groundedness": 1.0},
            metric_labels={"answer_groundedness": "Answer Groundedness"},
            metrics_used=["answer_groundedness"],
            samples=[
                {
                    "question": "What is photosynthesis?",
                    "ground_truth": "Photosynthesis converts light into chemical energy.",
                    "answer": "Photosynthesis converts light into chemical energy.",
                    "contexts": ["Photosynthesis converts light into chemical energy."],
                    "context_count": 1,
                    "metrics": {"answer_groundedness": 1.0},
                    "bands": {"answer_groundedness": "Good"},
                }
            ],
            golden_dataset=[
                {
                    "question": "What is photosynthesis?",
                    "ground_truth": "Photosynthesis converts light into chemical energy.",
                    "metadata": {},
                }
            ],
            warnings=[],
            answer_source="Ollama generator `qwen2.5:3b` + local reference scorer",
            ollama_base_url="http://localhost:11434",
            ollama_model="Local reference scorer",
            ollama_embeddings_model="",
            used_ground_truth=True,
            evaluation_method="reference",
            evaluation_label="Reference-based local metrics",
        )

        with patch.object(
            keyword_app,
            "parse_golden_dataset",
            return_value=[
                GoldenSample(
                    question="What is photosynthesis?",
                    ground_truth="Photosynthesis converts light into chemical energy.",
                )
            ],
        ), patch.object(
            keyword_app,
            "ensure_ollama_models_available",
        ) as mock_ensure, patch.object(
            keyword_app,
            "generate_grounded_answer",
            return_value="Photosynthesis converts light into chemical energy.",
        ), patch.object(
            keyword_app,
            "run_reference_evaluation",
            return_value=fake_report,
        ) as mock_reference_eval, patch.object(
            keyword_app,
            "run_rag_evaluation",
        ) as mock_ragas_eval:
            response = self.client.post(
                "/",
                data={
                    "pasted_text": (
                        "Photosynthesis converts light into chemical energy in plants. "
                        "Chlorophyll helps absorb light."
                    ),
                    "run_evaluation": "on",
                    "evaluation_method": "reference",
                    "golden_dataset_text": (
                        '[{"question":"What is photosynthesis?","ground_truth":"Photosynthesis converts light into chemical energy."}]'
                    ),
                    "retrieval_method": "tfidf",
                    "chunk_method": "fixed",
                    "chunk_size": "50",
                    "chunk_overlap": "10",
                    "ollama_generator_model": "qwen2.5:3b",
                },
            )

        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Reference-based local metrics", html)
        mock_reference_eval.assert_called_once()
        mock_ragas_eval.assert_not_called()
        self.assertEqual(mock_ensure.call_count, 1)

    def test_llamaindex_retrieval_renders_backend_details(self) -> None:
        fake_index_info = SimpleNamespace(
            persist_path="C:/tmp/llamaindex_storage/demo-index",
            document_count=1,
            index_id="keyword-ret-sys-demo-index",
            embedding_name="text-embedding-3-small",
        )

        with patch.object(keyword_app, "SARVAM_API_KEY", ""), patch(
            "rag.retrieval.query_llamaindex",
            return_value=(
                [
                    {
                        "chunk": "Chlorophyll helps absorb light in plants.",
                        "score": 0.91,
                        "tokens": 6,
                        "source_index": 0,
                    }
                ],
                fake_index_info,
            ),
        ):
            response = self.client.post(
                "/",
                data={
                    "pasted_text": (
                        "Photosynthesis converts light into chemical energy in plants. "
                        "Chlorophyll helps absorb light."
                    ),
                    "query": "What helps absorb light?",
                    "retrieval_method": "llamaindex",
                    "chunk_method": "fixed",
                    "chunk_size": "50",
                    "chunk_overlap": "10",
                    "summary_language": "en-IN",
                    "speaker": "shubh",
                },
            )

        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("LlamaIndex persisted vector index", html)
        self.assertIn("keyword-ret-sys-demo-index", html)
        self.assertIn("text-embedding-3-small", html)


if __name__ == "__main__":
    unittest.main()
