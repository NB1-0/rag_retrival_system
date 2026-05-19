from contextlib import ExitStack
import math
import unittest
from statistics import mean
from unittest.mock import patch

from rag.evaluation import (
    GoldenSample,
    _float_or_none,
    _has_any_metric_scores,
    _limit_golden_samples,
    _score_band,
    run_reference_evaluation,
)
from rag.ollama_service import OllamaConfig


class EvaluationHelpersTestCase(unittest.TestCase):
    def test_float_or_none_treats_nan_as_missing(self) -> None:
        self.assertIsNone(_float_or_none(float("nan")))
        self.assertIsNone(_float_or_none("nan"))

    def test_float_or_none_treats_infinity_as_missing(self) -> None:
        self.assertIsNone(_float_or_none(float("inf")))
        self.assertIsNone(_float_or_none(float("-inf")))

    def test_nan_scores_are_excluded_from_mean_and_banding(self) -> None:
        values = [
            value
            for value in (
                _float_or_none(0.9),
                _float_or_none(math.nan),
                _float_or_none(0.3),
            )
            if value is not None
        ]

        self.assertEqual(values, [0.9, 0.3])
        self.assertEqual(round(mean(values), 4), 0.6)
        self.assertEqual(_score_band(_float_or_none(math.nan)), "Not scored")

    def test_limit_golden_samples_truncates_and_warns(self) -> None:
        samples = [GoldenSample(question=f"Question {index}") for index in range(1, 8)]

        limited_samples, warning = _limit_golden_samples(samples, 5)

        self.assertEqual(len(limited_samples), 5)
        self.assertEqual(limited_samples[0].question, "Question 1")
        self.assertEqual(limited_samples[-1].question, "Question 5")
        self.assertIsNotNone(warning)
        self.assertIn("first 5 questions", warning)

    def test_limit_golden_samples_keeps_small_dataset_unchanged(self) -> None:
        samples = [GoldenSample(question="Question 1"), GoldenSample(question="Question 2")]

        limited_samples, warning = _limit_golden_samples(samples, 5)

        self.assertEqual(limited_samples, samples)
        self.assertIsNone(warning)

    def test_has_any_metric_scores_returns_true_when_any_score_is_present(self) -> None:
        sample_rows = [
            {"metrics": {"faithfulness": None, "answer_relevancy": None}},
            {"metrics": {"faithfulness": 0.81, "answer_relevancy": None}},
        ]

        self.assertTrue(
            _has_any_metric_scores(sample_rows, ["faithfulness", "answer_relevancy"])
        )

    def test_has_any_metric_scores_returns_false_when_all_scores_missing(self) -> None:
        sample_rows = [
            {"metrics": {"faithfulness": None, "answer_relevancy": None}},
            {"metrics": {"faithfulness": None, "answer_relevancy": None}},
        ]

        self.assertFalse(
            _has_any_metric_scores(sample_rows, ["faithfulness", "answer_relevancy"])
        )

    def test_run_rag_evaluation_wraps_provider_timeout(self) -> None:
        from rag import evaluation as evaluation_module

        class FakeRunConfig:
            def __init__(self, timeout: int, max_workers: int) -> None:
                self.timeout = timeout
                self.max_workers = max_workers

        with ExitStack() as stack:
            stack.enter_context(patch.object(evaluation_module, "_require_ragas"))
            stack.enter_context(
                patch.object(evaluation_module, "RunConfig", side_effect=FakeRunConfig)
            )
            stack.enter_context(
                patch.object(
                    evaluation_module,
                    "_build_evaluation_dataset",
                    return_value=(object(), False),
                )
            )
            stack.enter_context(
                patch.object(
                    evaluation_module,
                    "_resolve_metrics",
                    return_value=([object()], {}),
                )
            )
            stack.enter_context(
                patch.object(evaluation_module, "build_chat_model", return_value=object())
            )
            stack.enter_context(
                patch.object(
                    evaluation_module,
                    "build_embeddings_model",
                    return_value=object(),
                )
            )
            stack.enter_context(
                patch.object(
                    evaluation_module,
                    "LangchainLLMWrapper",
                    side_effect=lambda value, **kwargs: {"value": value, **kwargs},
                )
            )
            stack.enter_context(
                patch.object(
                    evaluation_module,
                    "LangchainEmbeddingsWrapper",
                    side_effect=lambda value, **kwargs: {"value": value, **kwargs},
                )
            )
            stack.enter_context(
                patch.object(evaluation_module, "evaluate", side_effect=TimeoutError)
            )
            with self.assertRaises(RuntimeError) as context:
                evaluation_module.run_rag_evaluation(
                    golden_samples=[GoldenSample(question="What is photosynthesis?")],
                    retrieve_contexts=lambda _: ["Plants convert light into chemical energy."],
                    generate_answer=lambda *_: "Photosynthesis converts light into chemical energy.",
                    ollama_config=evaluation_module.OllamaConfig(
                        chat_model="llama3.1",
                        embeddings_model="nomic-embed-text",
                        timeout_seconds=90,
                    ),
                    answer_source="test",
                )

        self.assertIn("timed out", str(context.exception))
        self.assertIn("90s", str(context.exception))

    def test_run_rag_evaluation_serializes_local_metric_execution(self) -> None:
        from rag import evaluation as evaluation_module

        class FakeRunConfig:
            def __init__(self, timeout: int, max_workers: int) -> None:
                self.timeout = timeout
                self.max_workers = max_workers

        class FakeResult:
            def to_pandas(self):
                class FakeFrame:
                    columns = []

                    def __len__(self):
                        return 0

                return FakeFrame()

        captured = {}

        def fake_evaluate(**kwargs):
            captured.update(kwargs)
            return FakeResult()

        with ExitStack() as stack:
            stack.enter_context(patch.object(evaluation_module, "_require_ragas"))
            stack.enter_context(
                patch.object(evaluation_module, "RunConfig", side_effect=FakeRunConfig)
            )
            stack.enter_context(
                patch.object(
                    evaluation_module,
                    "_build_evaluation_dataset",
                    return_value=(object(), False),
                )
            )
            stack.enter_context(
                patch.object(
                    evaluation_module,
                    "_resolve_metrics",
                    return_value=([], {}),
                )
            )
            stack.enter_context(
                patch.object(evaluation_module, "build_chat_model", return_value=object())
            )
            stack.enter_context(
                patch.object(
                    evaluation_module,
                    "build_embeddings_model",
                    return_value=object(),
                )
            )
            stack.enter_context(
                patch.object(
                    evaluation_module,
                    "LangchainLLMWrapper",
                    side_effect=lambda value, **kwargs: {"value": value, **kwargs},
                )
            )
            stack.enter_context(
                patch.object(
                    evaluation_module,
                    "LangchainEmbeddingsWrapper",
                    side_effect=lambda value, **kwargs: {"value": value, **kwargs},
                )
            )
            stack.enter_context(
                patch.object(evaluation_module, "evaluate", side_effect=fake_evaluate)
            )

            report = evaluation_module.run_rag_evaluation(
                golden_samples=[GoldenSample(question="What is photosynthesis?")],
                retrieve_contexts=lambda _: ["Plants convert light into chemical energy."],
                generate_answer=lambda *_: "Photosynthesis converts light into chemical energy.",
                ollama_config=evaluation_module.OllamaConfig(
                    chat_model="qwen2.5:0.5b",
                    embeddings_model="nomic-embed-text",
                    timeout_seconds=90,
                ),
                answer_source="test",
            )

        self.assertEqual(report.overall_metrics, {})
        self.assertEqual(captured["batch_size"], 1)
        self.assertEqual(captured["run_config"].max_workers, 1)
        self.assertEqual(captured["run_config"].timeout, 90)

    def test_run_reference_evaluation_scores_grounded_answers_locally(self) -> None:
        report = run_reference_evaluation(
            golden_samples=[
                GoldenSample(
                    question="photosynthesis converts light into chemical energy",
                    ground_truth="photosynthesis converts light into chemical energy",
                )
            ],
            retrieve_contexts=lambda _: [
                "photosynthesis converts light into chemical energy"
            ],
            generate_answer=lambda *_: "photosynthesis converts light into chemical energy",
            generator_config=OllamaConfig(
                base_url="http://localhost:11434",
                chat_model="qwen2.5:3b",
                embeddings_model="nomic-embed-text",
                timeout_seconds=90,
            ),
            answer_source="test",
        )

        self.assertEqual(report.evaluation_method, "reference")
        self.assertEqual(report.evaluation_label, "Reference-based local metrics")
        self.assertTrue(report.used_ground_truth)
        self.assertEqual(report.overall_metrics["context_query_recall"], 1.0)
        self.assertEqual(report.overall_metrics["answer_groundedness"], 1.0)
        self.assertEqual(report.overall_metrics["answer_f1"], 1.0)
        self.assertEqual(report.overall_metrics["answer_exact_match"], 1.0)
        self.assertEqual(report.overall_metrics["context_reference_recall"], 1.0)

    def test_run_reference_evaluation_omits_ground_truth_metrics_when_missing(self) -> None:
        report = run_reference_evaluation(
            golden_samples=[GoldenSample(question="chlorophyll absorbs light")],
            retrieve_contexts=lambda _: ["chlorophyll absorbs light"],
            generate_answer=lambda *_: "chlorophyll absorbs light",
            generator_config=OllamaConfig(
                base_url="http://localhost:11434",
                chat_model="qwen2.5:3b",
                embeddings_model="nomic-embed-text",
                timeout_seconds=90,
            ),
            answer_source="test",
        )

        self.assertFalse(report.used_ground_truth)
        self.assertEqual(
            set(report.overall_metrics.keys()),
            {"context_query_recall", "answer_groundedness"},
        )
        self.assertNotIn("answer_f1", report.overall_metrics)
        self.assertNotIn("answer_exact_match", report.overall_metrics)


if __name__ == "__main__":
    unittest.main()
