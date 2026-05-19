from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import csv
import io
import json
import math
import re
from statistics import mean
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from rag.ollama_service import (
    OllamaConfig,
    build_chat_model,
    build_embeddings_model,
    raise_ollama_runtime_error,
)

try:
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    import ragas.metrics as ragas_metrics
except ImportError:  # pragma: no cover - optional dependency at runtime.
    EvaluationDataset = None
    RunConfig = None
    SingleTurnSample = None
    evaluate = None
    LangchainEmbeddingsWrapper = None
    LangchainLLMWrapper = None
    ragas_metrics = None


QUESTION_KEYS = ("question", "query", "user_input")
GROUND_TRUTH_KEYS = ("ground_truth", "reference", "golden_answer", "expected_answer")
TOKEN_RE = re.compile(r"\b\w+\b")


@dataclass(frozen=True)
class GoldenSample:
    question: str
    ground_truth: str | None = None
    metadata: Dict[str, object] | None = None


@dataclass(frozen=True)
class EvaluationRecord:
    question: str
    answer: str
    contexts: Sequence[str]
    ground_truth: str | None = None


@dataclass(frozen=True)
class EvaluationReport:
    overall_metrics: Dict[str, float]
    metric_labels: Dict[str, str]
    metrics_used: List[str]
    samples: List[Dict[str, object]]
    golden_dataset: List[Dict[str, object]]
    warnings: List[str]
    answer_source: str
    ollama_base_url: str
    ollama_model: str
    ollama_embeddings_model: str
    used_ground_truth: bool
    evaluation_method: str = "ragas"
    evaluation_label: str = "RAGAS + Ollama judge"


def _require_ragas() -> None:
    if (
        EvaluationDataset is None
        or RunConfig is None
        or SingleTurnSample is None
        or evaluate is None
        or LangchainEmbeddingsWrapper is None
        or LangchainLLMWrapper is None
        or ragas_metrics is None
    ):
        raise RuntimeError(
            "RAG evaluation requires `ragas`, `datasets`, and `langchain-ollama`. "
            "Install the updated requirements and retry."
        )


def _clean_text(value: object) -> str:
    return str(value or "").strip()


def _tokenize_metric_text(value: object) -> List[str]:
    return TOKEN_RE.findall(_clean_text(value).lower())


def _normalized_metric_text(value: object) -> str:
    return " ".join(_tokenize_metric_text(value))


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _token_overlap(predicted_tokens: Sequence[str], reference_tokens: Sequence[str]) -> int:
    return sum((Counter(predicted_tokens) & Counter(reference_tokens)).values())


def _token_recall(source_tokens: Sequence[str], reference_tokens: Sequence[str]) -> float | None:
    overlap = _token_overlap(source_tokens, reference_tokens)
    return _safe_ratio(overlap, len(reference_tokens))


def _token_precision(source_tokens: Sequence[str], reference_tokens: Sequence[str]) -> float | None:
    overlap = _token_overlap(source_tokens, reference_tokens)
    return _safe_ratio(overlap, len(source_tokens))


def _token_f1_score(prediction: object, reference: object) -> float | None:
    prediction_tokens = _tokenize_metric_text(prediction)
    reference_tokens = _tokenize_metric_text(reference)

    if not prediction_tokens and not reference_tokens:
        return 1.0
    if not prediction_tokens or not reference_tokens:
        return 0.0

    overlap = _token_overlap(prediction_tokens, reference_tokens)
    if overlap <= 0:
        return 0.0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    return (2 * precision * recall) / (precision + recall)


def _exact_match_score(prediction: object, reference: object) -> float | None:
    normalized_prediction = _normalized_metric_text(prediction)
    normalized_reference = _normalized_metric_text(reference)
    if not normalized_prediction and not normalized_reference:
        return 1.0
    if not normalized_reference:
        return 0.0
    return 1.0 if normalized_prediction == normalized_reference else 0.0


def _normalize_row(raw_row: Dict[str, object], row_number: int) -> GoldenSample:
    question = ""
    for key in QUESTION_KEYS:
        question = _clean_text(raw_row.get(key))
        if question:
            break
    if not question:
        raise RuntimeError(
            f"Golden dataset row {row_number} is missing a `question` field."
        )

    ground_truth = None
    for key in GROUND_TRUTH_KEYS:
        value = _clean_text(raw_row.get(key))
        if value:
            ground_truth = value
            break

    metadata = {
        str(key): value
        for key, value in raw_row.items()
        if str(key) not in QUESTION_KEYS and str(key) not in GROUND_TRUTH_KEYS
    }
    return GoldenSample(question=question, ground_truth=ground_truth, metadata=metadata or None)


def _parse_json_rows(raw_text: str) -> List[Dict[str, object]]:
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Golden dataset JSON is not valid.") from exc
    if isinstance(payload, dict):
        for key in ("samples", "data", "rows"):
            rows = payload.get(key)
            if isinstance(rows, list):
                return [dict(row) for row in rows if isinstance(row, dict)]
        if any(key in payload for key in QUESTION_KEYS):
            return [dict(payload)]
        raise RuntimeError(
            "Golden dataset JSON must be an array of objects or an object with `samples`."
        )
    if isinstance(payload, list):
        return [dict(row) for row in payload if isinstance(row, dict)]
    raise RuntimeError("Golden dataset JSON format is not supported.")


def _parse_jsonl_rows(raw_text: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for line_number, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Golden dataset JSONL line {line_number} is not valid JSON."
            ) from exc
        if not isinstance(value, dict):
            raise RuntimeError(
                f"Golden dataset JSONL line {line_number} must be an object."
            )
        rows.append(dict(value))
    return rows


def _parse_csv_rows(raw_text: str) -> List[Dict[str, object]]:
    reader = csv.DictReader(io.StringIO(raw_text))
    if not reader.fieldnames:
        raise RuntimeError("Golden dataset CSV must include a header row.")
    return [dict(row) for row in reader]


def parse_golden_dataset(raw_text: str) -> List[GoldenSample]:
    content = raw_text.strip()
    if not content:
        return []

    rows: List[Dict[str, object]]
    if content.startswith("[") or content.startswith("{"):
        rows = _parse_json_rows(content)
    else:
        try:
            rows = _parse_jsonl_rows(content)
        except RuntimeError:
            rows = _parse_csv_rows(content)

    samples = [_normalize_row(row, index) for index, row in enumerate(rows, start=1)]
    if not samples:
        raise RuntimeError("Golden dataset is empty. Add at least one question.")
    return samples


def _metric_from_candidates(candidates: Sequence[str]):
    assert ragas_metrics is not None
    for candidate in candidates:
        value = getattr(ragas_metrics, candidate, None)
        if value is None:
            continue
        if isinstance(value, type):
            try:
                return value()
            except TypeError:
                continue
        return value
    return None


def _metric_definitions(use_ground_truth: bool) -> List[tuple[str, str, Sequence[str]]]:
    metrics = [
        ("faithfulness", "Faithfulness", ("faithfulness", "Faithfulness")),
        (
            "answer_relevancy",
            "Answer Relevancy",
            (
                "answer_relevancy",
                "response_relevancy",
                "AnswerRelevancy",
                "ResponseRelevancy",
            ),
        ),
    ]
    if use_ground_truth:
        metrics.extend(
            [
                (
                    "context_precision",
                    "Context Precision",
                    (
                        "context_precision",
                        "ContextPrecision",
                        "LLMContextPrecisionWithReference",
                    ),
                ),
                (
                    "context_recall",
                    "Context Recall",
                    (
                        "context_recall",
                        "ContextRecall",
                        "LLMContextRecall",
                    ),
                ),
                (
                    "answer_correctness",
                    "Answer Correctness",
                    (
                        "answer_correctness",
                        "AnswerCorrectness",
                    ),
                ),
            ]
        )
    return metrics


def _resolve_metrics(use_ground_truth: bool) -> tuple[List[object], Dict[str, str]]:
    metric_objects: List[object] = []
    metric_labels: Dict[str, str] = {}
    missing: List[str] = []

    for key, label, candidates in _metric_definitions(use_ground_truth):
        metric = _metric_from_candidates(candidates)
        if metric is None:
            missing.append(label)
            continue
        metric_name = _clean_text(getattr(metric, "name", "")) or key
        metric_objects.append(metric)
        metric_labels[metric_name] = label

    if missing:
        missing_list = ", ".join(missing)
        raise RuntimeError(
            f"The installed RAGAS version is missing required metrics: {missing_list}."
        )
    return metric_objects, metric_labels


def _build_evaluation_dataset(records: Sequence[EvaluationRecord]) -> tuple[object, bool]:
    assert EvaluationDataset is not None
    assert SingleTurnSample is not None

    use_ground_truth = all(_clean_text(record.ground_truth) for record in records)
    samples = []
    for record in records:
        kwargs = {
            "user_input": record.question,
            "retrieved_contexts": list(record.contexts),
            "response": record.answer,
        }
        if use_ground_truth and record.ground_truth:
            kwargs["reference"] = record.ground_truth
        samples.append(SingleTurnSample(**kwargs))
    return EvaluationDataset(samples=samples), use_ground_truth


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric_value):
        return None
    return numeric_value


def _score_band(value: float | None) -> str:
    if value is None:
        return "Not scored"
    if value < 0.5:
        return "Problem"
    if value < 0.8:
        return "Needs work"
    return "Good"


def _limit_golden_samples(
    golden_samples: Sequence[GoldenSample], sample_limit: int | None
) -> tuple[List[GoldenSample], str | None]:
    selected_samples = list(golden_samples)
    if sample_limit is None or sample_limit <= 0 or len(selected_samples) <= sample_limit:
        return selected_samples, None
    return (
        selected_samples[:sample_limit],
        (
            f"Evaluation was limited to the first {sample_limit} questions "
            "to keep the app responsive."
        ),
    )


def _has_any_metric_scores(
    sample_rows: Sequence[Dict[str, object]], metrics_used: Sequence[str]
) -> bool:
    for sample in sample_rows:
        metrics = sample.get("metrics", {})
        if not isinstance(metrics, dict):
            continue
        for metric_name in metrics_used:
            if metrics.get(metric_name) is not None:
                return True
    return False


def _prepare_evaluation_records(
    *,
    golden_samples: Sequence[GoldenSample],
    retrieve_contexts: Callable[[str], Sequence[str]],
    generate_answer: Callable[[str, Sequence[str]], str],
    sample_limit: int | None,
) -> tuple[List[GoldenSample], List[EvaluationRecord], List[str]]:
    warnings: List[str] = []
    selected_samples, limit_warning = _limit_golden_samples(golden_samples, sample_limit)
    if limit_warning:
        warnings.append(limit_warning)

    if len(selected_samples) < 20:
        warnings.append(
            "The evaluation guide recommends at least 20 questions for a meaningful benchmark."
        )

    has_any_ground_truth = any(_clean_text(sample.ground_truth) for sample in selected_samples)
    has_full_ground_truth = all(_clean_text(sample.ground_truth) for sample in selected_samples)
    if has_any_ground_truth and not has_full_ground_truth:
        warnings.append(
            "Some golden dataset rows are missing ground truth, so only no-ground-truth metrics were used."
        )

    records: List[EvaluationRecord] = []
    for index, sample in enumerate(selected_samples, start=1):
        contexts = [chunk.strip() for chunk in retrieve_contexts(sample.question) if chunk.strip()]
        if not contexts:
            raise RuntimeError(
                f"Evaluation question {index} returned no retrieved contexts."
            )
        answer = _clean_text(generate_answer(sample.question, contexts))
        if not answer:
            raise RuntimeError(
                f"Evaluation question {index} produced an empty answer."
            )
        records.append(
            EvaluationRecord(
                question=sample.question,
                answer=answer,
                contexts=contexts,
                ground_truth=sample.ground_truth,
            )
        )

    return selected_samples, records, warnings


def _print_console_report(
    overall_metrics: Dict[str, float],
    samples: Sequence[Dict[str, object]],
    metric_labels: Dict[str, str],
) -> None:
    print("\n=== RAG Evaluation Overall Metrics ===")
    print(json.dumps(overall_metrics, indent=2))

    if not samples:
        return

    print("\n=== RAG Evaluation Per-Sample Metrics ===")
    for index, sample in enumerate(samples, start=1):
        metric_preview = ", ".join(
            f"{metric_labels.get(key, key)}={sample.get('metrics', {}).get(key)}"
            for key in sample.get("metrics", {}).keys()
        )
        print(f"{index}. {sample.get('question', '')} :: {metric_preview}")


def run_rag_evaluation(
    *,
    golden_samples: Sequence[GoldenSample],
    retrieve_contexts: Callable[[str], Sequence[str]],
    generate_answer: Callable[[str, Sequence[str]], str],
    ollama_config: OllamaConfig,
    answer_source: str,
    sample_limit: int | None = None,
) -> EvaluationReport:
    _require_ragas()

    selected_samples, records, warnings = _prepare_evaluation_records(
        golden_samples=golden_samples,
        retrieve_contexts=retrieve_contexts,
        generate_answer=generate_answer,
        sample_limit=sample_limit,
    )

    dataset, use_ground_truth = _build_evaluation_dataset(records)
    metric_objects, metric_labels = _resolve_metrics(use_ground_truth)
    run_config = RunConfig(
        timeout=max(1, int(math.ceil(ollama_config.timeout_seconds))),
        max_workers=1,
    )

    try:
        wrapped_llm = LangchainLLMWrapper(
            build_chat_model(ollama_config),
            run_config=run_config,
        )
        wrapped_embeddings = LangchainEmbeddingsWrapper(
            build_embeddings_model(ollama_config),
            run_config=run_config,
        )
        result = evaluate(
            dataset=dataset,
            metrics=metric_objects,
            llm=wrapped_llm,
            embeddings=wrapped_embeddings,
            run_config=run_config,
            batch_size=1,
            raise_exceptions=True,
            show_progress=False,
        )
    except RuntimeError:
        raise
    except Exception as exc:
        raise raise_ollama_runtime_error(
            exc,
            action="running RAG evaluation",
            model_label=(
                f"chat model `{ollama_config.chat_model}` and embeddings model "
                f"`{ollama_config.embeddings_model}`"
            ),
            timeout_seconds=ollama_config.timeout_seconds,
        ) from exc
    result_df = result.to_pandas()

    metrics_used = [metric_name for metric_name in metric_labels if metric_name in result_df.columns]
    overall_metrics: Dict[str, float] = {}
    for metric_name in metrics_used:
        values = [
            value
            for value in (
                _float_or_none(result_df.iloc[index][metric_name])
                for index in range(len(result_df))
            )
            if value is not None
        ]
        if values:
            overall_metrics[metric_name] = round(mean(values), 4)

    sample_rows: List[Dict[str, object]] = []
    for index, record in enumerate(records):
        sample_metrics: Dict[str, float | None] = {}
        sample_bands: Dict[str, str] = {}
        for metric_name in metrics_used:
            value = _float_or_none(result_df.iloc[index][metric_name])
            sample_metrics[metric_name] = round(value, 4) if value is not None else None
            sample_bands[metric_name] = _score_band(value)

        sample_rows.append(
            {
                "question": record.question,
                "ground_truth": record.ground_truth,
                "answer": record.answer,
                "contexts": list(record.contexts),
                "context_count": len(record.contexts),
                "metrics": sample_metrics,
                "bands": sample_bands,
            }
        )

    if metrics_used and not overall_metrics and not _has_any_metric_scores(sample_rows, metrics_used):
        raise RuntimeError(
            "RAG evaluation did not return numeric scores. "
            "The Ollama judge likely returned output that RAGAS could not score. "
            "Use a non-thinking Ollama model that follows JSON instructions well."
        )

    golden_rows = [
        {
            "question": sample.question,
            "ground_truth": sample.ground_truth,
            "metadata": sample.metadata or {},
        }
        for sample in selected_samples
    ]

    _print_console_report(overall_metrics, sample_rows, metric_labels)

    return EvaluationReport(
        overall_metrics=overall_metrics,
        metric_labels=metric_labels,
        metrics_used=metrics_used,
        samples=sample_rows,
        golden_dataset=golden_rows,
        warnings=warnings,
        answer_source=answer_source,
        ollama_base_url=ollama_config.base_url,
        ollama_model=ollama_config.chat_model,
        ollama_embeddings_model=ollama_config.embeddings_model,
        used_ground_truth=use_ground_truth,
        evaluation_method="ragas",
        evaluation_label="RAGAS + Ollama judge",
    )


def run_reference_evaluation(
    *,
    golden_samples: Sequence[GoldenSample],
    retrieve_contexts: Callable[[str], Sequence[str]],
    generate_answer: Callable[[str, Sequence[str]], str],
    generator_config: OllamaConfig,
    answer_source: str,
    sample_limit: int | None = None,
) -> EvaluationReport:
    selected_samples, records, warnings = _prepare_evaluation_records(
        golden_samples=golden_samples,
        retrieve_contexts=retrieve_contexts,
        generate_answer=generate_answer,
        sample_limit=sample_limit,
    )

    use_ground_truth = all(_clean_text(record.ground_truth) for record in records)
    metric_pairs = [
        ("context_query_recall", "Context Query Recall"),
        ("answer_groundedness", "Answer Groundedness"),
    ]
    if use_ground_truth:
        metric_pairs.extend(
            [
                ("answer_f1", "Answer Token F1"),
                ("answer_exact_match", "Exact Match"),
                ("context_reference_recall", "Context Reference Recall"),
            ]
        )

    metric_labels = {name: label for name, label in metric_pairs}
    metrics_used = [name for name, _ in metric_pairs]
    sample_rows: List[Dict[str, object]] = []

    for record in records:
        context_tokens = _tokenize_metric_text(" ".join(record.contexts))
        question_tokens = _tokenize_metric_text(record.question)
        answer_tokens = _tokenize_metric_text(record.answer)

        sample_metrics: Dict[str, float | None] = {
            "context_query_recall": _token_recall(context_tokens, question_tokens),
            "answer_groundedness": _token_precision(answer_tokens, context_tokens),
        }

        if use_ground_truth and record.ground_truth:
            ground_truth_tokens = _tokenize_metric_text(record.ground_truth)
            sample_metrics.update(
                {
                    "answer_f1": _token_f1_score(record.answer, record.ground_truth),
                    "answer_exact_match": _exact_match_score(record.answer, record.ground_truth),
                    "context_reference_recall": _token_recall(
                        context_tokens, ground_truth_tokens
                    ),
                }
            )

        rounded_metrics: Dict[str, float | None] = {}
        sample_bands: Dict[str, str] = {}
        for metric_name in metrics_used:
            value = _float_or_none(sample_metrics.get(metric_name))
            rounded_metrics[metric_name] = round(value, 4) if value is not None else None
            sample_bands[metric_name] = _score_band(value)

        sample_rows.append(
            {
                "question": record.question,
                "ground_truth": record.ground_truth,
                "answer": record.answer,
                "contexts": list(record.contexts),
                "context_count": len(record.contexts),
                "metrics": rounded_metrics,
                "bands": sample_bands,
            }
        )

    overall_metrics: Dict[str, float] = {}
    for metric_name in metrics_used:
        values = [
            value
            for value in (
                _float_or_none(sample.get("metrics", {}).get(metric_name)) for sample in sample_rows
            )
            if value is not None
        ]
        if values:
            overall_metrics[metric_name] = round(mean(values), 4)

    golden_rows = [
        {
            "question": sample.question,
            "ground_truth": sample.ground_truth,
            "metadata": sample.metadata or {},
        }
        for sample in selected_samples
    ]

    _print_console_report(overall_metrics, sample_rows, metric_labels)

    return EvaluationReport(
        overall_metrics=overall_metrics,
        metric_labels=metric_labels,
        metrics_used=metrics_used,
        samples=sample_rows,
        golden_dataset=golden_rows,
        warnings=warnings,
        answer_source=answer_source,
        ollama_base_url=generator_config.base_url,
        ollama_model="Local reference scorer",
        ollama_embeddings_model="",
        used_ground_truth=use_ground_truth,
        evaluation_method="reference",
        evaluation_label="Reference-based local metrics",
    )
