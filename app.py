from __future__ import annotations

import os
import textwrap
from typing import Dict, List, Sequence, Tuple

from flask import Flask, render_template, request

from rag.chunking import chunk_text
from rag.evaluation import parse_golden_dataset, run_rag_evaluation, run_reference_evaluation
from rag.ingest import extract_text_from_upload
from rag.index_context import DocumentIndexContext
from rag.ollama_service import (
    DEFAULT_OLLAMA_BASE_URL as OLLAMA_DEFAULT_BASE_URL,
    DEFAULT_OLLAMA_EMBEDDINGS_MODEL as OLLAMA_DEFAULT_EMBEDDINGS_MODEL,
    DEFAULT_OLLAMA_TIMEOUT_SECONDS as OLLAMA_DEFAULT_TIMEOUT_SECONDS,
    OllamaConfig,
    ensure_ollama_models_available,
    generate_grounded_answer,
)
from rag.preprocess import PreprocessOptions, preprocess_text
from rag.retrieval import retrieve_top_k
from rag.sarvam_service import (
    DEFAULT_SPEAKER,
    LANGUAGE_OPTIONS,
    SPEAKER_OPTIONS,
    summarize_with_speech,
)


app = Flask(__name__)
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()
try:
    SARVAM_TIMEOUT_SECONDS = max(
        1.0,
        float(os.getenv("SARVAM_TIMEOUT_SECONDS", "30").strip() or "30"),
    )
except ValueError:
    SARVAM_TIMEOUT_SECONDS = 30.0
DEFAULT_RETRIEVAL_METHOD = "pinecone" if os.getenv("PINECONE_API_KEY", "").strip() else "chroma"
DEFAULT_TECHNIQUE_INDEX_NAME = "keyword-ret-sys-chunk-techniques"
PINECONE_TECHNIQUE_INDEX_NAME = (
    os.getenv("PINECONE_TECHNIQUE_INDEX_NAME", DEFAULT_TECHNIQUE_INDEX_NAME).strip()
    or DEFAULT_TECHNIQUE_INDEX_NAME
)
DEFAULT_OLLAMA_BASE_URL = (
    os.getenv("OLLAMA_BASE_URL", OLLAMA_DEFAULT_BASE_URL).strip() or OLLAMA_DEFAULT_BASE_URL
)
DEFAULT_OLLAMA_CHAT_MODEL = "qwen2.5:3b"
DEFAULT_OLLAMA_EVALUATOR_CHAT_MODEL = "qwen2.5:0.5b"
DEFAULT_OLLAMA_GENERATOR_MODEL = (
    os.getenv("OLLAMA_GENERATOR_MODEL", DEFAULT_OLLAMA_CHAT_MODEL).strip()
    or DEFAULT_OLLAMA_CHAT_MODEL
)
DEFAULT_OLLAMA_EVALUATOR_MODEL = (
    os.getenv("OLLAMA_EVALUATOR_MODEL", DEFAULT_OLLAMA_EVALUATOR_CHAT_MODEL).strip()
    or DEFAULT_OLLAMA_EVALUATOR_CHAT_MODEL
)
DEFAULT_OLLAMA_EMBEDDINGS_MODEL = (
    os.getenv("OLLAMA_EMBEDDINGS_MODEL", OLLAMA_DEFAULT_EMBEDDINGS_MODEL).strip()
    or OLLAMA_DEFAULT_EMBEDDINGS_MODEL
)
DEFAULT_OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "").strip()
try:
    DEFAULT_OLLAMA_TIMEOUT_SECONDS = max(
        1.0,
        float(
            os.getenv("OLLAMA_TIMEOUT_SECONDS", str(OLLAMA_DEFAULT_TIMEOUT_SECONDS)).strip()
            or str(OLLAMA_DEFAULT_TIMEOUT_SECONDS)
        ),
    )
except ValueError:
    DEFAULT_OLLAMA_TIMEOUT_SECONDS = OLLAMA_DEFAULT_TIMEOUT_SECONDS


DEFAULT_FORM = {
    "lowercase": True,
    "remove_html": True,
    "remove_punct": True,
    "tokenize": True,
    "remove_stopwords": True,
    "stemming": False,
    "lemmatize": False,
    "chunk_method": "fixed",
    "chunk_size": 200,
    "chunk_overlap": 40,
    "semantic_threshold": 0.25,
    "retrieval_method": DEFAULT_RETRIEVAL_METHOD,
    "top_k": 3,
    "summary_language": "en-IN",
    "translation_languages": [],
    "speaker": DEFAULT_SPEAKER,
    "generate_audio": True,
    "run_evaluation": False,
    "evaluation_method": "ragas",
    "golden_dataset_text": "",
    "ollama_base_url": DEFAULT_OLLAMA_BASE_URL,
    "ollama_generator_model": DEFAULT_OLLAMA_GENERATOR_MODEL,
    "ollama_evaluator_model": DEFAULT_OLLAMA_EVALUATOR_MODEL,
    "ollama_embeddings_model": DEFAULT_OLLAMA_EMBEDDINGS_MODEL,
    "ollama_api_key": DEFAULT_OLLAMA_API_KEY,
    "ollama_timeout_seconds": DEFAULT_OLLAMA_TIMEOUT_SECONDS,
}

CHUNK_METHOD_LABELS = {
    "fixed": "Fixed-size",
    "sentence": "Sentence",
    "paragraph": "Paragraph",
    "recursive": "Recursive",
    "semantic": "Semantic",
}
COMPARISON_CHUNK_METHODS = ("sentence", "recursive", "semantic")
# Keep inline evaluation lightweight so the main summary flow stays responsive.
EVALUATION_SAMPLE_LIMIT = 5
EVALUATION_CONTEXT_LIMIT = 3
EVALUATION_METHODS = {"ragas", "reference"}


def _parse_bool(form, name: str, default: bool) -> bool:
    value = form.get(name)
    if value is None:
        return False
    return value in {"on", "true", "1", "yes"}


def _parse_int(form, name: str, default: int, minimum: int, maximum: int) -> int:
    raw = form.get(name, "")
    try:
        value = int(raw)
    except ValueError:
        value = default
    return max(minimum, min(maximum, value))


def _parse_float(form, name: str, default: float, minimum: float, maximum: float) -> float:
    raw = form.get(name, "")
    try:
        value = float(raw)
    except ValueError:
        value = default
    return max(minimum, min(maximum, value))


def _normalize_chunk_params(size: int, overlap: int) -> Tuple[int, int]:
    size = max(20, size)
    overlap = max(0, min(overlap, size - 1))
    if overlap >= size:
        overlap = max(0, size // 4)
    return size, overlap


def _build_options(form) -> PreprocessOptions:
    stemming = _parse_bool(form, "stemming", DEFAULT_FORM["stemming"])
    lemmatize = _parse_bool(form, "lemmatize", DEFAULT_FORM["lemmatize"])
    if stemming and lemmatize:
        stemming = False

    tokenize = _parse_bool(form, "tokenize", DEFAULT_FORM["tokenize"])
    remove_stopwords = _parse_bool(form, "remove_stopwords", DEFAULT_FORM["remove_stopwords"])
    if remove_stopwords or stemming or lemmatize:
        tokenize = True

    return PreprocessOptions(
        lowercase=_parse_bool(form, "lowercase", DEFAULT_FORM["lowercase"]),
        remove_html=_parse_bool(form, "remove_html", DEFAULT_FORM["remove_html"]),
        remove_punct=_parse_bool(form, "remove_punct", DEFAULT_FORM["remove_punct"]),
        tokenize=tokenize,
        remove_stopwords=remove_stopwords,
        stemming=stemming,
        lemmatize=lemmatize,
    )


def _preview(text: str, limit: int = 700) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return textwrap.shorten(text, width=limit, placeholder="...")


def _build_form_state(
    query: str,
    pasted_text: str,
    options: PreprocessOptions,
    chunk_method: str,
    chunk_size: int,
    chunk_overlap: int,
    semantic_threshold: float,
    retrieval_method: str,
    top_k: int,
    summary_language: str,
    translation_languages: List[str],
    speaker: str,
    generate_audio: bool,
    extra_state: Dict[str, object] | None = None,
) -> Dict[str, object]:
    state: Dict[str, object] = {
        "query": query,
        "pasted_text": pasted_text,
        "lowercase": options.lowercase,
        "remove_html": options.remove_html,
        "remove_punct": options.remove_punct,
        "tokenize": options.tokenize,
        "remove_stopwords": options.remove_stopwords,
        "stemming": options.stemming,
        "lemmatize": options.lemmatize,
        "chunk_method": chunk_method,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "semantic_threshold": semantic_threshold,
        "retrieval_method": retrieval_method,
        "top_k": top_k,
        "summary_language": summary_language,
        "translation_languages": translation_languages,
        "speaker": speaker,
        "generate_audio": generate_audio,
    }
    if extra_state:
        state.update(extra_state)
    return state


def _build_display_text(raw_text: str, options: PreprocessOptions) -> str:
    display_text, _ = preprocess_text(
        raw_text,
        PreprocessOptions(
            lowercase=False,
            remove_html=options.remove_html,
            remove_punct=False,
            tokenize=False,
            remove_stopwords=False,
            stemming=False,
            lemmatize=False,
        ),
    )
    return display_text or raw_text


def _chunk_method_label(method: str) -> str:
    normalized = (method or "").lower()
    return CHUNK_METHOD_LABELS.get(normalized, normalized.replace("_", " ").title())


def _build_chunk_payload(
    *,
    display_text: str,
    options: PreprocessOptions,
    chunk_method: str,
    chunk_size: int,
    chunk_overlap: int,
    semantic_threshold: float,
) -> Dict[str, object]:
    readable_chunks = chunk_text(
        display_text,
        method=chunk_method,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        similarity_threshold=semantic_threshold,
    )

    processed_chunks: List[str] = []
    display_chunks: List[str] = []
    for chunk in readable_chunks:
        processed_chunk, _ = preprocess_text(chunk, options)
        if processed_chunk.strip():
            processed_chunks.append(processed_chunk)
            display_chunks.append(chunk.strip())

    return {
        "method": chunk_method,
        "label": _chunk_method_label(chunk_method),
        "processed_chunks": processed_chunks,
        "display_chunks": display_chunks,
    }


def _build_document_context(
    *,
    file_name: str,
    raw_text: str,
    processed_text: str,
    preprocess_trace: List[str],
    chunk_method: str,
    chunk_size: int,
    chunk_overlap: int,
    semantic_threshold: float,
    retrieval_method: str,
) -> DocumentIndexContext:
    index_name_override = None
    if retrieval_method == "pinecone":
        index_name_override = PINECONE_TECHNIQUE_INDEX_NAME

    return DocumentIndexContext(
        source_name=file_name,
        raw_length=len(raw_text),
        processed_length=len(processed_text),
        chunk_method=chunk_method,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        semantic_threshold=semantic_threshold,
        preprocess_trace=preprocess_trace,
        index_name_override=index_name_override,
    )


def _format_ranked_results(items: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    formatted_results: List[Dict[str, object]] = []
    for rank, item in enumerate(items, start=1):
        formatted_results.append(
            {
                "rank": rank,
                "score": round(float(item["score"]), 4),
                "tokens": item["tokens"],
                "preview": _preview(str(item["chunk"])),
            }
        )
    return formatted_results


def _read_text_upload(file_storage) -> str:
    data = file_storage.read()
    return data.decode("utf-8-sig", errors="ignore")


@app.route("/", methods=["GET", "POST"])
def index():
    context: Dict[str, object] = {
        "form": DEFAULT_FORM.copy(),
        "results": None,
        "chunking_outputs": [],
        "error": None,
        "sarvam_error": None,
        "answer": None,
        "summary": None,
        "file_name": None,
        "raw_length": 0,
        "processed_length": 0,
        "chunk_count": 0,
        "language_options": LANGUAGE_OPTIONS,
        "speaker_options": SPEAKER_OPTIONS,
        "evaluation_report": None,
        "evaluation_error": None,
        "golden_dataset_rows": [],
    }

    if request.method == "GET":
        return render_template("index.html", **context)

    form = request.form
    options = _build_options(form)
    chunk_method = form.get("chunk_method", DEFAULT_FORM["chunk_method"])
    chunk_size = _parse_int(form, "chunk_size", DEFAULT_FORM["chunk_size"], 20, 2000)
    chunk_overlap = _parse_int(form, "chunk_overlap", DEFAULT_FORM["chunk_overlap"], 0, 1000)
    chunk_size, chunk_overlap = _normalize_chunk_params(chunk_size, chunk_overlap)
    semantic_threshold = _parse_float(
        form, "semantic_threshold", DEFAULT_FORM["semantic_threshold"], 0.05, 0.95
    )
    retrieval_method = form.get("retrieval_method", DEFAULT_FORM["retrieval_method"])
    top_k = _parse_int(form, "top_k", DEFAULT_FORM["top_k"], 1, 10)
    summary_language = form.get("summary_language", DEFAULT_FORM["summary_language"])
    valid_language_codes = {code for code, _ in LANGUAGE_OPTIONS}
    translation_languages = [
        code for code in form.getlist("translation_languages") if code in valid_language_codes
    ]
    speaker = form.get("speaker", DEFAULT_FORM["speaker"])
    generate_audio = _parse_bool(form, "generate_audio", DEFAULT_FORM["generate_audio"])

    run_evaluation = _parse_bool(form, "run_evaluation", DEFAULT_FORM["run_evaluation"])
    evaluation_method = (
        form.get("evaluation_method", DEFAULT_FORM["evaluation_method"]).strip().lower()
    )
    if evaluation_method not in EVALUATION_METHODS:
        evaluation_method = DEFAULT_FORM["evaluation_method"]
    golden_dataset_text = form.get("golden_dataset_text", "")
    ollama_base_url = form.get("ollama_base_url", DEFAULT_FORM["ollama_base_url"]).strip()
    ollama_generator_model = form.get(
        "ollama_generator_model", DEFAULT_FORM["ollama_generator_model"]
    ).strip()
    ollama_evaluator_model = form.get(
        "ollama_evaluator_model", DEFAULT_FORM["ollama_evaluator_model"]
    ).strip()
    ollama_embeddings_model = form.get(
        "ollama_embeddings_model", DEFAULT_FORM["ollama_embeddings_model"]
    ).strip()
    ollama_api_key = form.get("ollama_api_key", DEFAULT_FORM["ollama_api_key"]).strip()
    ollama_timeout_seconds = _parse_float(
        form,
        "ollama_timeout_seconds",
        DEFAULT_FORM["ollama_timeout_seconds"],
        1.0,
        3600.0,
    )

    query = form.get("query", "").strip()
    pasted_text = form.get("pasted_text", "")
    form_state = _build_form_state(
        query=query,
        pasted_text=pasted_text,
        options=options,
        chunk_method=chunk_method,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        semantic_threshold=semantic_threshold,
        retrieval_method=retrieval_method,
        top_k=top_k,
        summary_language=summary_language,
        translation_languages=translation_languages,
        speaker=speaker,
        generate_audio=generate_audio,
        extra_state={
            "run_evaluation": run_evaluation,
            "evaluation_method": evaluation_method,
            "golden_dataset_text": golden_dataset_text,
            "ollama_base_url": ollama_base_url,
            "ollama_generator_model": ollama_generator_model,
            "ollama_evaluator_model": ollama_evaluator_model,
            "ollama_embeddings_model": ollama_embeddings_model,
            "ollama_api_key": ollama_api_key,
            "ollama_timeout_seconds": ollama_timeout_seconds,
        },
    )

    if not query and not run_evaluation:
        context["error"] = "Enter a query or enable evaluation with a golden dataset."
        context["form"] = form_state
        return render_template("index.html", **context)

    uploaded = request.files.get("document")
    if uploaded and uploaded.filename:
        try:
            raw_text, file_name, ingest_note = extract_text_from_upload(uploaded)
        except RuntimeError as exc:
            context["error"] = str(exc)
            context["form"] = form_state
            return render_template("index.html", **context)
    elif pasted_text.strip():
        raw_text = pasted_text
        file_name = "Pasted text"
        ingest_note = "Using pasted text"
    else:
        context["error"] = "Upload a file or paste text to build the index."
        context["form"] = form_state
        return render_template("index.html", **context)

    processed_text, preprocess_trace = preprocess_text(raw_text, options)
    if not processed_text.strip():
        context["error"] = "The preprocessed text is empty. Try disabling some steps."
        context["form"] = form_state
        return render_template("index.html", **context)

    display_text = _build_display_text(raw_text, options)
    chunk_payloads: Dict[str, Dict[str, object]] = {}

    def get_chunk_payload(method_name: str) -> Dict[str, object]:
        normalized = (method_name or DEFAULT_FORM["chunk_method"]).lower()
        payload = chunk_payloads.get(normalized)
        if payload is None:
            payload = _build_chunk_payload(
                display_text=display_text,
                options=options,
                chunk_method=normalized,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                semantic_threshold=semantic_threshold,
            )
            chunk_payloads[normalized] = payload
        return payload

    active_payload = get_chunk_payload(chunk_method)
    processed_chunks = list(active_payload["processed_chunks"])
    display_chunks = list(active_payload["display_chunks"])
    if not processed_chunks:
        context["error"] = "Chunking produced no chunks. Try a different method or size."
        context["form"] = form_state
        return render_template("index.html", **context)

    def build_context_for_method(method_name: str) -> DocumentIndexContext:
        return _build_document_context(
            file_name=file_name,
            raw_text=raw_text,
            processed_text=processed_text,
            preprocess_trace=preprocess_trace,
            chunk_method=method_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            semantic_threshold=semantic_threshold,
            retrieval_method=retrieval_method,
        )

    results = None
    answer = None
    sarvam_error = None
    retrieval = None
    chunking_outputs: List[Dict[str, object]] = []

    if query:
        query_processed, _ = preprocess_text(query, options)
        if not query_processed.strip():
            query_processed = query

        for method_name in COMPARISON_CHUNK_METHODS:
            technique_payload = get_chunk_payload(method_name)
            processed_variant = list(technique_payload["processed_chunks"])
            display_variant = list(technique_payload["display_chunks"])
            technique_output: Dict[str, object] = {
                "method": method_name,
                "label": technique_payload["label"],
                "chunk_count": len(display_variant),
                "sample_chunks": [_preview(chunk, 240) for chunk in display_variant[:2]],
                "results": [],
                "backend": None,
                "error": None,
                "is_active": method_name == chunk_method,
            }

            if not processed_variant:
                technique_output["error"] = "Chunking produced no chunks for this technique."
                if method_name == chunk_method:
                    context["error"] = str(technique_output["error"])
                    context["form"] = form_state
                    return render_template("index.html", **context)
                chunking_outputs.append(technique_output)
                continue

            try:
                technique_retrieval = retrieve_top_k(
                    processed_variant,
                    query_processed,
                    retrieval_method,
                    top_k,
                    display_chunks=display_variant,
                    document_context=build_context_for_method(method_name),
                )
            except RuntimeError as exc:
                technique_output["error"] = str(exc)
                if method_name == chunk_method:
                    context["error"] = str(exc)
                    context["form"] = form_state
                    return render_template("index.html", **context)
                chunking_outputs.append(technique_output)
                continue

            technique_output["backend"] = technique_retrieval.backend
            technique_output["results"] = _format_ranked_results(technique_retrieval.items)
            if method_name == chunk_method:
                retrieval = technique_retrieval
            chunking_outputs.append(technique_output)

        try:
            if retrieval is None:
                retrieval = retrieve_top_k(
                    processed_chunks,
                    query_processed,
                    retrieval_method,
                    top_k,
                    display_chunks=display_chunks,
                    document_context=build_context_for_method(chunk_method),
                )
        except RuntimeError as exc:
            context["error"] = str(exc)
            context["form"] = form_state
            return render_template("index.html", **context)

        results = _format_ranked_results(retrieval.items)
        if retrieval.items:
            try:
                answer = summarize_with_speech(
                    query=query,
                    chunks=[str(item["chunk"]) for item in retrieval.items],
                    api_key=SARVAM_API_KEY,
                    target_language_code=summary_language,
                    additional_language_codes=translation_languages,
                    speaker=speaker,
                    generate_audio=generate_audio,
                    timeout_seconds=SARVAM_TIMEOUT_SECONDS,
                )
            except RuntimeError as exc:
                sarvam_error = str(exc)

    evaluation_report = None
    evaluation_error = None
    golden_dataset_rows: List[Dict[str, object]] = []

    if run_evaluation:
        golden_dataset_uploaded = request.files.get("golden_dataset_file")
        if golden_dataset_uploaded and golden_dataset_uploaded.filename:
            uploaded_golden_dataset = _read_text_upload(golden_dataset_uploaded)
            if uploaded_golden_dataset.strip():
                golden_dataset_text = uploaded_golden_dataset
                form_state["golden_dataset_text"] = golden_dataset_text

        if not golden_dataset_text.strip():
            evaluation_error = (
                "Enable evaluation only after pasting or uploading a golden dataset."
            )
        else:
            parsed_golden_dataset_rows: List[Dict[str, object]] = []
            try:
                golden_samples = parse_golden_dataset(golden_dataset_text)
                parsed_golden_dataset_rows = [
                    {
                        "question": sample.question,
                        "ground_truth": sample.ground_truth,
                        "metadata": sample.metadata or {},
                    }
                    for sample in golden_samples
                ]

                generator_config = OllamaConfig(
                    base_url=ollama_base_url or DEFAULT_OLLAMA_BASE_URL,
                    chat_model=ollama_generator_model or DEFAULT_OLLAMA_GENERATOR_MODEL,
                    embeddings_model=ollama_embeddings_model or DEFAULT_OLLAMA_EMBEDDINGS_MODEL,
                    api_key=ollama_api_key,
                    temperature=0.0,
                    reasoning=False,
                    timeout_seconds=ollama_timeout_seconds,
                )
                ensure_ollama_models_available(
                    generator_config,
                    require_embeddings=(evaluation_method == "ragas"),
                )
                evaluation_top_k = min(top_k, EVALUATION_CONTEXT_LIMIT)

                def retrieve_contexts_for_evaluation(eval_question: str) -> Sequence[str]:
                    eval_query_processed, _ = preprocess_text(eval_question, options)
                    if not eval_query_processed.strip():
                        eval_query_processed = eval_question
                    evaluation_retrieval = retrieve_top_k(
                        processed_chunks,
                        eval_query_processed,
                        retrieval_method,
                        evaluation_top_k,
                        display_chunks=display_chunks,
                        document_context=build_context_for_method(chunk_method),
                    )
                    return [str(item["chunk"]) for item in evaluation_retrieval.items]

                def generate_answer_for_evaluation(
                    eval_question: str, contexts: Sequence[str]
                ) -> str:
                    return generate_grounded_answer(
                        query=eval_question,
                        contexts=contexts,
                        config=generator_config,
                    )

                if evaluation_method == "reference":
                    evaluation_report = run_reference_evaluation(
                        golden_samples=golden_samples,
                        retrieve_contexts=retrieve_contexts_for_evaluation,
                        generate_answer=generate_answer_for_evaluation,
                        generator_config=generator_config,
                        answer_source=(
                            f"Ollama generator `{generator_config.chat_model}` + "
                            "local reference scorer"
                        ),
                        sample_limit=EVALUATION_SAMPLE_LIMIT,
                    )
                else:
                    evaluator_config = OllamaConfig(
                        base_url=ollama_base_url or DEFAULT_OLLAMA_BASE_URL,
                        chat_model=ollama_evaluator_model or DEFAULT_OLLAMA_EVALUATOR_MODEL,
                        embeddings_model=(
                            ollama_embeddings_model or DEFAULT_OLLAMA_EMBEDDINGS_MODEL
                        ),
                        api_key=ollama_api_key,
                        temperature=0.0,
                        response_format="json",
                        reasoning=False,
                        timeout_seconds=ollama_timeout_seconds,
                    )
                    ensure_ollama_models_available(evaluator_config)
                    evaluation_report = run_rag_evaluation(
                        golden_samples=golden_samples,
                        retrieve_contexts=retrieve_contexts_for_evaluation,
                        generate_answer=generate_answer_for_evaluation,
                        ollama_config=evaluator_config,
                        answer_source=(
                            f"Ollama generator `{generator_config.chat_model}` + "
                            f"Ollama evaluator `{evaluator_config.chat_model}`"
                        ),
                        sample_limit=EVALUATION_SAMPLE_LIMIT,
                    )
                golden_dataset_rows = list(evaluation_report.golden_dataset)
            except RuntimeError as exc:
                golden_dataset_rows = parsed_golden_dataset_rows
                evaluation_error = str(exc)

    summary = {
        "preprocess": preprocess_trace,
        "chunk_method": chunk_method,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "semantic_threshold": semantic_threshold,
        "retrieval_method": retrieval_method,
        "top_k": top_k,
        "retrieval_backend": retrieval.backend if retrieval else None,
        "ingest_note": ingest_note,
        "chunking_output_methods": [_chunk_method_label(method) for method in COMPARISON_CHUNK_METHODS],
        "technique_index_name": (
            PINECONE_TECHNIQUE_INDEX_NAME if retrieval_method == "pinecone" else None
        ),
    }

    context.update(
        {
            "form": form_state,
            "results": results,
            "chunking_outputs": chunking_outputs,
            "sarvam_error": sarvam_error,
            "answer": answer,
            "summary": summary,
            "file_name": file_name,
            "raw_length": len(raw_text),
            "processed_length": len(processed_text),
            "chunk_count": len(display_chunks),
            "evaluation_report": evaluation_report,
            "evaluation_error": evaluation_error,
            "golden_dataset_rows": golden_dataset_rows,
        }
    )
    return render_template("index.html", **context)


if __name__ == "__main__":
    app.run(debug=True)
