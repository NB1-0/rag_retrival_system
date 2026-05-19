from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from sarvamai import SarvamAI
    from sarvamai.core.api_error import ApiError
except ImportError:  # pragma: no cover - handled at runtime in the Flask app.
    SarvamAI = None
    ApiError = Exception


LANGUAGE_OPTIONS: List[Tuple[str, str]] = [
    ("en-IN", "English"),
    ("hi-IN", "Hindi"),
    ("bn-IN", "Bengali"),
    ("gu-IN", "Gujarati"),
    ("kn-IN", "Kannada"),
    ("ml-IN", "Malayalam"),
    ("mr-IN", "Marathi"),
    ("od-IN", "Odia"),
    ("pa-IN", "Punjabi"),
    ("ta-IN", "Tamil"),
    ("te-IN", "Telugu"),
]

LANGUAGE_LABELS = dict(LANGUAGE_OPTIONS)

SPEAKER_OPTIONS: List[Tuple[str, str]] = [
    ("shubh", "Shubh"),
    ("priya", "Priya"),
    ("neha", "Neha"),
    ("rohan", "Rohan"),
    ("kavya", "Kavya"),
    ("anand", "Anand"),
    ("shruti", "Shruti"),
    ("ritu", "Ritu"),
]

DEFAULT_CHAT_MODEL = "sarvam-30b"
DEFAULT_TRANSLATE_MODEL = "mayura:v1"
DEFAULT_TTS_MODEL = "bulbul:v3"
DEFAULT_SPEAKER = "shubh"
DEFAULT_TIMEOUT_SECONDS = 30.0


class SarvamIntegrationError(RuntimeError):
    pass


def summarize_with_speech(
    query: str,
    chunks: Sequence[str],
    api_key: str,
    target_language_code: str = "en-IN",
    additional_language_codes: Optional[Sequence[str]] = None,
    speaker: str = DEFAULT_SPEAKER,
    generate_audio: bool = True,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    if SarvamAI is None:
        raise SarvamIntegrationError(
            "Install the `sarvamai` package to enable Sarvam summary and speech."
        )

    if not api_key.strip():
        raise SarvamIntegrationError(
            "Set `SARVAM_API_KEY` to enable Sarvam summary and text-to-speech."
        )

    retrieved_chunks = [chunk.strip() for chunk in chunks if chunk and chunk.strip()]
    if not retrieved_chunks:
        raise SarvamIntegrationError("No retrieved chunks were available to summarize.")

    client = SarvamAI(
        api_subscription_key=api_key.strip(),
        timeout=max(1.0, float(timeout_seconds)),
    )
    summary_text = _summarize_context(client, query, retrieved_chunks[:5])

    translated_text: Optional[str] = None
    spoken_text = summary_text
    tts_language_code = "en-IN"
    warnings: List[str] = []

    if target_language_code != "en-IN":
        try:
            translated_text = _translate_text(client, summary_text, target_language_code)
            if translated_text:
                spoken_text = translated_text
                tts_language_code = target_language_code
            else:
                warnings.append("Translation returned empty text, so audio uses English.")
        except Exception as exc:  # pragma: no cover - depends on external API.
            warnings.append(f"Translation was unavailable: {_format_error(exc)}")

    audio_data_uri: Optional[str] = None
    if generate_audio:
        try:
            audio_base64 = _synthesize_audio(
                client,
                spoken_text,
                target_language_code=tts_language_code,
                speaker=speaker,
            )
            if audio_base64:
                audio_data_uri = f"data:audio/wav;base64,{audio_base64}"
            else:
                warnings.append("Text-to-speech returned no audio.")
        except Exception as exc:  # pragma: no cover - depends on external API.
            warnings.append(f"Text-to-speech was unavailable: {_format_error(exc)}")

    translations = _build_additional_translations(
        client,
        summary_text=summary_text,
        primary_language_code=target_language_code,
        additional_language_codes=additional_language_codes or [],
        speaker=speaker,
        generate_audio=generate_audio,
    )

    return {
        "summary_text": summary_text,
        "translated_text": translated_text,
        "spoken_text": spoken_text,
        "audio_data_uri": audio_data_uri,
        "translations": translations,
        "warning": " ".join(warnings) if warnings else None,
    }


def _build_additional_translations(
    client: "SarvamAI",
    summary_text: str,
    primary_language_code: str,
    additional_language_codes: Sequence[str],
    speaker: str,
    generate_audio: bool,
) -> List[Dict[str, Optional[str]]]:
    translations: List[Dict[str, Optional[str]]] = []
    seen_languages = {primary_language_code}
    for language_code in additional_language_codes:
        if language_code in seen_languages or language_code not in LANGUAGE_LABELS:
            continue
        seen_languages.add(language_code)

        warning: Optional[str] = None
        translated_text: Optional[str] = None
        audio_data_uri: Optional[str] = None

        try:
            translated_text = _translate_text(client, summary_text, language_code)
            if not translated_text:
                warning = "Translation returned empty text."
        except Exception as exc:  # pragma: no cover - depends on external API.
            warning = f"Translation was unavailable: {_format_error(exc)}"

        if translated_text and generate_audio:
            try:
                audio_base64 = _synthesize_audio(
                    client,
                    translated_text,
                    target_language_code=language_code,
                    speaker=speaker,
                )
                if audio_base64:
                    audio_data_uri = f"data:audio/wav;base64,{audio_base64}"
                else:
                    warning = _combine_warnings(warning, "Text-to-speech returned no audio.")
            except Exception as exc:  # pragma: no cover - depends on external API.
                warning = _combine_warnings(
                    warning, f"Text-to-speech was unavailable: {_format_error(exc)}"
                )

        translations.append(
            {
                "language_code": language_code,
                "language_name": LANGUAGE_LABELS[language_code],
                "translated_text": translated_text,
                "audio_data_uri": audio_data_uri,
                "warning": warning,
            }
        )

    return translations


def _summarize_context(client: "SarvamAI", query: str, chunks: Sequence[str]) -> str:
    context = "\n\n".join(
        f"Source chunk {index}:\n{chunk}" for index, chunk in enumerate(chunks, start=1)
    )
    response = client.chat.completions(
        model=DEFAULT_CHAT_MODEL,
        temperature=0.2,
        max_tokens=220,
        messages=[
            {
                "role": "system",
                "content": (
                    "You answer using only the supplied document context. "
                    "Write a concise English answer that directly addresses the user's query. "
                    "Keep it under 140 words, use plain prose, and admit when the context is insufficient."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"User query: {query}\n\n"
                    f"Retrieved document context:\n{context}\n\n"
                    "Summarize the relevant content for the user."
                ),
            },
        ],
    )
    summary_text = _extract_chat_content(response).strip()
    if not summary_text:
        raise SarvamIntegrationError("Sarvam returned an empty summary.")
    return summary_text


def _translate_text(
    client: "SarvamAI", text: str, target_language_code: str
) -> Optional[str]:
    response = client.text.translate(
        input=text,
        source_language_code="auto",
        target_language_code=target_language_code,
        mode="formal",
        model=DEFAULT_TRANSLATE_MODEL,
    )
    return _read_field(response, "translated_text")


def _synthesize_audio(
    client: "SarvamAI",
    text: str,
    target_language_code: str,
    speaker: str,
) -> Optional[str]:
    response = client.text_to_speech.convert(
        text=text,
        target_language_code=target_language_code,
        speaker=speaker,
        model=DEFAULT_TTS_MODEL,
        output_audio_codec="wav",
        pace=1.0,
        temperature=0.4,
    )
    audios = _read_field(response, "audios")
    if isinstance(audios, list) and audios:
        return audios[0]
    return None


def _extract_chat_content(response: object) -> str:
    choices = _read_field(response, "choices")
    if isinstance(choices, list) and choices:
        first_choice = choices[0]
        message = _read_field(first_choice, "message")
        if message:
            content = _read_field(message, "content")
            if content:
                return content
    return ""


def _read_field(value: object, field_name: str):
    if isinstance(value, dict):
        return value.get(field_name)
    return getattr(value, field_name, None)


def _format_error(exc: Exception) -> str:
    status_code = getattr(exc, "status_code", None)
    if isinstance(exc, ApiError) and status_code:
        return f"API request failed with status {status_code}."
    return str(exc) or exc.__class__.__name__


def _combine_warnings(existing: Optional[str], new_message: str) -> str:
    if not existing:
        return new_message
    return f"{existing} {new_message}"
