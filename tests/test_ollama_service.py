import unittest
from unittest.mock import patch

from rag.ollama_service import (
    OllamaConfig,
    build_chat_model,
    ensure_ollama_models_available,
)


class OllamaServiceTestCase(unittest.TestCase):
    def test_build_chat_model_passes_json_mode_reasoning_and_timeout(self) -> None:
        config = OllamaConfig(
            base_url="http://localhost:11434",
            chat_model="llama3.1",
            api_key="secret-token",
            response_format="json",
            reasoning=False,
            timeout_seconds=240,
        )

        with patch("rag.ollama_service._require_ollama"):
            with patch("rag.ollama_service.ChatOllama") as mock_chat_ollama:
                build_chat_model(config)

        mock_chat_ollama.assert_called_once_with(
            model="llama3.1",
            base_url="http://localhost:11434",
            temperature=0.0,
            format="json",
            reasoning=False,
            client_kwargs={
                "headers": {"Authorization": "Bearer secret-token"},
                "timeout": 240.0,
            },
        )

    def test_ensure_ollama_models_available_accepts_latest_alias(self) -> None:
        config = OllamaConfig(chat_model="llama3.1", embeddings_model="nomic-embed-text")

        with patch(
            "rag.ollama_service.list_ollama_models",
            return_value=["llama3.1:latest", "nomic-embed-text:latest"],
        ):
            ensure_ollama_models_available(config, require_embeddings=True)

    def test_ensure_ollama_models_available_raises_for_missing_model(self) -> None:
        config = OllamaConfig(chat_model="qwen2.5:3b", embeddings_model="nomic-embed-text")

        with patch(
            "rag.ollama_service.list_ollama_models",
            return_value=["llama3.1:latest", "nomic-embed-text:latest"],
        ):
            with self.assertRaises(RuntimeError) as context:
                ensure_ollama_models_available(config, require_embeddings=True)

        self.assertIn("qwen2.5:3b", str(context.exception))
        self.assertIn("Installed models", str(context.exception))


if __name__ == "__main__":
    unittest.main()
