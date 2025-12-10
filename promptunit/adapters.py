"""
LLM adapters for prompt-unit-tester.

Each adapter wraps a different LLM backend and exposes a single
``complete(prompt: str) -> str`` method.  All adapters use only
the Python standard library — no third-party SDKs required.

Adapters
--------
- :class:`OllamaAdapter`   — local Ollama server (http://localhost:11434)
- :class:`OpenAIAdapter`   — OpenAI-compatible REST API
- :class:`EchoAdapter`     — deterministic test adapter (returns the prompt)
- :class:`StaticAdapter`   — always returns a fixed string (for testing)
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Optional


class BaseAdapter:
    """Abstract base class for LLM adapters.

    Subclasses must implement :meth:`complete`.
    """

    def complete(self, prompt: str) -> str:
        """Send *prompt* to the LLM and return the response text.

        Parameters
        ----------
        prompt:
            The fully rendered prompt string.

        Returns
        -------
        str
            Raw text response from the model.

        Raises
        ------
        ConnectionError
            If the backend is unreachable.
        RuntimeError
            If the backend returns an unexpected error.
        """
        raise NotImplementedError


class OllamaAdapter(BaseAdapter):
    """Adapter for a locally running Ollama server.

    Parameters
    ----------
    model:
        Ollama model name, e.g. ``"llama3"`` or ``"mistral"``.
    base_url:
        Base URL of the Ollama server (default: ``http://localhost:11434``).
    timeout:
        Request timeout in seconds (default: 120).
    """

    def __init__(
        self,
        model: str = "llama3",
        base_url: str = "http://localhost:11434",
        timeout: int = 120,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete(self, prompt: str) -> str:
        payload = json.dumps(
            {"model": self.model, "prompt": prompt, "stream": False}
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode())
                return data.get("response", "").strip()
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Cannot reach Ollama at {self.base_url}. "
                "Make sure Ollama is running: ollama serve"
            ) from exc


class OpenAIAdapter(BaseAdapter):
    """Adapter for OpenAI-compatible REST APIs (OpenAI, Groq, Together, etc.).

    Parameters
    ----------
    api_key:
        API key for authentication.
    model:
        Model identifier, e.g. ``"gpt-4o-mini"`` or ``"llama3-8b-8192"``.
    base_url:
        API base URL (default: ``https://api.openai.com/v1``).
    timeout:
        Request timeout in seconds (default: 60).
    max_tokens:
        Maximum tokens to generate (default: 512).
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: int = 60,
        max_tokens: int = 512,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens

    def complete(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode())
                return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            raise RuntimeError(f"API error {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(f"Cannot reach API at {self.base_url}") from exc


class EchoAdapter(BaseAdapter):
    """Test adapter that echoes the prompt back as the response.

    Useful for verifying suite logic without a real LLM.
    """

    def complete(self, prompt: str) -> str:
        return f"[ECHO] {prompt}"


class StaticAdapter(BaseAdapter):
    """Test adapter that always returns the same fixed response.

    Parameters
    ----------
    response:
        The fixed string to return for every call.
    """

    def __init__(self, response: str = "static response") -> None:
        self._response = response

    def complete(self, prompt: str) -> str:  # noqa: ARG002
        return self._response
