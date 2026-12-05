"""Connection to the local model server.

The runner depends only on the VisionClassifier protocol. To try another
server (for example LM Studio or llama.cpp), add a new class with the same
classify() method. The runner and the scoring do not change.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import requests


@dataclass(frozen=True)
class Reply:
    text: str
    seconds: float


class VisionClassifier(Protocol):
    name: str

    def classify(self, prompt: str, images_b64: list[str]) -> Reply: ...


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    """Sends the images and the prompt to Ollama's /api/chat endpoint."""

    def __init__(self, base_url: str, model: str, system_prompt: str, schema: dict,
                 num_ctx: int = 8192, timeout_s: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.name = model
        self._system_prompt = system_prompt
        self._schema = schema
        self._options = {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": 64}
        self._timeout_s = timeout_s
        self._session = requests.Session()
        self._supports_thinking: bool | None = None

    # --- server checks -------------------------------------------------
    def server_version(self) -> str:
        return self._get("/api/version")["version"]

    def installed_models(self) -> list[str]:
        return [m["name"] for m in self._get("/api/tags").get("models", [])]

    def capabilities(self) -> list[str]:
        resp = self._session.post(f"{self.base_url}/api/show", json={"model": self.name}, timeout=30)
        resp.raise_for_status()
        return resp.json().get("capabilities", [])

    def supports_thinking(self) -> bool:
        if self._supports_thinking is None:
            self._supports_thinking = "thinking" in self.capabilities()
        return self._supports_thinking

    def check_ready(self, min_version: str) -> str:
        """Raise OllamaError with a clear next step if the server is not ready."""
        try:
            version = self.server_version()
        except requests.RequestException as exc:
            raise OllamaError(
                f"Ollama does not answer at {self.base_url}. Start the Ollama app "
                "(or run 'ollama serve' in PowerShell), then run this cell again.") from exc
        if _version_tuple(version) < _version_tuple(min_version):
            raise OllamaError(f"Ollama {version} is too old. Install {min_version} or later.")
        if self.name not in self.installed_models() and f"{self.name}:latest" not in self.installed_models():
            raise OllamaError(
                f"Model '{self.name}' is not installed. In PowerShell, run: ollama pull {self.name}")
        return version

    # --- classification ------------------------------------------------
    def classify(self, prompt: str, images_b64: list[str]) -> Reply:
        body = {
            "model": self.name,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": prompt, "images": images_b64},
            ],
            "format": self._schema,
            "options": self._options,
            "stream": False,
            "keep_alive": "30m",
        }
        if self.supports_thinking():
            # A one-word answer needs no reasoning text, and reasoning is slow.
            body["think"] = False
        start = time.perf_counter()
        resp = self._session.post(f"{self.base_url}/api/chat", json=body, timeout=self._timeout_s)
        if resp.status_code != 200:
            raise OllamaError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        text = resp.json().get("message", {}).get("content", "")
        return Reply(text=text, seconds=time.perf_counter() - start)

    def unload(self) -> None:
        """Ask Ollama to free the GPU memory of this model now."""
        self._session.post(f"{self.base_url}/api/generate",
                           json={"model": self.name, "keep_alive": 0}, timeout=60)

    def _get(self, path: str) -> dict:
        resp = self._session.get(f"{self.base_url}{path}", timeout=10)
        resp.raise_for_status()
        return resp.json()


def _version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for piece in version.split("-")[0].split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)
