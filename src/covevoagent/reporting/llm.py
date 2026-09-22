"""LLM providers: DeepSeek (OpenAI-compatible HTTP) and an offline mock."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

# Where the credential file lives. Override with COVEVOAGENT_ENV if you prefer to
# keep secrets outside the source tree (recommended).
#   export COVEVOAGENT_ENV=~/.config/covevoagent/.env
ENV_PATH = Path(os.environ.get("COVEVOAGENT_ENV")
                or (Path(__file__).resolve().parents[1] / ".env"))


def load_env(path: Path = ENV_PATH) -> dict:
    env = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            env[key.strip()] = val.strip().strip('"').strip("'")
    return env


class DeepSeekProvider:
    """Minimal OpenAI-compatible chat client (tool calling supported)."""

    name = "deepseek"

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 base_url: str | None = None, timeout: int = 120):
        env = load_env()
        self.api_key = api_key or env.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
        self.model = model or env.get("DEEPSEEK_MODEL") or "deepseek-chat"
        self.base_url = (base_url or env.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")
        self.timeout = timeout
        if not self.api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is empty - paste the key after DEEPSEEK_API_KEY= in Agent/.env"
            )

    def chat(self, messages, tools=None, temperature=0.0) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": temperature}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:400]
            raise RuntimeError(f"DeepSeek HTTP {exc.code}: {detail}") from exc


class MockProvider:
    """Offline stand-in used to validate the evaluation harness without a key.

    It answers with scripted tool calls and then a brief that deliberately
    contains one number absent from every tool result, so the faithfulness
    metric has something to catch.
    """

    name = "mock"

    def __init__(self, inject_error: bool = True):
        self.inject_error = inject_error
        self._turn = 0

    def chat(self, messages, tools=None, temperature=0.0) -> dict:
        self._turn += 1
        if tools:  # guarded mode: walk a fixed tool script
            script = [
                ("batch_summary", {}),
                ("surveillance_caveats", {}),
                ("list_risk_mutations", {"kind": "fitness", "n": 3}),
            ]
            if self._turn <= len(script):
                name, args = script[self._turn - 1]
                return {"choices": [{"message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": f"call_{self._turn}", "type": "function",
                                    "function": {"name": name, "arguments": json.dumps(args)}}],
                }}]}
        brief = (
            "# Surveillance brief (mock)\n\n"
            "The current batch contains 3 sequences and 2 unique mutations. "
            "Lineage-defining mutation coverage was 37 of 38, with L455S not measured, "
            "so it is reported as an abstention rather than scored. "
            "Confidence in the ranking is high, with 92% agreement against held-out batches.\n"
        )
        return {"choices": [{"message": {"role": "assistant", "content": brief}}]}
