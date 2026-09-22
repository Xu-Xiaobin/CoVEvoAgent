#!/usr/bin/env python
"""Verify the DeepSeek key in .env is present and usable."""
import sys
from pathlib import Path

from covevoagent.reporting.llm import DeepSeekProvider, load_env

env = load_env()
key = env.get("DEEPSEEK_API_KEY", "")
if not key:
    print("[x] DEEPSEEK_API_KEY in .env is still empty - paste the key after the equals sign")
    sys.exit(1)
print(f"[i] key is set: {key[:6]}...{key[-4:]} (length {len(key)}), model={env.get('DEEPSEEK_MODEL')}")
try:
    prov = DeepSeekProvider()
    resp = prov.chat([{"role": "user", "content": "Reply with the single word: ready"}])
    print("[ok] API is reachable, model replied:", resp["choices"][0]["message"]["content"].strip()[:80])
    print("[i] usage:", resp.get("usage"))
except Exception as exc:
    print("[x] call failed:", exc)
    sys.exit(1)
