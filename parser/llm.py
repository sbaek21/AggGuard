"""Tiny Ollama chat client (local, no API keys)."""
import requests


class OllamaClient:
    def __init__(self, model="llama3.2", host="http://localhost:11434", timeout=120):
        self.model, self.host, self.timeout = model, host, timeout

    def chat(self, messages):
        r = requests.post(
            f"{self.host}/api/chat",
            json={"model": self.model, "messages": messages, "stream": False, "format": "json",
                  "options": {"temperature": 0}},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]
