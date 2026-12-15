"""A minimal tool-calling agent for Hugging Face chat models (Qwen2.5-style <tool_call> tags)."""

from __future__ import annotations

import json
import re

from .core import ToolRegistry

_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)


def parse_tool_calls(text: str) -> tuple[list[dict], str]:
    """Return ([{"name", "arguments"} or {"invalid": raw}], text outside the tool calls)."""
    calls = []
    for raw in _CALL.findall(text):
        try:
            obj = json.loads(raw)
            if not isinstance(obj, dict) or "name" not in obj:
                raise ValueError("missing 'name'")
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
            calls.append({"name": obj["name"], "arguments": args})
        except (ValueError, json.JSONDecodeError):
            calls.append({"invalid": raw})
    visible = _CALL.sub("", text).strip()
    return calls, visible


class HFToolAgent:
    def __init__(self, model, tokenizer, system_prompt: str = "", temperature: float = 0.0,
                 max_steps: int = 6, max_new_tokens: int = 256, seed: int = 0):
        self.model, self.tok = model, tokenizer
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_steps = max_steps
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self._runs = 0
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    def _render(self, messages: list[dict], tools: list[dict]) -> str:
        if getattr(self.tok, "chat_template", None):
            return self.tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
        # Plain fallback for models without a chat template.
        head = "Tools (call with <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>):\n"
        head += "\n".join(json.dumps(t) for t in tools)
        body = "\n".join(f"{m['role']}: {m.get('content') or json.dumps(m.get('tool_calls'))}" for m in messages)
        return f"{head}\n{body}\nassistant:"

    def _generate(self, prompt: str) -> str:
        import torch

        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        sample = self.temperature > 0
        torch.manual_seed(self.seed + self._runs)
        with torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=self.max_new_tokens, do_sample=sample,
                temperature=self.temperature if sample else None, top_p=None, top_k=None,
                pad_token_id=self.tok.pad_token_id,
            )
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def run(self, prompt: str, registry: ToolRegistry) -> str:
        self._runs += 1
        messages = ([{"role": "system", "content": self.system_prompt}] if self.system_prompt else [])
        messages.append({"role": "user", "content": prompt})
        tools = registry.schemas()
        for _ in range(self.max_steps):
            registry.trace.steps += 1
            text = self._generate(self._render(messages, tools))
            calls, visible = parse_tool_calls(text)
            if not calls:
                return visible
            good = [c for c in calls if "invalid" not in c]
            messages.append({
                "role": "assistant", "content": visible,
                "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in good],
            })
            for c in calls:
                if "invalid" in c:
                    result = registry.call("_malformed_call", {"raw": c["invalid"][:200]})
                else:
                    result = registry.call(c["name"], c["arguments"])
                messages.append({"role": "tool", "content": result})
        raise RuntimeError(f"no final answer after {self.max_steps} steps")
