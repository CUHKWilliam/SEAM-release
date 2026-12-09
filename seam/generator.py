"""VLM constraint program generator using SEAM's compositional vocabulary."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from .programs import compile_cost_expression, extract_answer_block


def encode_image_file(image_path: str | Path) -> str:
    """Encode an image file as base64 for OpenAI-compatible vision requests."""
    data = Path(image_path).read_bytes()
    return base64.b64encode(data).decode("utf-8")


class SEAMConstraintGenerator:
    """Generate SEAM cost expressions from natural-language tasks and observations."""

    def __init__(
        self,
        database_dir: str | Path = "knowledge_database",
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
        top_p: float = 0.5,
    ):
        self.database_dir = Path(database_dir)
        self.model = model or os.environ.get("SEAM_VLM_MODEL", "gpt-4o")
        self.api_key = api_key or os.environ.get("SEAM_VLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url or os.environ.get("SEAM_VLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        self.temperature = temperature
        self.top_p = top_p
        self._client = None

        self.helper_signatures = self._list_entries(self.database_dir / "helper_functions")
        self.cost_signatures = self._list_entries(self.database_dir / "elementary_cost_functions")
        self.action_templates = self._load_action_templates(self.database_dir / "elementary_action")

    @staticmethod
    def _list_entries(root: Path) -> list[str]:
        if not root.is_dir():
            return []
        entries = []
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.name.startswith("."):
                entries.append(path.name)
        return entries

    @staticmethod
    def _load_action_templates(root: Path) -> dict[str, str]:
        if not root.is_dir():
            return {}
        return {
            path.name: path.read_text().strip()
            for path in sorted(root.iterdir())
            if path.is_file() and not path.name.startswith(".")
        }

    def _get_client(self):
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(
                    "Set SEAM_VLM_API_KEY or OPENAI_API_KEY before calling the VLM constraint generator."
                )
            from openai import OpenAI

            kwargs = {"api_key": self.api_key}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def build_cost_prompt(self, instruction: str, *, reference_template: str = "") -> str:
        """Build the SEAM compositional cost-generation prompt."""
        return (
            f"We are accomplishing the task: {instruction}.\n"
            "Given the observation image, compose the cost function for the next stage "
            "using the helper functions and elementary cost functions below.\n"
            "Rules:\n"
            "1. Use specific object part names (e.g., 'spout of cup', 'knob of lid', 'center of bowl').\n"
            "2. Respect parameter types in the function signatures.\n"
            "3. Return the composed expression inside <answer>...</answer>.\n\n"
            f"Reference template:\n{reference_template or 'None'}\n\n"
            f"Helper functions: {self.helper_signatures}\n"
            f"Elementary cost functions: {self.cost_signatures}\n\n"
            "<thinking>\nreasoning\n</thinking>\n"
            "<answer>\ncost_fn_1 + cost_fn_2\n</answer>"
        )

    def generate_cost_expression(self, instruction: str, image_path: str | Path, *, reference_template: str = "") -> str:
        """Query the configured VLM and return the raw `<answer>` cost expression."""
        client = self._get_client()
        img_b64 = encode_image_file(image_path)
        prompt = self.build_cost_prompt(instruction, reference_template=reference_template)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        kwargs = {"model": self.model, "messages": messages}
        if "o1" not in self.model:
            kwargs.update(temperature=self.temperature, top_p=self.top_p)
        completion = client.chat.completions.create(**kwargs)
        reply = completion.choices[0].message.content or ""
        return extract_answer_block(reply)

    def compile_stage_cost(self, response_text: str, bindings: dict):
        """Compile a generated or cached `<answer>` block against scene vocabulary bindings."""
        return compile_cost_expression(response_text, bindings)
