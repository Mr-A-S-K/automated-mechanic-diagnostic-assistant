import os
import json
import re
from typing import Any, Dict, Optional

from openai import OpenAI

try:
    from config import get_openai_model, require_openai_api_key
except ImportError:
    from pipelines.config import get_openai_model, require_openai_api_key

DEFAULT_MODEL = get_openai_model()


class OpenAIClient:
    def __init__(self, model: Optional[str] = None):
        self.api_key = require_openai_api_key()
        self.model = model or DEFAULT_MODEL
        self.client = OpenAI(api_key=self.api_key)

    def generate_text(
        self,
        prompt: str,
        temperature: float = 0.2,
        max_output_tokens: int = 1200,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            max_tokens=max_output_tokens,
            messages=[
                {
                    "role": "system",
                    "content": "You are a careful automotive diagnostic assistant. Use retrieved context when provided.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
        )

        return response.choices[0].message.content or ""

    def generate_json(
        self,
        prompt: str,
        temperature: float = 0.1,
        max_output_tokens: int = 1200,
    ) -> Dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            max_tokens=max_output_tokens,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "Return only valid JSON. Do not include markdown or explanations.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
        )

        text = response.choices[0].message.content or ""
        return parse_json_response(text)


def parse_json_response(text: str) -> Dict[str, Any]:
    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^```\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"OpenAI returned invalid JSON.\n\nRaw response:\n{cleaned}"
        ) from exc


if __name__ == "__main__":
    client = OpenAIClient()

    test_prompt = """
Analyze this vehicle complaint:
"My car shakes when idling and loses power."

Return this JSON structure:
{
  "summary": "...",
  "suspected_systems": [],
  "search_queries": [],
  "possible_related_codes": [],
  "severity_clues": []
}
"""

    result = client.generate_json(test_prompt)
    print(json.dumps(result, indent=2))
