import argparse
import json
from typing import Any, Dict, List

from context_builder import retrieve_context, build_context_text
from openai_client import OpenAIClient


DEFAULT_MAX_CONTEXT_CHARS = 10000


def trim_context_text(context_text: str, max_chars: int = DEFAULT_MAX_CONTEXT_CHARS) -> str:
    if len(context_text) <= max_chars:
        return context_text

    return context_text[:max_chars] + "\n\n[Context truncated due to length]"


def generate_diagnostic_answer(
    user_query: str,
    context_package: Dict[str, Any],
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    interpretation = context_package.get("interpretation", {})
    retrieved_context = context_package.get("retrieved_context", [])

    context_text = build_context_text(retrieved_context)
    context_text = trim_context_text(context_text, max_chars=max_context_chars)

    prompt = f"""
You are an automotive diagnostic assistant for non-technical users.

Your job:
- Explain what may be wrong with the vehicle.
- Use ONLY the retrieved diagnostic context as evidence.
- Do NOT claim this is a confirmed diagnosis.
- Do NOT invent repairs, prices, or procedures not supported by the context.
- If no OBD code was provided, tell the user that a scan tool is recommended.
- If an OBD code was provided, prioritize that code.
- Keep the answer practical, clear, and easy to understand.

User question:
{user_query}

Interpreted query:
{json.dumps(interpretation, indent=2)}

Retrieved diagnostic context:
{context_text}

Write the answer using this structure:

1. Quick summary
2. Most likely issue area
3. Likely causes
4. What to check first
5. Related OBD codes to look for
6. Severity
7. Confidence
8. Source notes

Important rules:
- Mention that the answer is based on generic OBD-II diagnostic information.
- If symptoms include shaking, rough idle, hesitation, or power loss, explain that misfire, fuel delivery, air intake/vacuum leak, or lean condition can be possible areas only if supported by the retrieved context.
- If the retrieved context includes exact OBD code chunks, use those first.
- If the context includes source URLs, mention them under source notes.
- Do not overstate certainty.
"""

    client = OpenAIClient()

    answer = client.generate_text(
        prompt=prompt,
        temperature=0.2,
        max_output_tokens=1800,
    )

    return answer.strip()


def run_diagnostic_answer(
    user_query: str,
    top_k_per_query: int = 4,
    max_results: int = 12,
    show_context: bool = False,
) -> str:
    context_package = retrieve_context(
        user_query=user_query,
        top_k_per_query=top_k_per_query,
        max_results=max_results,
    )

    if show_context:
        print("\n" + "=" * 88)
        print("Retrieved Context Package")
        print("=" * 88)
        print(json.dumps(context_package, indent=2))
        print("=" * 88 + "\n")

    return generate_diagnostic_answer(
        user_query=user_query,
        context_package=context_package,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate a user-facing diagnostic answer using retrieved OBD context."
    )

    parser.add_argument(
        "query",
        type=str,
        help="Vehicle complaint, with or without OBD code."
    )

    parser.add_argument(
        "--top-k-per-query",
        type=int,
        default=4,
        help="Number of FAISS results per search query."
    )

    parser.add_argument(
        "--max-results",
        type=int,
        default=12,
        help="Maximum retrieved context chunks."
    )

    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Print retrieved context package before final answer."
    )

    args = parser.parse_args()

    answer = run_diagnostic_answer(
        user_query=args.query,
        top_k_per_query=args.top_k_per_query,
        max_results=args.max_results,
        show_context=args.show_context,
    )

    print("\n" + "=" * 88)
    print("Diagnostic Answer")
    print("=" * 88)
    print(answer)
    print("=" * 88 + "\n")


if __name__ == "__main__":
    main()