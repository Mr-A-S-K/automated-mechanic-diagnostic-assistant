import argparse
import json
from typing import Any, Dict

from context_builder import retrieve_context
from llm_answer_engine import generate_diagnostic_answer


def run_diagnostic_chain(
    user_query: str,
    top_k_per_query: int = 4,
    max_results: int = 12,
    show_context: bool = False,
    show_interpretation: bool = False,
) -> Dict[str, Any]:
    context_package = retrieve_context(
        user_query=user_query,
        top_k_per_query=top_k_per_query,
        max_results=max_results,
    )

    answer = generate_diagnostic_answer(
        user_query=user_query,
        context_package=context_package,
    )

    return {
        "user_query": user_query,
        "interpretation": context_package.get("interpretation", {}),
        "retrieved_context": context_package.get("retrieved_context", []),
        "context_count": context_package.get("context_count", 0),
        "answer": answer,
        "show_context": show_context,
        "show_interpretation": show_interpretation,
    }


def print_final_output(result: Dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print("Automated Mechanic Diagnostic Assistant")
    print("=" * 88)

    print("\nUser question:")
    print(result["user_query"])

    if result.get("show_interpretation"):
        print("\n" + "-" * 88)
        print("Query Interpretation")
        print("-" * 88)
        print(json.dumps(result.get("interpretation", {}), indent=2))

    if result.get("show_context"):
        print("\n" + "-" * 88)
        print("Retrieved Context")
        print("-" * 88)

        for i, item in enumerate(result.get("retrieved_context", []), start=1):
            print(f"\n[{i}] {item.get('code')} | {item.get('title')} | {item.get('section')}")
            print(f"Reason: {item.get('retrieval_reason')}")
            print(f"Source: {item.get('source_url')}")
            print(f"Score: {item.get('score', 0.0):.4f}")

    print("\n" + "-" * 88)
    print("Diagnostic Answer")
    print("-" * 88)
    print(result["answer"])

    print("\n" + "=" * 88 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Run the full automated mechanic diagnostic pipeline."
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
        help="Show retrieved chunks used for the answer."
    )

    parser.add_argument(
        "--show-interpretation",
        action="store_true",
        help="Show LLM query interpretation."
    )

    args = parser.parse_args()

    result = run_diagnostic_chain(
        user_query=args.query,
        top_k_per_query=args.top_k_per_query,
        max_results=args.max_results,
        show_context=args.show_context,
        show_interpretation=args.show_interpretation,
    )

    print_final_output(result)


if __name__ == "__main__":
    main()