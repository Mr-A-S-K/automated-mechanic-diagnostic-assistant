import argparse
import json
import re
from typing import Any, Dict, List

from query_interpreter import interpret_query
from retriever import search


DEFAULT_MAX_RESULTS = 12
DEFAULT_TOP_K_PER_QUERY = 4


BROAD_RELATED_CODE_ORDER = [
    "P0300",  # random/multiple misfire
    "P0314",  # single cylinder misfire, cylinder not specified
    "P0301",  # cylinder 1 misfire
    "P0302",
    "P0303",
    "P0304",
    "P0171",  # lean bank 1
    "P0174",  # lean bank 2
    "P050D",  # cold start rough idle
    "P0506",  # idle lower than expected
    "P0507",  # idle higher than expected
    "P0420",  # catalyst efficiency
    "P0101",  # MAF range/performance
]


SECTION_ORDER = {
    "overview": 0,
    "description": 1,
    "symptoms": 2,
    "causes": 3,
    "solutions": 4,
    "full_context": 5,
}

IRRELEVANT_CODE_PATTERNS = [
    "glow plug",
    "fuel level sensor",
    "evaporative emission control system leak",
    "evap",
]


def is_weak_semantic_result(result: Dict[str, Any], user_query: str, interpretation: Dict[str, Any]) -> bool:
    """
    Filters obviously weak semantic matches.
    This does not remove exact-code matches or related-code matches.
    It only removes low-quality semantic noise.
    """

    reason = result.get("retrieval_reason", "").lower()

    if not reason.startswith("semantic search query"):
        return False

    code = str(result.get("code", "")).upper()
    title = str(result.get("title", "")).lower()
    text = str(result.get("text", "")).lower()
    section = str(result.get("section", "")).lower()

    combined_result_text = f"{title} {text}"
    query_text = " ".join([
        user_query,
        interpretation.get("user_summary", ""),
        " ".join(interpretation.get("symptoms", []) or []),
        " ".join(interpretation.get("suspected_systems", []) or []),
    ]).lower()

    # Remove obvious unrelated matches.
    for pattern in IRRELEVANT_CODE_PATTERNS:
        if pattern in combined_result_text:
            # Keep EVAP only if the user explicitly mentions EVAP/fuel smell/gas cap.
            if pattern in ["evap", "evaporative emission control system leak"]:
                if any(term in query_text for term in ["evap", "gas cap", "fuel smell", "fuel odor", "emissions leak"]):
                    return False
            return True

    # Remove glow plug diesel results unless the user says diesel/glow plug.
    if code.startswith("P067"):
        if not any(term in query_text for term in ["diesel", "glow plug"]):
            return True

    # Remove rich-condition semantic results when the exact provided code is lean,
    # unless the user also mentions rich/black smoke/fuel smell.
    provided_codes = clean_code_list(interpretation.get("provided_obd_codes", []) or [])
    if "P0171" in provided_codes or "P0174" in provided_codes:
        if "too rich" in title or "rich condition" in combined_result_text:
            if not any(term in query_text for term in ["rich", "black smoke", "fuel smell", "fuel odor"]):
                return True

    # Remove low-value description-only semantic chunks when we already have stronger exact-code context.
    if provided_codes and section == "description":
        score = float(result.get("score", 0.0))
        if score < 0.60:
            return True

    return False


def filter_weak_semantic_results(
    results: List[Dict[str, Any]],
    user_query: str,
    interpretation: Dict[str, Any],
) -> List[Dict[str, Any]]:
    filtered = []

    for result in results:
        if is_weak_semantic_result(result, user_query, interpretation):
            continue

        filtered.append(result)

    return filtered

def normalize_code(code: str) -> str:
    return str(code or "").strip().upper()


def clean_code_list(codes: List[str]) -> List[str]:
    output = []
    seen = set()

    for code in codes or []:
        code = normalize_code(code)

        if not re.fullmatch(r"P[0-9A-F]{4}", code):
            continue

        if code not in seen:
            seen.add(code)
            output.append(code)

    return output


def add_code_if_missing(codes: List[str], code: str) -> None:
    code = normalize_code(code)

    if code and code not in codes:
        codes.append(code)


def infer_fallback_related_codes(interpretation: Dict[str, Any], user_query: str) -> List[str]:
    """
    Adds broad related OBD codes when the LLM under-suggests codes.
    This is not replacing the LLM; it is a safety net for obvious symptom groups.
    """

    text_parts = [
        user_query,
        interpretation.get("user_summary", ""),
        " ".join(interpretation.get("symptoms", []) or []),
        " ".join(interpretation.get("suspected_systems", []) or []),
        " ".join(interpretation.get("search_queries", []) or []),
    ]

    combined = " ".join(text_parts).lower()

    fallback_codes = []

    misfire_terms = [
        "shake",
        "shakes",
        "shaking",
        "vibration",
        "rough idle",
        "misfire",
        "stumble",
        "hesitation",
        "spark plug",
        "ignition coil",
    ]

    lean_terms = [
        "lean",
        "vacuum leak",
        "maf",
        "mass air flow",
        "fuel trim",
        "air intake",
        "fuel delivery",
        "loss of power",
        "loses power",
    ]

    idle_terms = [
        "idle",
        "idling",
        "rough idle",
        "cold start",
        "stall at idle",
    ]

    catalyst_terms = [
        "catalyst",
        "catalytic",
        "rotten egg",
        "reduced power",
        "loss of power",
        "exhaust restriction",
    ]

    if any(term in combined for term in misfire_terms):
        fallback_codes.extend(["P0300", "P0314", "P0301"])

    if any(term in combined for term in lean_terms):
        fallback_codes.extend(["P0171", "P0174", "P0101"])

    if any(term in combined for term in idle_terms):
        fallback_codes.extend(["P050D", "P0506", "P0507"])

    if any(term in combined for term in catalyst_terms):
        fallback_codes.extend(["P0420"])

    return clean_code_list(fallback_codes)


def merge_related_codes(
    llm_related_codes: List[str],
    fallback_related_codes: List[str],
    provided_codes: List[str],
) -> List[str]:
    """
    Merges LLM-suggested and fallback related codes.
    Orders broad/general diagnostic codes first.
    """

    merged = []

    for code in clean_code_list(llm_related_codes):
        if code not in provided_codes:
            add_code_if_missing(merged, code)

    for code in fallback_related_codes:
        if code not in provided_codes:
            add_code_if_missing(merged, code)

    def code_rank(code: str) -> int:
        if code in BROAD_RELATED_CODE_ORDER:
            return BROAD_RELATED_CODE_ORDER.index(code)
        return 999

    merged.sort(key=code_rank)

    return merged


def retrieve_context(
    user_query: str,
    top_k_per_query: int = DEFAULT_TOP_K_PER_QUERY,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> Dict[str, Any]:
    """
    Builds retrieval context using:
    1. LLM query interpretation
    2. Exact OBD code lookup if provided
    3. Related-code lookup for symptom-only complaints
    4. FAISS semantic retrieval for supporting context
    """

    interpretation = interpret_query(user_query)

    all_results = []

    provided_codes = clean_code_list(interpretation.get("provided_obd_codes", []) or [])
    llm_related_codes = clean_code_list(interpretation.get("possible_related_codes", []) or [])
    search_queries = interpretation.get("search_queries", []) or []

    fallback_related_codes = infer_fallback_related_codes(
        interpretation=interpretation,
        user_query=user_query,
    )

    possible_related_codes = merge_related_codes(
        llm_related_codes=llm_related_codes,
        fallback_related_codes=fallback_related_codes,
        provided_codes=provided_codes,
    )

    interpretation["provided_obd_codes"] = provided_codes
    interpretation["possible_related_codes"] = possible_related_codes

    has_exact_code = len(provided_codes) > 0

    # 1. Exact provided OBD codes get highest priority.
    for code in provided_codes:
        for section in ["overview", "symptoms", "causes", "solutions", "full_context"]:
            section_results = search(
                query=f"{code} {user_query}",
                top_k=2,
                section_filter=section,
                code_filter=code,
            )

            for result in section_results:
                result["retrieval_reason"] = f"Exact provided OBD code match: {code}"
                result["retrieval_priority"] = 0
                result["retrieval_code_rank"] = 0
                result["retrieval_section_rank"] = SECTION_ORDER.get(result.get("section"), 99)
                all_results.append(result)

    # 2. Related OBD codes.
    # If the user gave symptoms only, these become the main anchor.
    # This prevents random cylinder-specific semantic matches from dominating.
    for code_index, code in enumerate(possible_related_codes[:8]):
        for section in ["overview", "symptoms", "causes", "solutions"]:
            related_results = search(
                query=f"{code} {user_query}",
                top_k=1,
                section_filter=section,
                code_filter=code,
            )

            for result in related_results:
                result["retrieval_reason"] = f"Possible related OBD code: {code}"

                if has_exact_code:
                    result["retrieval_priority"] = 2
                else:
                    result["retrieval_priority"] = 0

                result["retrieval_code_rank"] = code_index
                result["retrieval_section_rank"] = SECTION_ORDER.get(result.get("section"), 99)
                all_results.append(result)

    # 3. LLM-generated semantic search queries.
    for query in search_queries[:8]:
        query_results = search(
            query=query,
            top_k=top_k_per_query,
            section_filter=None,
            code_filter=None,
        )

        for result in query_results:
            result["retrieval_reason"] = f"Semantic search query: {query}"

            if has_exact_code:
                result["retrieval_priority"] = 1
            else:
                result["retrieval_priority"] = 2

            result["retrieval_code_rank"] = 999
            result["retrieval_section_rank"] = SECTION_ORDER.get(result.get("section"), 99)
            all_results.append(result)

    deduped_results = dedupe_results(all_results)

    filtered_results = filter_weak_semantic_results(
        results=deduped_results,
        user_query=user_query,
        interpretation=interpretation,
)

    filtered_results.sort(
        key=lambda item: (
            item.get("retrieval_priority", 99),
            item.get("retrieval_code_rank", 999),
            item.get("retrieval_section_rank", 99),
            -item.get("score", 0.0),
    )
)

    final_results = filtered_results[:max_results]
    return {
        "user_query": user_query,
        "interpretation": interpretation,
        "retrieved_context": final_results,
        "context_count": len(final_results),
    }


def dedupe_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    deduped = []

    for result in results:
        chunk_id = result.get("chunk_id")

        if not chunk_id:
            chunk_id = f"{result.get('code')}::{result.get('section')}::{result.get('text', '')[:50]}"

        if chunk_id in seen:
            continue

        seen.add(chunk_id)
        deduped.append(result)

    return deduped


def build_context_text(results: List[Dict[str, Any]]) -> str:
    blocks = []

    for i, result in enumerate(results, start=1):
        code = result.get("code", "Unknown")
        title = result.get("title", "Unknown title")
        section = result.get("section", "unknown")
        score = result.get("score", 0.0)
        source_url = result.get("source_url", "")
        reason = result.get("retrieval_reason", "")
        text = result.get("text", "")

        block = f"""
[Context {i}]
Code: {code}
Title: {title}
Section: {section}
Score: {score:.4f}
Retrieval reason: {reason}
Source: {source_url}

{text}
""".strip()

        blocks.append(block)

    return "\n\n" + ("-" * 80 + "\n\n").join(blocks)


def print_context_package(package: Dict[str, Any]) -> None:
    interpretation = package["interpretation"]
    results = package["retrieved_context"]

    print("\n" + "=" * 88)
    print("LLM-Guided Retrieval Context")
    print("=" * 88)

    print("\nUser query")
    print(f"- {package['user_query']}")

    print("\nInterpreted summary")
    print(f"- {interpretation.get('user_summary')}")

    print("\nVehicle")
    vehicle = interpretation.get("vehicle", {})
    print(f"- Year: {vehicle.get('year')}")
    print(f"- Make: {vehicle.get('make')}")
    print(f"- Model: {vehicle.get('model')}")

    print("\nProvided OBD codes")
    provided_codes = interpretation.get("provided_obd_codes", [])
    if provided_codes:
        for code in provided_codes:
            print(f"- {code}")
    else:
        print("- None")

    print("\nSuspected systems")
    for system in interpretation.get("suspected_systems", []):
        print(f"- {system}")

    print("\nSymptoms")
    for symptom in interpretation.get("symptoms", []):
        print(f"- {symptom}")

    print("\nSearch queries generated by LLM")
    for query in interpretation.get("search_queries", []):
        print(f"- {query}")

    print("\nPossible related codes")
    related_codes = interpretation.get("possible_related_codes", [])
    if related_codes:
        for code in related_codes:
            print(f"- {code}")
    else:
        print("- None suggested")

    print("\nRetrieved chunks")

    if not results:
        print("- No context retrieved.")
    else:
        for i, result in enumerate(results, start=1):
            print("\n" + "-" * 88)
            print(f"Rank: {i}")
            print(f"Code: {result.get('code')}")
            print(f"Title: {result.get('title')}")
            print(f"Section: {result.get('section')}")
            print(f"Score: {result.get('score', 0.0):.4f}")
            print(f"Reason: {result.get('retrieval_reason')}")
            print(f"Source: {result.get('source_url')}")

            text = result.get("text", "")
            preview = text[:700]

            print("\nPreview:")
            print(preview)

            if len(text) > 700:
                print("... [truncated]")

    print("\n" + "=" * 88 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Build LLM-guided retrieval context for vehicle diagnostics."
    )

    parser.add_argument(
        "query",
        type=str,
        help="Vehicle complaint, with or without OBD code."
    )

    parser.add_argument(
        "--top-k-per-query",
        type=int,
        default=DEFAULT_TOP_K_PER_QUERY,
        help="Number of FAISS results to retrieve per LLM search query."
    )

    parser.add_argument(
        "--max-results",
        type=int,
        default=DEFAULT_MAX_RESULTS,
        help="Maximum deduplicated chunks to keep."
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full context package as JSON."
    )

    args = parser.parse_args()

    package = retrieve_context(
        user_query=args.query,
        top_k_per_query=args.top_k_per_query,
        max_results=args.max_results,
    )

    if args.json:
        print(json.dumps(package, indent=2))
    else:
        print_context_package(package)


if __name__ == "__main__":
    main()