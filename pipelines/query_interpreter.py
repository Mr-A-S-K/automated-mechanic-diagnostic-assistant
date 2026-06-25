import json
import re
import argparse
from typing import Any, Dict, List

from openai_client import OpenAIClient

CODE_PATTERN = re.compile(r"\bP[0-9A-F]{4}\b", re.IGNORECASE)


def extract_obd_codes_locally(text: str) -> List[str]:
    """
    Local fallback extraction for exact OBD codes.
    Keeps us from relying only on the LLM for obvious code detection.
    """
    return sorted(set(code.upper() for code in CODE_PATTERN.findall(text or "")))


def clean_related_codes(codes: List[str]) -> List[str]:
    """
    Converts outputs like:
    'P0300 (Random/Multiple Cylinder Misfire Detected)'
    into:
    'P0300'
    """
    cleaned = []

    for item in codes or []:
        match = CODE_PATTERN.search(str(item))

        if match:
            code = match.group(0).upper()

            if code not in cleaned:
                cleaned.append(code)

    return cleaned


def normalize_search_queries(queries: List[str]) -> List[str]:
    output = []
    seen = set()

    for query in queries or []:
        query = re.sub(r"\s+", " ", str(query)).strip()

        if not query:
            continue

        key = query.lower()

        if key not in seen:
            seen.add(key)
            output.append(query)

    return output


def interpret_query(user_query: str) -> Dict[str, Any]:
    llm = OpenAIClient()

    prompt = f"""
You are an automotive diagnostic query interpreter.

Your job is NOT to diagnose the vehicle yet.
Your job is to convert a user's casual vehicle complaint into a structured search plan for a RAG system.

The user may not know OBD codes.
The user may describe symptoms casually.
Translate casual phrases into automotive diagnostic search language.

Return ONLY valid JSON with this exact structure:

{{
  "user_summary": "short plain-English summary of the complaint",
  "vehicle": {{
    "year": null,
    "make": null,
    "model": null
  }},
  "provided_obd_codes": [],
  "suspected_systems": [],
  "symptoms": [],
  "search_queries": [],
  "possible_related_codes": [],
  "severity_level": "Low | Moderate | High",
  "severity_reason": "brief reason",
  "needs_scan_tool": true,
  "confidence": "Low | Medium | High",
  "confidence_reason": "brief reason"
}}

Rules:
- If the user gives an exact OBD code, include it in provided_obd_codes.
- possible_related_codes must contain only OBD code strings like P0300, P0171, P0420.
For symptom-only engine complaints, always suggest likely broad OBD families.
Examples:
- rough idle, shaking, vibration, misfire symptoms → include P0300, P0314, P0301
- rough idle or idle issue → include P0506, P0507, P050D when relevant
- loss of power or hesitation → include P0171, P0174, P0420 when relevant
- lean/vacuum/MAF symptoms → include P0171, P0174, P0101 when relevant
Do not leave possible_related_codes empty if the symptoms clearly map to common OBD areas.
- search_queries should be useful for retrieving OBD diagnostic records.
- Include 4 to 8 search queries.
- Use automotive terms like rough idle, misfire, hesitation, reduced power, lean condition, fuel delivery, ignition coil, spark plug, vacuum leak, MAF sensor, catalytic converter restriction when relevant.
- Do not invent a make/model/year if not provided.
- If symptoms include flashing check engine light, overheating, brake failure, steering loss, smoke, or stalling while driving, severity should be High.
- If no OBD code is provided, needs_scan_tool should usually be true.
- Keep confidence lower when no OBD code or vehicle details are provided.

User complaint:
\"\"\"{user_query}\"\"\"
"""

    result = llm.generate_json(
        prompt=prompt,
        temperature=0.1,
        max_output_tokens=1600,
    )

    # Local cleanup and safety normalization
    local_codes = extract_obd_codes_locally(user_query)

    provided_codes = clean_related_codes(result.get("provided_obd_codes", []))
    possible_related_codes = clean_related_codes(result.get("possible_related_codes", []))

    for code in local_codes:
        if code not in provided_codes:
            provided_codes.append(code)

    result["provided_obd_codes"] = provided_codes
    result["possible_related_codes"] = possible_related_codes
    result["search_queries"] = normalize_search_queries(result.get("search_queries", []))

    # Make sure the original query is always part of retrieval context
    if user_query not in result["search_queries"]:
        result["search_queries"].insert(0, user_query)

    return result


def print_interpretation(result: Dict[str, Any]) -> None:
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="Interpret a casual vehicle complaint into a diagnostic search plan."
    )

    parser.add_argument(
        "query",
        type=str,
        help="Vehicle complaint, with or without OBD code."
    )

    args = parser.parse_args()

    result = interpret_query(args.query)
    print_interpretation(result)


if __name__ == "__main__":
    main()