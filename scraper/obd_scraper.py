import json
import re
from pathlib import Path


INPUT_PATH = Path("scraper/data/obd_codes.json")
OUTPUT_PATH = Path("scraper/data/obd_codes_clean.json")
REPORT_PATH = Path("scraper/data/obd_cleaning_report.json")


REQUIRED_FIELDS = [
    "code",
    "title",
    "generic_description",
    "overview",
    "symptoms",
    "causes",
    "solutions",
    "source_url",
]


HEADING_PATTERNS = [
    r"^symptoms of (?:a|an)?\s*p[0-9a-f]{4}.*may include:?$",
    r"^symptoms of this.*may include:?$",
    r"^symptoms may include:?$",
    r"^possible symptoms.*:?$",

    r"^causes for (?:this|the)?\s*(?:code|p[0-9a-f]{4}).*may include:?$",
    r"^potential causes.*may include:?$",
    r"^potential causes.*:?$",
    r"^causes may include:?$",
    r"^causes for this code may include:?$",

    r"^possible solutions.*:?$",
    r"^some recommended troubleshooting.*:?$",
    r"^recommended troubleshooting.*:?$",
    r"^diagnostic and repair procedures.*:?$",
    r"^diagnostic steps.*:?$",
    r"^repair procedures.*:?$",
    r"^a good starting point.*technical service bulletins.*$",
]


TRAILING_DESCRIPTION_PATTERNS = [
    r"\s*Symptoms of (?:a|an)?\s*P[0-9A-F]{4}.*?may include:\s*$",
    r"\s*Symptoms of this.*?may include:\s*$",
    r"\s*Causes for this.*?may include:\s*$",
    r"\s*Potential causes.*?may include:\s*$",
    r"\s*If you still need help.*$",
    r"\s*Please post your question.*$",
]


NOISY_ITEM_PATTERNS = [
    r"^advertisement$",
    r"^related dtc.*$",
    r"^related trouble codes.*$",
    r"^other related dtcs?:.*$",
    r"^other .* dtc codes:.*$",
    r"^other reading.*$",
    r"^need more help.*$",
    r"^if you still need help.*$",
    r"^please post your question.*$",
    r"^discuss.*forums?.*$",
]


def normalize_spaces(text):
    if text is None:
        return ""

    text = str(text)
    text = text.replace("\xa0", " ")
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_title(title):
    title = normalize_spaces(title)

    # Remove leading dash artifacts like:
    # - "A" Camshaft Position...
    title = re.sub(r"^\s*[-–—]\s*", "", title)

    # Remove duplicated generic site text if it appears
    title = title.replace("OBD-II Trouble Code Technical Description", "")
    title = title.replace("OBD-II Trouble Code", "OBD-II Trouble Code").strip()

    return title


def is_heading_only_item(text):
    text_clean = normalize_spaces(text)
    lowered = text_clean.lower().strip()

    if not lowered:
        return True

    for pattern in HEADING_PATTERNS:
        if re.match(pattern, lowered, flags=re.IGNORECASE):
            return True

    return False


def is_noisy_item(text):
    lowered = normalize_spaces(text).lower().strip()

    if not lowered:
        return True

    for pattern in NOISY_ITEM_PATTERNS:
        if re.match(pattern, lowered, flags=re.IGNORECASE):
            return True

    return False


def clean_list(items):
    if not isinstance(items, list):
        return []

    cleaned = []
    seen = set()

    for item in items:
        item = normalize_spaces(item)
        item = item.lstrip("-•* ").strip()

        if not item:
            continue

        if is_heading_only_item(item):
            continue

        if is_noisy_item(item):
            continue

        key = item.lower()

        if key not in seen:
            cleaned.append(item)
            seen.add(key)

    return cleaned


def clean_description(text):
    text = normalize_spaces(text)

    for pattern in TRAILING_DESCRIPTION_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()

    # Remove repeated spaces after cleanup
    text = normalize_spaces(text)

    return text


def clean_overview(text):
    text = normalize_spaces(text)

    # Avoid overview becoming too noisy from repeated headings.
    text = re.sub(r"\s*Symptoms of P[0-9A-F]{4}.*?may include:\s*$", "", text, flags=re.IGNORECASE)
    text = normalize_spaces(text)

    return text


def clean_record(record):
    cleaned = {}

    for field in REQUIRED_FIELDS:
        if field not in record:
            if field in ["symptoms", "causes", "solutions"]:
                cleaned[field] = []
            else:
                cleaned[field] = ""
        else:
            cleaned[field] = record[field]

    cleaned["code"] = normalize_spaces(cleaned["code"]).upper()
    cleaned["title"] = clean_title(cleaned["title"])
    cleaned["generic_description"] = clean_description(cleaned["generic_description"])
    cleaned["overview"] = clean_overview(cleaned["overview"])
    cleaned["symptoms"] = clean_list(cleaned["symptoms"])
    cleaned["causes"] = clean_list(cleaned["causes"])
    cleaned["solutions"] = clean_list(cleaned["solutions"])
    cleaned["source_url"] = normalize_spaces(cleaned["source_url"])

    return cleaned


def validate_cleaned(records):
    total = len(records)

    field_counts = {
        "title": 0,
        "generic_description": 0,
        "overview": 0,
        "symptoms": 0,
        "causes": 0,
        "solutions": 0,
        "source_url": 0,
    }

    empty_records = []
    weak_records = []
    duplicate_codes = {}

    seen_codes = {}

    for record in records:
        code = record.get("code", "")

        if code in seen_codes:
            duplicate_codes[code] = duplicate_codes.get(code, 1) + 1
        else:
            seen_codes[code] = True

        for field in field_counts:
            value = record.get(field)

            if isinstance(value, str) and value.strip():
                field_counts[field] += 1
            elif isinstance(value, list) and len(value) > 0:
                field_counts[field] += 1

        useful_count = 0

        for field in ["title", "generic_description", "overview", "symptoms", "causes", "solutions"]:
            value = record.get(field)

            if isinstance(value, str) and value.strip():
                useful_count += 1
            elif isinstance(value, list) and len(value) > 0:
                useful_count += 1

        if useful_count == 0:
            empty_records.append(code)
        elif useful_count <= 2:
            weak_records.append(code)

    return {
        "total_records": total,
        "field_counts": field_counts,
        "field_coverage_percent": {
            field: round((count / total) * 100, 2) if total else 0
            for field, count in field_counts.items()
        },
        "duplicate_codes": duplicate_codes,
        "duplicate_count": len(duplicate_codes),
        "empty_records": empty_records,
        "empty_record_count": len(empty_records),
        "weak_records": weak_records,
        "weak_record_count": len(weak_records),
    }


def main():
    if not INPUT_PATH.exists():
        print(f"Input file not found: {INPUT_PATH}")
        return

    with INPUT_PATH.open("r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        print("Input JSON must be a list of OBD code records.")
        return

    cleaned_records = []

    for record in records:
        cleaned_records.append(clean_record(record))

    cleaned_records = sorted(cleaned_records, key=lambda x: x.get("code", ""))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(cleaned_records, f, indent=2)

    report = validate_cleaned(cleaned_records)

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Cleaning complete")
    print(f"Input records: {len(records)}")
    print(f"Cleaned records: {len(cleaned_records)}")
    print(f"Output saved to: {OUTPUT_PATH}")
    print(f"Report saved to: {REPORT_PATH}")

    print("\nField coverage after cleaning:")
    for field, count in report["field_counts"].items():
        percent = report["field_coverage_percent"][field]
        print(f"  {field}: {count}/{report['total_records']} ({percent}%)")

    print(f"\nDuplicate codes: {report['duplicate_count']}")
    print(f"Empty records: {report['empty_record_count']}")
    print(f"Weak records: {report['weak_record_count']}")


if __name__ == "__main__":
    main()