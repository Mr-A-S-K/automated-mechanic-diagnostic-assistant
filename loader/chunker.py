import json
import re
from pathlib import Path


INPUT_PATH = Path("scraper/data/obd_codes_clean.json")
OUTPUT_PATH = Path("loader/data/obd_chunks.json")
REPORT_PATH = Path("loader/data/chunking_report.json")


def normalize_text(text):
    if text is None:
        return ""

    text = str(text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def list_to_text(items):
    if not isinstance(items, list):
        return ""

    cleaned_items = []

    for item in items:
        item = normalize_text(item)

        if item:
            cleaned_items.append(f"- {item}")

    return "\n".join(cleaned_items)


def make_chunk_id(code, section):
    return f"{code}_{section}".lower()


def build_section_chunk(record, section, section_title, content):
    code = record.get("code", "")
    title = record.get("title", "")
    source_url = record.get("source_url", "")

    content = normalize_text(content)

    if not content:
        return None

    text = (
        f"OBD-II Code: {code}\n"
        f"Title: {title}\n"
        f"Section: {section_title}\n\n"
        f"{content}"
    ).strip()

    return {
        "chunk_id": make_chunk_id(code, section),
        "code": code,
        "title": title,
        "section": section,
        "section_title": section_title,
        "text": text,
        "source_url": source_url,
        "metadata": {
            "code": code,
            "title": title,
            "section": section,
            "source_url": source_url
        }
    }


def build_list_section_chunk(record, section, section_title, items):
    code = record.get("code", "")
    title = record.get("title", "")
    source_url = record.get("source_url", "")

    content = list_to_text(items)

    if not content:
        return None

    text = (
        f"OBD-II Code: {code}\n"
        f"Title: {title}\n"
        f"Section: {section_title}\n\n"
        f"{content}"
    ).strip()

    return {
        "chunk_id": make_chunk_id(code, section),
        "code": code,
        "title": title,
        "section": section,
        "section_title": section_title,
        "text": text,
        "source_url": source_url,
        "metadata": {
            "code": code,
            "title": title,
            "section": section,
            "source_url": source_url
        }
    }


def build_full_context_chunk(record):
    code = record.get("code", "")
    title = record.get("title", "")
    source_url = record.get("source_url", "")

    generic_description = normalize_text(record.get("generic_description", ""))
    overview = normalize_text(record.get("overview", ""))
    symptoms = list_to_text(record.get("symptoms", []))
    causes = list_to_text(record.get("causes", []))
    solutions = list_to_text(record.get("solutions", []))

    parts = [
        f"OBD-II Code: {code}",
        f"Title: {title}",
    ]

    if overview:
        parts.append(f"\nOverview:\n{overview}")

    if generic_description:
        parts.append(f"\nDescription:\n{generic_description}")

    if symptoms:
        parts.append(f"\nSymptoms:\n{symptoms}")

    if causes:
        parts.append(f"\nCauses:\n{causes}")

    if solutions:
        parts.append(f"\nDiagnostic / Repair Guidance:\n{solutions}")

    text = "\n".join(parts).strip()

    if not text:
        return None

    return {
        "chunk_id": make_chunk_id(code, "full_context"),
        "code": code,
        "title": title,
        "section": "full_context",
        "section_title": "Full Diagnostic Context",
        "text": text,
        "source_url": source_url,
        "metadata": {
            "code": code,
            "title": title,
            "section": "full_context",
            "source_url": source_url
        }
    }


def chunk_record(record):
    chunks = []

    overview_chunk = build_section_chunk(
        record=record,
        section="overview",
        section_title="Overview",
        content=record.get("overview", "")
    )

    description_chunk = build_section_chunk(
        record=record,
        section="description",
        section_title="Description",
        content=record.get("generic_description", "")
    )

    symptoms_chunk = build_list_section_chunk(
        record=record,
        section="symptoms",
        section_title="Symptoms",
        items=record.get("symptoms", [])
    )

    causes_chunk = build_list_section_chunk(
        record=record,
        section="causes",
        section_title="Causes",
        items=record.get("causes", [])
    )

    solutions_chunk = build_list_section_chunk(
        record=record,
        section="solutions",
        section_title="Diagnostic / Repair Guidance",
        items=record.get("solutions", [])
    )

    full_context_chunk = build_full_context_chunk(record)

    for chunk in [
        overview_chunk,
        description_chunk,
        symptoms_chunk,
        causes_chunk,
        solutions_chunk,
        full_context_chunk,
    ]:
        if chunk:
            chunks.append(chunk)

    return chunks


def validate_chunks(chunks):
    chunk_ids = [chunk.get("chunk_id") for chunk in chunks]
    duplicate_chunk_ids = sorted({
        chunk_id
        for chunk_id in chunk_ids
        if chunk_ids.count(chunk_id) > 1
    })

    section_counts = {}

    for chunk in chunks:
        section = chunk.get("section", "unknown")
        section_counts[section] = section_counts.get(section, 0) + 1

    empty_text_chunks = [
        chunk.get("chunk_id")
        for chunk in chunks
        if not normalize_text(chunk.get("text", ""))
    ]

    return {
        "total_chunks": len(chunks),
        "section_counts": section_counts,
        "duplicate_chunk_ids": duplicate_chunk_ids,
        "duplicate_chunk_id_count": len(duplicate_chunk_ids),
        "empty_text_chunks": empty_text_chunks,
        "empty_text_chunk_count": len(empty_text_chunks)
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

    all_chunks = []

    for record in records:
        record_chunks = chunk_record(record)
        all_chunks.extend(record_chunks)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)

    report = validate_chunks(all_chunks)

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Chunking complete")
    print(f"Input records: {len(records)}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Output saved to: {OUTPUT_PATH}")
    print(f"Report saved to: {REPORT_PATH}")

    print("\nChunks by section:")
    for section, count in sorted(report["section_counts"].items()):
        print(f"  {section}: {count}")

    print(f"\nDuplicate chunk IDs: {report['duplicate_chunk_id_count']}")
    print(f"Empty text chunks: {report['empty_text_chunk_count']}")


if __name__ == "__main__":
    main()