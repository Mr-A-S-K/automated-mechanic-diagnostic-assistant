# scraper/validate_discovery.py

import json
import re
from pathlib import Path
from collections import Counter, defaultdict
from urllib.parse import urlparse


INPUT_PATH = Path("scraper/data/discovered_codes.json")

CODE_PATTERN = re.compile(r"^P[0-9A-F]{4}$", re.IGNORECASE)


def main():
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Total entries: {len(data)}")

    invalid_codes = []
    suspicious_urls = []
    code_url_mismatch = []

    path_counter = Counter()
    prefix_counter = Counter()
    domain_counter = Counter()

    for code, url in data.items():
        code_upper = code.upper()
        parsed = urlparse(url)
        path = parsed.path.lower().rstrip("/")

        domain_counter[parsed.netloc] += 1
        prefix_counter[code_upper[:3]] += 1
        path_counter[path] += 1

        if not CODE_PATTERN.match(code_upper):
            invalid_codes.append((code, url))

        if parsed.netloc not in ("www.obd-codes.com", "obd-codes.com"):
            suspicious_urls.append((code, url, "external domain"))

        if "/forums/" in path:
            suspicious_urls.append((code, url, "forum url"))

        if "/tsb/" in path:
            suspicious_urls.append((code, url, "tsb url"))

        if "/search" in path:
            suspicious_urls.append((code, url, "search url"))

        if code_upper.lower() not in path:
            code_url_mismatch.append((code, url))

    print("\nInvalid code keys:", len(invalid_codes))
    print("Suspicious URLs:", len(suspicious_urls))
    print("Code/URL mismatches:", len(code_url_mismatch))

    print("\nCounts by prefix:")
    for prefix, count in sorted(prefix_counter.items()):
        print(prefix, count)

    print("\nDomains:")
    for domain, count in domain_counter.most_common():
        print(domain, count)

    print("\nSample suspicious URLs:")
    for item in suspicious_urls[:25]:
        print(item)

    print("\nSample code/URL mismatches:")
    for item in code_url_mismatch[:25]:
        print(item)


if __name__ == "__main__":
    main()