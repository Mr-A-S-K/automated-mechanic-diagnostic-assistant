# scraper/validate_urls.py

import json
import requests
from pathlib import Path
from time import sleep


INPUT_PATH = Path("scraper/data/discovered_codes.json")

HEADERS = {
    "User-Agent": "Mozilla/5.0"
}


def main():
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        codes = json.load(f)

    reachable = {}
    failed = {}

    for i, (code, url) in enumerate(codes.items(), start=1):
        print(f"[{i}/{len(codes)}] Checking {code}: {url}")

        try:
            response = requests.get(url, headers=HEADERS, timeout=(5, 20))

            if response.status_code == 200:
                reachable[code] = url
            else:
                failed[code] = {
                    "url": url,
                    "status_code": response.status_code
                }

        except Exception as e:
            failed[code] = {
                "url": url,
                "error": str(e)
            }

        sleep(0.2)

    output_dir = Path("scraper/data")
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "reachable_codes.json").open("w", encoding="utf-8") as f:
        json.dump(reachable, f, indent=2)

    with (output_dir / "failed_codes.json").open("w", encoding="utf-8") as f:
        json.dump(failed, f, indent=2)

    print("\nValidation complete")
    print(f"Reachable: {len(reachable)}")
    print(f"Failed: {len(failed)}")
    print("Saved:")
    print(" - scraper/data/reachable_codes.json")
    print(" - scraper/data/failed_codes.json")


if __name__ == "__main__":
    main()