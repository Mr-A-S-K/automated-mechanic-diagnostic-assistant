import requests
from bs4 import BeautifulSoup
import json
import re
from time import sleep
from pathlib import Path
from urllib.parse import urljoin, urlparse


BASE = "https://www.obd-codes.com"

RANGE_PAGES = [
    "/p00-codes", "/p01-codes", "/p02-codes", "/p03-codes",
    "/p04-codes", "/p05-codes", "/p06-codes", "/p07-codes",
    "/p08-codes", "/p09-codes", "/p20-codes", "/p21-codes",
    "/p22-codes", "/p23-codes", "/p24-codes", "/p25-codes",
    "/p26-codes", "/p27-codes", "/p28-codes", "/p34-codes"
]

HEADERS = {
    "User-Agent": "Mozilla/5.0"
}

CODE_PATTERN = re.compile(r"\bP[0-9A-F]{4}\b", re.IGNORECASE)


def fetch(url):
    response = requests.get(
        url,
        headers=HEADERS,
        timeout=(5, 20)
    )
    response.raise_for_status()
    return BeautifulSoup(response.text, "html.parser")


def clean_url(href):
    """
    Converts relative links into full URLs and keeps only OBD-Codes links.
    This intentionally does NOT over-filter the URL.
    The code validation is done from the anchor text instead.
    """
    full_url = urljoin(BASE, href)
    parsed = urlparse(full_url)

    if parsed.netloc not in ("www.obd-codes.com", "obd-codes.com"):
        return None

    clean_path = parsed.path.rstrip("/")
    return f"{BASE}{clean_path}"


def extract_links(page_url):
    soup = fetch(page_url)

    links = {}

    for a in soup.find_all("a", href=True):
        href = a["href"]
        text = a.get_text(" ", strip=True).upper()

        # This is the real fix:
        # Extract only valid P0000-style codes from visible text.
        match = CODE_PATTERN.search(text)

        if not match:
            continue

        code = match.group(0).upper()

        # Avoid accidentally accepting text where the code is not the main link label.
        # This keeps the original behavior but makes it cleaner.
        if not text.startswith(code):
            continue

        url = clean_url(href)

        if not url:
            continue

        # Optional sanity check:
        # Most valid individual code URLs contain the code in lowercase.
        # If not, skip it to avoid forum/search/navigation junk.
        if code.lower() not in url.lower():
            continue

        links[code] = url

    return links


def save_results(all_codes, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sorted_codes = dict(sorted(all_codes.items()))

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(sorted_codes, f, indent=2)

    print(f"\nTOTAL SAVED: {len(sorted_codes)}")
    print(f"Saved to {output_path}")


def main():
    all_codes = {}
    output_path = Path("scraper/data/discovered_codes.json")

    try:
        for page in RANGE_PAGES:
            url = BASE + page
            print(f"Scanning {url}")

            try:
                codes = extract_links(url)
                print(f" → {len(codes)} codes")

                all_codes.update(codes)

                sleep(0.5)

            except requests.exceptions.HTTPError as e:
                print(f"HTTP error for {url}: {e}")

            except requests.exceptions.Timeout:
                print(f"Timeout for {url}. Skipping.")

            except requests.exceptions.RequestException as e:
                print(f"Request failed for {url}: {e}")

            except Exception as e:
                print(f"Failed {url}: {e}")

    except KeyboardInterrupt:
        print("\nStopped manually. Saving partial results...")

    finally:
        save_results(all_codes, output_path)


if __name__ == "__main__":
    main()