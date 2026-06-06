import json
import os
import sys
import time

# Add src/ to the path so I can import my helpers
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import requests
from dotenv import load_dotenv

from load_data import PROJECT_ROOT, load_config
from logging_setup import get_logger

log = get_logger(__file__)

# Get the API key from .env
load_dotenv()
API_KEY = os.getenv("COMPANIES_HOUSE_API_KEY")
if not API_KEY:
    print("ERROR: No COMPANIES_HOUSE_API_KEY in .env")
    sys.exit(1)

# Companies House endpoints
SEARCH_URL = "https://api.company-information.service.gov.uk/search/companies"
COMPANY_URL = "https://api.company-information.service.gov.uk/company/{}"

# Paths
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CACHE_DIR = os.path.join(DATA_DIR, "api_cache")
EXCEL_PATH = os.path.join(DATA_DIR, "300-list.xlsx")
OUTPUT_CSV = os.path.join(DATA_DIR, "sic_code_results.csv")


def fetch_with_cache(url, cache_key):
    # Check cache first
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"{cache_key}.json")
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            return json.load(f)

    # Not cached, call the API.
    # Companies House uses HTTP basic auth: API key as username, empty password.
    auth = (API_KEY, "")

    for attempt in range(3):
        try:
            resp = requests.get(url, auth=auth, timeout=10)

            # Rate limited - wait a minute then try again
            if resp.status_code == 429:
                log.warning(f"Rate limited, sleeping 60s (attempt {attempt+1})")
                time.sleep(60)
                continue

            # 404 = company doesn't exist
            if resp.status_code == 404:
                with open(cache_file, "w") as f:
                    f.write("null")
                return None

            resp.raise_for_status()
            data = resp.json()

            # Save to cache
            with open(cache_file, "w") as f:
                json.dump(data, f)

            return data

        except Exception as e:
            log.warning(f"Attempt {attempt+1} failed: {e}")
            # Exponential backoff (2s, 4s, 8s)
            time.sleep(2 ** (attempt + 1))

    log.error(f"Gave up after 3 attempts for {url}")
    return None


def make_cache_key(name):
    # Safe filename: lowercase, non-alphanumeric -> _, truncated
    return "".join(c if c.isalnum() else "_" for c in name.lower())[:80]


def search_company(name):
    cache_key = "search_" + make_cache_key(name)
    quoted = requests.utils.quote(name)
    url = f"{SEARCH_URL}?q={quoted}&items_per_page=5"
    data = fetch_with_cache(url, cache_key)

    if data is None or not data.get("items"):
        return None

    # Prefer active companies if there are multiple matches
    for item in data["items"]:
        if item.get("company_status") == "active":
            return item

    return data["items"][0]


def fetch_company_details(company_number):
    url = COMPANY_URL.format(company_number)
    return fetch_with_cache(url, f"company_{company_number}")


def main():
    if not os.path.exists(EXCEL_PATH):
        log.error(f"{EXCEL_PATH} not found - copy 300-list.xlsx into data/ first")
        sys.exit(1)

    # Get sheet -> channel mapping from the YAML config
    cfg = load_config()
    sheet_to_channel = cfg.get("sheets")
    if not sheet_to_channel:
        log.error("YAML is missing the 'sheets:' section")
        sys.exit(1)

    log.info(f"Reading {EXCEL_PATH}")
    log.info(f"Sheets: {sheet_to_channel}")

    rows = []

    for sheet_name, channel in sheet_to_channel.items():
        try:
            df = pd.read_excel(EXCEL_PATH, sheet_name=sheet_name, header=None)
        except ValueError:
            log.error(f"Sheet {sheet_name} not found, skipping")
            continue

        # Company names are in the first column
        names = df.iloc[:, 0].dropna().astype(str).str.strip()
        names = names[names != ""]
        log.info(f"Sheet {sheet_name} ({channel}): {len(names)} companies")

        for i, name in enumerate(names, 1):
            search_result = search_company(name)

            if search_result is None:
                rows.append({
                    "original_name": name,
                    "channel": channel,
                    "company_name": "",
                    "company_number": "",
                    "company_status": "",
                    "sic_codes": "",
                    "sic_descriptions": "",
                    "match_found": False,
                })
                print(f"  [{i}/{len(names)}] {name} -> NO MATCH")
                log.info(f"  [{i}/{len(names)}] {name} -> NO MATCH")
                continue

            company_number = search_result.get("company_number", "")
            details = None
            if company_number:
                details = fetch_company_details(company_number)

            sic_codes = []
            if details is not None:
                sic_codes = details.get("sic_codes", []) or []

            company_name = search_result.get("title", "")

            rows.append({
                "original_name": name,
                "channel": channel,
                "company_name": company_name,
                "company_number": company_number,
                "company_status": search_result.get("company_status", ""),
                "sic_codes": ";".join(sic_codes),
                "sic_descriptions": "",   # TODO: fill in from a SIC 2007 reference file
                "match_found": True,
            })

            sic_str = ";".join(sic_codes) if sic_codes else "none"
            log.info(f"  [{i}/{len(names)}] {name} -> {company_name[:30]} (SIC: {sic_str})")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_CSV, index=False)
    log.info(f"Wrote {OUTPUT_CSV} ({len(out_df)} rows)")

    matched = int(out_df["match_found"].sum())
    match_rate = matched / len(out_df) * 100
    log.info(f"Match rate: {matched}/{len(out_df)} ({match_rate:.1f}%)")


if __name__ == "__main__":
    main()