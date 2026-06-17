# Google Custom Search wrapper with throttling.
# Adaptive throttle:
#   - Sleep halves after 3 successful searches (down to 0.2s min)
#   - Sleep doubles after a 429 rate-limit (up to 5s max)

import json
import os
import sys
import time

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from load_data import PROJECT_ROOT
from logging_setup import get_logger

log = get_logger(__file__)


load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
CSE_ID = os.getenv("GOOGLE_CSE_ID")

# Where to save the cached JSON responses
CACHE_DIR = os.path.join(PROJECT_ROOT, "data", "web_cache")

# Throttle settings
START_SLEEP = 0.5     
MIN_SLEEP = 0.2       
MAX_SLEEP = 5.0       
SUCCESS_THRESHOLD = 3 
MAX_RETRIES = 3

# Adaptive throttle state 
_current_sleep = START_SLEEP
_success_streak = 0


def _on_success():
    # Called after each successful API call.
    # After enough successes in a row, speed up.
    global _current_sleep, _success_streak
    _success_streak += 1
    if _success_streak >= SUCCESS_THRESHOLD:
        old = _current_sleep
        _current_sleep = max(MIN_SLEEP, _current_sleep / 2)
        _success_streak = 0
        if old != _current_sleep:
            log.info(f"Throttle: speeding up - sleep {old:.2f}s -> {_current_sleep:.2f}s")


def _on_rate_limit():
    # Called when Google returns 429 (rate limit).
    # Slow down and reset the success streak.
    global _current_sleep, _success_streak
    old = _current_sleep
    _current_sleep = min(MAX_SLEEP, _current_sleep * 2)
    _success_streak = 0
    log.info(f"Throttle: slowing down - sleep {old:.2f}s -> {_current_sleep:.2f}s")


def safe_key(text):
    # Make a filename-safe string from the company name
    # e.g. "Wickes Building Supplies" -> "wickes_building_supplies"
    out = ""
    for c in text.lower():
        if c.isalnum():
            out = out + c
        else:
            out = out + "_"
    return out[:80]


def search_company(company_name, n_results=5):
    # Search Google for the company. Return list of "title. snippet" strings.
    # Returns [] if anything goes wrong.

    if not API_KEY or not CSE_ID:
        log.error("Missing GOOGLE_API_KEY or GOOGLE_CSE_ID in .env")
        return []

    # Make sure cache folder exists
    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)

    cache_file = os.path.join(CACHE_DIR, safe_key(company_name) + ".json")

    # Check cache - if we already searched this, reuse the result
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            cached = json.load(f)
        return cached.get("snippets", [])

    # Not cached, do the actual search.
    # I add "UK" to the query so we know it is a UK company.
    query = company_name + " UK"

    # Build the Google API client
    service = build("customsearch", "v1", developerKey=API_KEY)

    # Try a few times in case of network errors or rate limits
    for attempt in range(MAX_RETRIES):
        try:
            result = service.cse().list(
                q=query,
                cx=CSE_ID,
                num=n_results,
            ).execute()

            # Pull out the title + snippet from each result
            items = result.get("items", [])
            snippets = []
            for item in items:
                title = item.get("title", "")
                snippet = item.get("snippet", "")
                if title or snippet:
                    # Combine title + snippet - gives more text to work with
                    snippets.append(f"{title}. {snippet}")

            # Save to cache so next run is free
            with open(cache_file, "w") as f:
                json.dump({"query": query, "snippets": snippets}, f)

            # Throttle: success, maybe speed up
            _on_success()
            time.sleep(_current_sleep)

            return snippets

        except HttpError as e:
            # Quota exceeded - slow down and wait a minute
            if e.resp.status == 429:
                log.warning(f"Quota exceeded (429), sleeping 60s (attempt {attempt+1})")
                _on_rate_limit()
                time.sleep(60)
                continue

            # API key doesn't have permission
            if e.resp.status == 403:
                log.error("403 Forbidden - is the Custom Search API enabled?")
                return []

            # Some other HTTP error - log and back off exponentially
            log.warning(f"HTTP error {e.resp.status}, retrying...")
            time.sleep(2 ** (attempt + 1))

        except Exception as e:
            # Anything else - log it and back off
            log.warning(f"Attempt {attempt+1} failed: {e}")
            time.sleep(2 ** (attempt + 1))

    # All retries failed - cache empty so we don't keep trying
    log.error(f"Gave up on '{company_name}' after {MAX_RETRIES} attempts")
    with open(cache_file, "w") as f:
        json.dump({"query": query, "snippets": []}, f)
    return []