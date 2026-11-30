import json
import os
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

# Lecture sécurisée de la clé API depuis les Secrets GitHub
AGSI_API_KEY = os.environ.get("AGSI_API_KEY")
if not AGSI_API_KEY:
    raise RuntimeError("La variable d'environnement AGSI_API_KEY est absente.")

HEADERS = {"x-key": AGSI_API_KEY}
API_URL = "https://agsi.gie.eu/api"
REQUEST_TIMEOUT = 60
MAX_RETRIES = 3
RETRY_WAIT_SEC = 5
PAGE_DELAY_SEC = 0.3

INITIAL_START_DATE = "2015-04-01"
CACHE_FILE = "agsi_cache.parquet"
DASHBOARD_JSON = "dashboard_data.json"
HTML_OUTPUT = "index.html"

CACHE_COLUMNS = [
    "perimeter",
    "date",
    "gasInStorage",
    "workingGasVolume",
    "full",
    "injection",
    "withdrawal",
]
NUMERIC_COLUMNS = ("gasInStorage", "workingGasVolume", "full", "injection", "withdrawal")

PERIMETERS = {
    "UE": {"type": "eu", "country": None, "company": None},
    "France": {"type": None, "country": "FR", "company": None},
    "Allemagne": {"type": None, "country": "DE", "company": None},
    "Italie": {"type": None, "country": "IT", "company": None},
    "Storengy France": {"type": None, "country": "FR", "company": "21X000000001083B"},
}

REF_DATES = pd.date_range("2025-04-01", "2026-03-31", freq="D")
MD_TO_IDX = {d.strftime("%m-%d"): i for i, d in enumerate(REF_DATES)}
IDX_TO_REF_DATE = [d.strftime("%Y-%m-%d") for d in REF_DATES]


def fetch_agsi_data(session, config, start_date, end_date):
    all_data = []
    page = 1

    while True:
        params = {"from": start_date, "to": end_date, "size": 300, "page": page}
        if config.get("country"):
            params["country"] = config["country"]
        if config.get("type"):
            params["type"] = config["type"]
        if config.get("company"):
            params["company"] = config["company"]

        response = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = session.get(API_URL, params=params, timeout=REQUEST_TIMEOUT)
            except requests.RequestException as exc:
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_WAIT_SEC * attempt)
                    continue
                print(f"\n   ❌ Erreur réseau : {exc}")
                return None

            if response.status_code == 200:
                break
            if response.status_code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
                time.sleep(RETRY_WAIT_SEC * attempt)
                continue

            print(f"\n   ❌ Erreur API ({response.status_code}) : {response.text}")
            return None
