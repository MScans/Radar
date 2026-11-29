"""
Multi-track job hunter: JobSpy (LinkedIn/Indeed) + France Travail API
-> keyword gate -> Gemini scoring with flags -> jobs.json
"""
import os
import re
import time
import json
from datetime import datetime

import pandas as pd
import requests
from bs4 import BeautifulSoup
from jobspy import scrape_jobs
from google import genai
from google.genai import types

# ==========================================
# 1. CONFIGURATION
# ==========================================
LOCATION = "Marseille, France"
MARSEILLE_INSEE = "13055"
RADIUS_KM = 50
RADIUS_MILES = 31                      # JobSpy's `distance` is in MILES (default 50 mi!)
COUNTRY_INDEED = "France"
JOBSPY_SITES = ["linkedin", "indeed"]  # HelloWork is not supported by JobSpy
# Freshness: normal days look back 24h; Mondays look back 72h to cover the weekend
# (the workflow does not run on Saturday/Sunday).
IS_MONDAY = datetime.now().weekday() == 0
HOURS_OLD = 72 if IS_MONDAY else 24
FT_DAYS = 3 if IS_MONDAY else 1        # France Travail accepts 1, 3, 7, 14 or 31 days
RESULTS_WANTED = 15                    # per query; keep low to avoid LinkedIn 429s

MAX_AI_CALLS_PER_RUN = 40              # protects the Gemini free-tier quota
AI_PAUSE_SECONDS = 7                   # ~8 requests/min, safe under a 10 requests/min limit
MAX_STORED_JOBS = 400
GEMINI_MODEL = "gemini-2.5-flash"

SEEN_FILE = "seen_jobs.json"
JOBS_FILE = "jobs.json"

GLOBAL_EXCLUDE_TITLE = ["stage", "stagiaire", "alternance", "apprenti", "intern", "freelance"]

# Each track has its own queries, filters, minimum score and guidance for the AI.
TRACKS = [
    {
        "name": "site_management",
        "label": "Site management",
        "queries": ["directeur de site", "responsable de site", "facility manager",
                    "hospitality manager", "responsable exploitation"],
        "exclude_title": ["technicien", "agent de", "comptable"],
        "min_score": 7,
        "guidance": "Operations/site/facility/hospitality management. Strong match if it involves "
                    "managing a site, service providers, budgets, client experience, events.",
    },
    {
        "name": "customer_events",
        "label": "Customer success & events",
        "queries": ["customer success manager", "event manager", "responsable événementiel",
                    "responsable relation client"],
        "exclude_title": ["commercial terrain", "télévente", "sdr", "développeur"],
        "min_score": 7,
        "guidance": "Customer success, client relations, event organisation. Penalise heavy "
                    "technical/SaaS-sales requirements the candidate lacks.",
    },
    {
        "name": "agri_bridge",
        "label": "Agri / agritourism (bridge)",
        "queries": ["responsable de domaine", "responsable oenotourisme", "agritourisme",
                    "responsable exploitation agricole", "ferme pédagogique"],
        "exclude_title": ["ouvrier", "saisonnier", "vendangeur"],
        "min_score": 6,
        "guidance": "Management or hospitality roles inside agricultural/wine/farm tourism "
                    "businesses. Candidate's site-management skills transfer directly.",
    },
    {
        "name": "agri_reconversion",
        "label": "Agri reconversion",
        "queries": ["horticulture", "maraîcher", "fleurs coupées", "production champignons",
                    "encadrant technique d'insertion", "vente directe producteur"],
        "exclude_title": ["ingénieur", "directeur"],
        "min_score": 5,
        "guidance": "Career change into agriculture (flowers, mushrooms, market gardening, "
                    "direct sales). The candidate has NO agricultural experience: do not "
                    "penalise that heavily, but list what is required. She holds an "
                    "'Encadrant Technique d'Insertion' title, valuable for work-integration farms.",
    },
]

# Short profile WITHOUT contact details. If the repo is public, prefer storing a
# version of this text in the CANDIDATE_PROFILE secret (env var overrides it).
DEFAULT_PROFILE = """
Operations and site manager with ~7 years in serviced offices / tertiary real estate (Paris, London).
- Site Director (2 sites of 4,500 and 6,500 m2): daily operations, technical and logistics management,
  multi-provider coordination (catering, cleaning, reception, maintenance), contract negotiation,
  operating budgets and reporting, client relations and renewals, events and F&B programming.
- Earlier roles: Hospitality Manager, Office Manager, Client Experience Assistant.
- Tools: Salesforce, SAP, Office, Canva. Languages: English C1, Spanish A2.
- Training: Bachelor Communication & Marketing, BTS Communication, negotiation masterclass (2024),
  Encadrant Technique d'Insertion.
- Based in Marseille, driving licence. Looking for a useful, operational project; open to a career
  change into agriculture (flowers, mushrooms, market gardening, direct sales) and agritourism.
"""
MY_PROFILE = os.environ.get("CANDIDATE_PROFILE") or DEFAULT_PROFILE

# Rules applied by the AI. Flags highlight issues; they never remove a job.
FLAG_RULES = """
Flags (list ONLY those that apply; each is {"type": ..., "note": short text}):
- "salary": salary NOT stated, or converts to LESS than 2500 EUR gross per month
  (annual / 12, hourly x 151.67). If salary is stated and >= 2500, no flag.
- "contract": anything other than a permanent contract (CDD, seasonal, interim, short mission).
- "distance": workplace more than 25 km by road from central Marseille, or location unclear.
- "schedule": weekend, evening, night or on-call work mentioned.
- "physical_outdoor": physical or outdoor work (fields, greenhouses, standing, lifting, weather).
"""

# Optional custom sites (CSS selectors from browser DevTools). Add "track": "<track name>".
LOCAL_SITES = []
# ==========================================


def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def clean(v) -> str:
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return ""
    s = str(v).strip()
    return "" if s.lower() == "nan" else s


def dedupe_key(job: dict) -> str:
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    return f"{norm(job['title'])}|{norm(job['company'])}"


# ---------- Sources ----------
def fetch_jobspy(query: str) -> list[dict]:
    try:
        df = scrape_jobs(
            site_name=JOBSPY_SITES,
            search_term=query,
            location=LOCATION,
            distance=RADIUS_MILES,
            results_wanted=RESULTS_WANTED,
            hours_old=HOURS_OLD,
            country_indeed=COUNTRY_INDEED,
            linkedin_fetch_description=True,
        )
    except Exception as e:
        print(f"  JobSpy error for '{query}': {e}")
        return []
    jobs = []
    if df is None or df.empty:
        return jobs
    for _, row in df.iterrows():
        url = clean(row.get("job_url"))
        if not url:
            continue
        lo, hi = clean(row.get("min_amount")), clean(row.get("max_amount"))
        salary = f"{lo}-{hi} {clean(row.get('currency'))}/{clean(row.get('interval'))}" if lo or hi else ""
        jobs.append({
            "source": clean(row.get("site")) or "jobspy",
            "title": clean(row.get("title")) or "Unknown title",
            "company": clean(row.get("company")) or "Unknown company",
            "location": clean(row.get("location")) or LOCATION,
            "url": url,
            "contract": clean(row.get("job_type")),
            "salary": salary,
            "description": clean(row.get("description"))[:4000],
        })
    return jobs


_ft_token = {"value": None}


def ft_token() -> str:
    if not _ft_token["value"]:
        r = requests.post(
            "https://entreprise.francetravail.fr/connexion/oauth2/access_token",
            params={"realm": "/partenaire"},
            data={
                "grant_type": "client_credentials",
                "client_id": os.environ["FT_CLIENT_ID"],
                "client_secret": os.environ["FT_CLIENT_SECRET"],
                "scope": "api_offresdemploiv2 o2dsoffre",
            },
            timeout=20,
        )
        r.raise_for_status()
        _ft_token["value"] = r.json()["access_token"]
    return _ft_token["value"]


def fetch_france_travail(query: str) -> list[dict]:
    if not (os.environ.get("FT_CLIENT_ID") and os.environ.get("FT_CLIENT_SECRET")):
        return []
    try:
        r = requests.get(
            "https://api.francetravail.io/partenaire/offresdemploi/v2/offres/search",
            headers={"Authorization": f"Bearer {ft_token()}"},
            params={"motsCles": query, "commune": MARSEILLE_INSEE, "distance": RADIUS_KM,
                    "publieeDepuis": FT_DAYS, "range": "0-149"},
            timeout=20,
        )
        if r.status_code == 204:  # no results
            return []
        r.raise_for_status()
        results = r.json().get("resultats", [])
    except Exception as e:
        print(f"  France Travail error for '{query}': {e}")
        return []
    jobs = []
    for o in results:
        url = (o.get("origineOffre") or {}).get("urlOrigine") or \
            f"https://candidat.francetravail.fr/offres/recherche/detail/{o.get('id', '')}"
        extra = " ".join(filter(None, [o.get("dureeTravailLibelle"), o.get("qualificationLibelle"),
                                       o.get("experienceLibelle")]))
        jobs.append({
            "source": "france_travail",
            "title": o.get("intitule", "Unknown title"),
            "company": (o.get("entreprise") or {}).get("nom") or "Not disclosed",
            "location": (o.get("lieuTravail") or {}).get("libelle", ""),
            "url": url,
            "contract": o.get("typeContratLibelle") or o.get("typeContrat", ""),
            "salary": (o.get("salaire") or {}).get("libelle", ""),
            "description": f"{extra}\n{o.get('description', '')}"[:4000],
        })
    return jobs


def fetch_local_sites() -> list[dict]:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    jobs = []
    for site in LOCAL_SITES:
        print(f"Scraping local site: {site['name']}...")
        try:
            resp = requests.get(site["url"], headers=headers, timeout=15)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for card in soup.select(site["card_selector"])[:20]:
                title_el = card.select_one(site["title_selector"])
                comp_el = card.select_one(site["company_selector"])
                link_el = card.select_one(site["link_selector"])
                if not title_el or not link_el:
                    continue
                href = link_el.get("href", "").strip()
                if href.startswith("/"):
                    href = "/".join(site["url"].split("/")[:3]) + href
                try:
                    detail = requests.get(href, headers=headers, timeout=10)
                    desc = BeautifulSoup(detail.text, "html.parser").get_text(" ", strip=True)[:4000]
                    time.sleep(1)
                except Exception:
                    desc = card.get_text(" ", strip=True)
                jobs.append({
                    "source": site["name"], "title": title_el.get_text(strip=True),
                    "company": comp_el.get_text(strip=True) if comp_el else "Local company",
                    "location": LOCATION, "url": href, "contract": "", "salary": "",
                    "description": desc, "track": site.get("track", TRACKS[0]["name"]),
                })
        except Exception as e:
            print(f"  Failed to scrape {site['name']}: {e}")
    return jobs


# ---------- Stage 2: keyword gate ----------
def passes_quick_filter(job: dict, track: dict) -> bool:
    title = job["title"].lower()
    if any(bad in title for bad in GLOBAL_EXCLUDE_TITLE + track.get("exclude_title", [])):
        return False
    must = track.get("must_have_any")
    if must and not any(k in f"{title} {job['description']}".lower() for k in must):
        return False
    return True


# ---------- Stage 3: AI scoring ----------
def analyze_job(client, job: dict, track: dict):
    """Returns a dict, or None on a transient failure (job will be retried next run)."""
    prompt = f"""
Compare this job posting to the candidate profile. Return ONLY valid JSON with these keys:
- "score": integer 1-10, FIT ONLY (skills, level, sector). Flags must NOT lower the score.
- "summary": 2 sentences on what the role actually does.
- "fit_note": 1 short sentence on why it fits or which skills are missing.
- "flags": list of flags (see rules below), possibly empty.
- "diploma_required": diploma/certification required, as short text, or null if none stated.
- "experience_required": experience required, as short text, or null if none stated.
- "distance_km": estimated road distance in km from central Marseille to the workplace, or null.

{FLAG_RULES}

Track: {track['label']}. Guidance: {track['guidance']}

CANDIDATE PROFILE:
{MY_PROFILE}

JOB POSTING:
Title: {job['title']}
Company: {job['company']}
Location: {job['location']}
Contract: {job.get('contract') or 'not stated'}
Salary: {job.get('salary') or 'not stated'}
Description: {job['description']}
"""
    for attempt in range(2):
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL, contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json",
                                                   temperature=0.2),
            )
            data = json.loads(resp.text)
            if isinstance(data, list) and data:
                data = data[0]
            flags = [{"type": str(f.get("type", "")), "note": str(f.get("note", ""))}
                     for f in data.get("flags", []) if isinstance(f, dict) and f.get("type")]
            return {
                "score": int(data.get("score", 0)),
                "summary": str(data.get("summary", "")),
                "fit_note": str(data.get("fit_note", "")),
                "flags": flags,
                "diploma_required": data.get("diploma_required"),
                "experience_required": data.get("experience_required"),
                "distance_km": data.get("distance_km"),
            }
        except Exception as e:
            print(f"  AI error (attempt {attempt + 1}): {e}")
            time.sleep(10)
    return None


def main():
    seen = set(load_json(SEEN_FILE, []))
    existing = load_json(JOBS_FILE, [])

    # 1. Collect, tagged by track, deduplicated across sources and tracks
    collected, keys_this_run = [], set()

    def add(job, track_name):
        k = dedupe_key(job)
        if job["url"] in seen or k in seen or k in keys_this_run:
            return
        keys_this_run.add(k)
        collected.append({**job, "track": job.get("track", track_name)})

    for track in TRACKS:
        print(f"== Track: {track['label']}")
        for q in track["queries"]:
            print(f"  Query: {q}")
            for job in fetch_jobspy(q) + fetch_france_travail(q):
                add(job, track["name"])
            time.sleep(3)
    for job in fetch_local_sites():
        add(job, job["track"])
    print(f"{len(collected)} new unique jobs collected.")

    # 2. Keyword gate (rejected jobs are marked as seen immediately)
    track_by_name = {t["name"]: t for t in TRACKS}
    candidates = []
    for job in collected:
        if passes_quick_filter(job, track_by_name[job["track"]]):
            candidates.append(job)
        else:
            seen.update([job["url"], dedupe_key(job)])
    print(f"{len(candidates)} passed the keyword gate.")

    # 3. AI scoring. Jobs are marked as seen ONLY after a successful analysis.
    new_matches, failures = [], 0
    if candidates:
        client = genai.Client()
        today = datetime.now().strftime("%Y-%m-%d")
        for i, job in enumerate(candidates[:MAX_AI_CALLS_PER_RUN], 1):
            track = track_by_name[job["track"]]
            print(f"AI [{i}/{min(len(candidates), MAX_AI_CALLS_PER_RUN)}] {job['title']} @ {job['company']}")
            result = analyze_job(client, job, track)
            if result is None:
                failures += 1
                if failures >= 3:
                    print("Too many AI failures; stopping. Remaining jobs retry next run.")
                    break
                continue
            seen.update([job["url"], dedupe_key(job)])
            if result["score"] >= track["min_score"]:
                new_matches.append({
                    "title": job["title"], "company": job["company"], "location": job["location"],
                    "source": job["source"], "url": job["url"], "date": today,
                    "track": job["track"], "track_label": track["label"],
                    "contract": job.get("contract", ""), "salary": job.get("salary", ""),
                    **result,
                })
            time.sleep(AI_PAUSE_SECONDS)

    save_json(SEEN_FILE, sorted(seen))
    if new_matches:
        combined = new_matches + existing
        combined.sort(key=lambda x: (x.get("date", ""), x.get("score", 0)), reverse=True)
        save_json(JOBS_FILE, combined[:MAX_STORED_JOBS])
        print(f"Added {len(new_matches)} matches to {JOBS_FILE}.")
    else:
        print("No new matches today.")


if __name__ == "__main__":
    main()
