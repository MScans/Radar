"""
Radar - local job hunter. Run it from your own PC (home internet connection).

Sources : Indeed + LinkedIn (JobSpy), HelloWork and France Travail (public result pages),
          Adzuna (optional API key).
Pipeline: collect -> keyword gate -> Gemini scoring in batches -> jobs.json -> git push
          (the dashboard index.html on GitHub Pages then shows the new jobs, also on your phone).

Usage:  python job_hunter.py [--hours 72] [--no-push] [--debug]
"""
import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from datetime import datetime

import pandas as pd
import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import types

try:
    from jobspy import scrape_jobs
except ImportError:  # the other sources still work
    scrape_jobs = None
for _name in list(logging.root.manager.loggerDict):
    if _name.lower().startswith("jobspy"):
        logging.getLogger(_name).setLevel(logging.CRITICAL)


# ---------- .env file (keeps keys out of the code and out of GitHub) ----------
def load_env_file(path=".env"):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env_file()

# ==========================================
# CONFIGURATION
# ==========================================
LOCATION = "Marseille, France"
RADIUS_KM = 50
RADIUS_MILES = 31                       # JobSpy's `distance` is in MILES
HOURS_OLD = int(os.environ.get("HOURS_OLD") or 72)   # overlap is harmless: seen jobs are skipped
RESULTS_WANTED = 10                     # per query for Indeed/LinkedIn (keep low: LinkedIn rate limits)
MAX_PAGES = 2                           # result pages read per query on HelloWork / France Travail
JOBSPY_SITES = [x.strip() for x in os.environ.get("JOBSPY_SITES", "indeed,linkedin").split(",") if x.strip()]

HELLOWORK_PLACE = {"l": "Marseille 13000", "l_autocomplete": "http://www.rj.com/commun/localite/commune/13055"}
FRANCETRAVAIL_PLACE = "13201"           # INSEE code used in your France Travail search URL

BATCH_SIZE = 8                          # jobs analysed per Gemini request
MAX_AI_REQUESTS = 12                    # max Gemini requests per run (= up to 60 jobs)
AI_PAUSE_SECONDS = 15                   # stays under a 5 requests/minute free limit
GEMINI_MODELS = [m.strip() for m in ((os.environ.get("GEMINI_MODEL") or "gemini-3.8-flash") + ","
                 + (os.environ.get("GEMINI_FALLBACKS") or "gemini-3.6-flash")).split(",") if m.strip()]
MAX_STORED_JOBS = 400
SEEN_FILE, JOBS_FILE = "seen_jobs.json", "jobs.json"

GLOBAL_EXCLUDE_TITLE = ["stage", "stagiaire", "alternance", "apprenti", "intern", "freelance"]

TRACKS = [
    {"name": "site_management", "label": "Site management",
     "queries": ["directeur de site", "responsable de site", "facility manager",
                 "hospitality manager", "responsable exploitation"],
     "exclude_title": ["technicien", "agent de", "comptable"], "min_score": 7,
     "guidance": "Operations/site/facility/hospitality management. Strong match if it involves managing "
                 "a site, service providers, budgets, client experience, events."},
    {"name": "customer_events", "label": "Customer success & events",
     "queries": ["customer success manager", "event manager", "responsable événementiel",
                 "responsable relation client"],
     "exclude_title": ["commercial terrain", "télévente", "sdr", "développeur"], "min_score": 7,
     "guidance": "Customer success, client relations, event organisation. Penalise heavy technical/SaaS-sales "
                 "requirements the candidate lacks."},
    {"name": "agri_bridge", "label": "Agri / agritourism (bridge)",
     "queries": ["responsable de domaine", "responsable oenotourisme", "agritourisme",
                 "responsable exploitation agricole", "ferme pédagogique"],
     "exclude_title": ["ouvrier", "saisonnier", "vendangeur"], "min_score": 6,
     "guidance": "Management or hospitality roles inside agricultural/wine/farm tourism businesses. The "
                 "candidate's site-management skills transfer directly."},
    {"name": "agri_reconversion", "label": "Agri reconversion",
     "queries": ["horticulture", "maraîcher", "fleurs coupées", "production champignons",
                 "encadrant technique d'insertion", "vente directe producteur"],
     "exclude_title": ["ingénieur", "directeur"], "min_score": 5,
     "guidance": "Career change into agriculture (flowers, mushrooms, market gardening, direct sales). The "
                 "candidate has NO agricultural experience: do not penalise that heavily, but list what is "
                 "required. She holds an 'Encadrant Technique d'Insertion' title, valuable for "
                 "work-integration farms."},
]

FLAG_RULES = """
Flags (list ONLY those that apply; each is {"type": ..., "note": short text}):
- "salary": salary NOT stated, or converts to LESS than 2500 EUR gross per month
  (annual / 12, hourly x 151.67). If salary is stated and >= 2500, no flag.
- "contract": anything other than a permanent contract (CDD, seasonal, interim, short mission).
- "distance": workplace more than 25 km by road from central Marseille, or location unclear.
- "schedule": weekend, evening, night or on-call work mentioned.
- "physical_outdoor": physical or outdoor work (fields, greenhouses, standing, lifting, weather).
"""


# Title rules applied BEFORE the AI step, so the few daily Gemini requests go to plausible jobs.
# "any": the title must contain one of these words; "none": the title must contain none of them.
# (accents and capitals are ignored). Dropped titles are listed in debug/dropped_titles.txt.
COMMON_NONE = ["developpeur", "developer", "ingenieur", "product owner", "comptable", "software",
               "logiciel", "devops", "infirmi", "medecin", "chauffeur", "electricien", "cuisinier",
               "serveur", "pharmac"]
TITLE_RULES = {
    "site_management": {
        "any": ["directeur", "directrice", "direction", "responsable", "gestionnaire", "chef", "coordinat",
                "manager", "facility", "hospitality", "exploitation", "site", "office", "regisseur"],
        "none": COMMON_NONE + ["account manager", "commercial", "technicien", "magasin", "supermarche"]},
    "customer_events": {
        "any": ["customer", "client", "evenement", "event", "relation", "charge", "responsable",
                "manager", "community", "animation", "partenariat", "hospitality", "experience"],
        "none": COMMON_NONE + ["technicien", "commercial terrain", "telephone"]},
    "agri_bridge": {
        "any": ["domaine", "agri", "oenotour", "vigne", "viticol", "vigneron", "cave", "ferme", "exploitation",
                "pedagog", "tourisme", "gite", "chateau", "mas ", "hospitality", "accueil", "visite"],
        "none": COMMON_NONE},
    "agri_reconversion": {
        "any": ["horticult", "maraich", "fleur", "champignon", "agricol", "ferme", "exploitation", "producteur",
                "jardin", "pepini", "paysag", "culture", "fruit", "legume", "insertion", "encadrant",
                "vente directe", "serre", "ouvrier", "agent", "saisonnier", "polyvalent", "production",
                "arbori", "plant"],
        "none": COMMON_NONE + ["commercial", "locatif", "copropriete", "immobilier", "bricolage", "franchis"]},
}


def norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()


def load_profile() -> str:
    text = (os.environ.get("CANDIDATE_PROFILE") or "").strip()
    if not text and os.path.exists("profile.txt"):
        text = open("profile.txt", encoding="utf-8").read().strip()
    if not text:
        raise SystemExit("profile.txt is missing: copy profile.example.txt to profile.txt (see SETUP.md).")
    return text


# ---------- helpers ----------
def load_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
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


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/124.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.6",
}
DEBUG = {"always": False}


def get_html(url, params=None) -> str:
    r = requests.get(url, params=params, headers=HEADERS, timeout=25)
    if r.status_code in (403, 429):
        raise RuntimeError(f"blocked by the site (HTTP {r.status_code})")
    r.raise_for_status()
    return r.text


def dump_debug(name: str, html: str) -> str:
    os.makedirs("debug", exist_ok=True)
    path = os.path.join("debug", re.sub(r"[^\w-]+", "_", name)[:60] + ".html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


def parse_age_hours(text: str):
    t = text.lower()
    if "aujourd" in t:
        return 0.0
    if "hier" in t:
        return 24.0
    m = re.search(r"il y a\s+(\d+)\s*(minute|min|heure|h|jour|j|semaine|mois)", t)
    if not m:
        return None
    mult = {"minute": 1 / 60, "min": 1 / 60, "heure": 1, "h": 1, "jour": 24, "j": 24,
            "semaine": 168, "mois": 720}[m.group(2)]
    return int(m.group(1)) * mult


CONTRACT_WORDS = {"cdi", "cdd", "intérim", "interim", "stage", "alternance", "indépendant", "franchise",
                  "associé", "fonctionnaire", "freelance"}


# ---------- Source: Indeed + LinkedIn (JobSpy) ----------
def fetch_jobspy(query: str) -> list[dict]:
    if scrape_jobs is None or not JOBSPY_SITES:
        return []
    kwargs = dict(site_name=JOBSPY_SITES, search_term=query, location=LOCATION, distance=RADIUS_MILES,
                  results_wanted=RESULTS_WANTED, hours_old=HOURS_OLD, country_indeed="France")
    try:
        try:
            df = scrape_jobs(fetch_description=False, **kwargs)
        except TypeError:  # older JobSpy versions
            df = scrape_jobs(linkedin_fetch_description=False, **kwargs)
    except Exception as e:
        print(f"    JobSpy error: {str(e)[:150]}")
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
        jobs.append({"source": clean(row.get("site")) or "jobspy",
                     "title": clean(row.get("title")) or "Unknown title",
                     "company": clean(row.get("company")) or "Unknown company",
                     "location": clean(row.get("location")) or LOCATION, "url": url,
                     "contract": clean(row.get("job_type")), "salary": salary,
                     "description": clean(row.get("description"))[:4000]})
    for j in jobs:  # LinkedIn descriptions are fetched later, only for jobs that reach the AI step
        if j["source"] == "linkedin" and not j["description"]:
            j["detail_url"] = j["url"]
    return jobs


NO_RESULT = re.compile(r"aucune offre|aucun r[ée]sultat|0 offre|0 r[ée]sultat|pas d.offre", re.I)


def report_empty(site: str, query: str, html: str, page: int) -> None:
    """An empty page is normal (no results, or the last page). Only warn on page 1, and save it for me."""
    if page > 1:
        return
    if NO_RESULT.search(BeautifulSoup(html, "html.parser").get_text(" ")):
        return
    path = dump_debug(f"{site}_{query}", html)
    print(f"    {site}: nothing found for this search. If this happens for EVERY search, the page "
          f"layout changed (page saved to {path}).")


# ---------- Source: HelloWork (public result pages) ----------
HW_BASE = "https://www.hellowork.com"


def parse_hellowork(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    anchors = [a for a in soup.select("a[href]") if re.search(r"/emplois/\d+\.html", a["href"])]
    heads = [a for a in anchors if a.find_parent(["h2", "h3"])] or anchors
    jobs, ids = [], set()
    for a in heads:
        jid = re.search(r"/emplois/(\d+)\.html", a["href"]).group(1)
        if jid in ids:
            continue
        ids.add(jid)
        raw = (a.get("title") or "").strip()
        if raw.endswith(" -"):
            title, company = raw[:-2].strip(), ""
        elif " - " in raw:
            title, company = [x.strip() for x in raw.rsplit(" - ", 1)]
        elif raw:
            title, company = raw, ""
        else:
            parts = re.split(r"\s{2,}", a.get_text(" ", strip=True))
            title, company = parts[0], (parts[1] if len(parts) > 1 else "")
        card = a.find_parent("li") or a.find_parent("article") or a.find_parent("div")
        lines = list(card.stripped_strings) if card else []
        location = next((l for l in lines if re.match(r"^.+\s-\s\d{2}[0-9AB]?$", l)), "")
        contract = next((l for l in lines if l.lower() in CONTRACT_WORDS), "")
        salary = next((l for l in lines if "€" in l), "")
        age = next((parse_age_hours(l) for l in lines if re.match(r"(?i)^(il y a|aujourd|hier)", l)), None)
        url = HW_BASE + a["href"].split("?")[0] if a["href"].startswith("/") else a["href"].split("?")[0]
        jobs.append({"source": "hellowork", "title": title, "company": company or "Not disclosed",
                     "location": location, "url": url, "detail_url": url, "contract": contract,
                     "salary": salary, "description": "", "age_hours": age})
    return jobs


def fetch_hellowork(query: str) -> list[dict]:
    out = []
    for page in range(1, MAX_PAGES + 1):
        params = {"k": query, "st": "date", "ray": RADIUS_KM, "d": "all", "msa": 0, **HELLOWORK_PLACE}
        if page > 1:
            params["p"] = page
        try:
            html = get_html(HW_BASE + "/fr-fr/emploi/recherche.html", params)
        except Exception as e:
            print(f"    HelloWork error: {str(e)[:120]}")
            break
        found = parse_hellowork(html)
        if DEBUG["always"] and page == 1:
            dump_debug(f"hellowork_{query}", html)
        if not found:
            report_empty("HelloWork", query, html, page)
            break
        fresh = [j for j in found if j["age_hours"] is None or j["age_hours"] <= HOURS_OLD]
        out += fresh
        if len(fresh) < len(found):  # sorted by date: older jobs reached
            break
        time.sleep(2)
    return out


# ---------- Source: France Travail (public result pages) ----------
FT_BASE = "https://candidat.francetravail.fr"


def parse_francetravail(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    jobs, ids = [], set()
    for a in soup.select("a[href]"):
        m = re.search(r"/offres/recherche/detail/([0-9A-Za-z]+)", a["href"])
        if not m or m.group(1) in ids:
            continue
        ids.add(m.group(1))
        card = a.find_parent("li") or a.find_parent("article") or a.find_parent("div")
        lines = list(card.stripped_strings) if card else []
        t_el = card.select_one(".media-heading-title, h2, h3") if card else None
        title = (t_el.get_text(" ", strip=True) if t_el else a.get_text(" ", strip=True)).strip()
        company, location = "", ""
        for l in lines:
            sub = re.match(r"^(?:(?P<c>.+?)\s+-\s+)?(?P<loc>\d{2,3}\s+-\s+.+)$", l)
            if sub and l != title:
                company, location = (sub.group("c") or "").strip(), sub.group("loc").strip()
                break
        contract = next((l for l in lines if re.match(r"(?i)^(CDI|CDD|MIS|Int[ée]rim|Saisonnier|Profession|"
                                                      r"Franchise|Contrat)", l)), "")
        salary = next((l for l in lines if "€" in l), "")
        age = next((parse_age_hours(l) for l in lines if l.lower().startswith("publi")), None)
        url = f"{FT_BASE}/offres/recherche/detail/{m.group(1)}"
        jobs.append({"source": "france_travail", "title": title, "company": company or "Not disclosed",
                     "location": location, "url": url, "detail_url": url, "contract": contract,
                     "salary": salary, "description": "", "age_hours": age})
    return jobs


def fetch_francetravail(query: str) -> list[dict]:
    out = []
    for page in range(1, MAX_PAGES + 1):
        params = {"lieux": FRANCETRAVAIL_PLACE, "motsCles": query, "offresPartenaires": "true",
                  "rayon": RADIUS_KM, "tri": 1, "range": f"{(page - 1) * 20}-{page * 20 - 1}"}
        try:
            html = get_html(FT_BASE + "/offres/recherche", params)
        except Exception as e:
            print(f"    France Travail error: {str(e)[:120]}")
            break
        found = parse_francetravail(html)
        if DEBUG["always"] and page == 1:
            dump_debug(f"francetravail_{query}", html)
        if not found:
            report_empty("France Travail", query, html, page)
            break
        fresh = [j for j in found if j["age_hours"] is None or j["age_hours"] <= HOURS_OLD]
        out += fresh
        if len(fresh) < len(found):
            break
        time.sleep(2)
    return out


# ---------- Source: Adzuna (optional official API) ----------
def fetch_adzuna(query: str) -> list[dict]:
    app_id, app_key = os.environ.get("ADZUNA_APP_ID", "").strip(), os.environ.get("ADZUNA_APP_KEY", "").strip()
    if not (app_id and app_key):
        return []
    try:
        r = requests.get("https://api.adzuna.com/v1/api/jobs/fr/search/1", timeout=20,
                         params={"app_id": app_id, "app_key": app_key, "what": query, "where": "Marseille",
                                 "distance": RADIUS_KM, "max_days_old": max(1, int(HOURS_OLD // 24)),
                                 "results_per_page": 50, "sort_by": "date",
                                 "content-type": "application/json"})
        r.raise_for_status()
        results = r.json().get("results", [])
    except Exception as e:
        print(f"    Adzuna error: {str(e)[:150]}")
        return []
    jobs = []
    for o in results:
        if not o.get("redirect_url"):
            continue
        lo, hi = o.get("salary_min"), o.get("salary_max")
        jobs.append({"source": "adzuna", "title": o.get("title", "Unknown title"),
                     "company": (o.get("company") or {}).get("display_name") or "Not disclosed",
                     "location": (o.get("location") or {}).get("display_name", ""),
                     "url": o["redirect_url"],
                     "contract": " ".join(filter(None, [o.get("contract_type"), o.get("contract_time")])),
                     "salary": f"{lo:.0f}-{hi:.0f} EUR/year" if lo and hi else "",
                     "description": (o.get("description") or "")[:4000]})
    return jobs


def fetch_detail(job: dict) -> None:
    """HelloWork / France Travail list pages have no description: read the job's own page."""
    try:
        soup = BeautifulSoup(get_html(job["detail_url"]), "html.parser")
    except Exception as e:
        print(f"    detail page failed ({str(e)[:80]})")
        return
    for t in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        t.decompose()
    li = soup.select_one(".show-more-less-html__markup, .description__text") \
        if "linkedin" in job["detail_url"] else None
    node = li or soup.find("main") or soup.body or soup
    job["description"] = re.sub(r"\s+", " ", node.get_text(" ", strip=True))[:4000]


# ---------- Stage 2: keyword gate ----------
def passes_quick_filter(job: dict, track: dict) -> bool:
    title = job["title"].lower()
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", job["title"]):
        return False
    if any(bad in title for bad in GLOBAL_EXCLUDE_TITLE + track.get("exclude_title", [])):
        return False
    rule = TITLE_RULES.get(track["name"], {})
    t = norm(job["title"]) + " "
    if rule.get("any") and not any(k in t for k in rule["any"]):
        return False
    return not any(k in t for k in rule.get("none", []))


# ---------- Stage 3: AI scoring (several jobs per request) ----------
class QuotaError(Exception):
    pass


def parse_json(text: str):
    text = re.sub(r"^```[a-z]*\s*|\s*```$", "", (text or "").strip())
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\[.*\]", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def call_llm(client, prompt: str) -> str:
    """Tries each model in turn. A busy model (503) is retried 3 times, then the next model is used."""
    def is_quota(msg):
        return "429" in msg or "RESOURCE_EXHAUSTED" in msg
    last, quota_hits = None, 0
    for model in GEMINI_MODELS:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json"))
                return resp.text
            except Exception as e:
                msg, last = str(e), e
                if is_quota(msg):
                    print(f"    {model}: daily quota reached")
                    quota_hits += 1
                    break
                if "503" in msg or "UNAVAILABLE" in msg or "high demand" in msg:
                    wait = 20 * (attempt + 1)
                    print(f"    {model} is busy (503), retrying in {wait} s ({attempt + 1}/3)...")
                    time.sleep(wait)
                    continue
                if "404" in msg or "NOT_FOUND" in msg:
                    print(f"    {model} is not available for this key")
                    break
                try:  # other error: try the newer Interactions API once for this model
                    return client.interactions.create(model=model, input=prompt).output_text
                except Exception as e2:
                    last = e2
                    break
    if quota_hits == len(GEMINI_MODELS):
        raise QuotaError("all models are at their daily limit")
    raise last


def normalize(data: dict) -> dict:
    flags = [{"type": str(f.get("type", "")), "note": str(f.get("note", ""))}
             for f in data.get("flags", []) if isinstance(f, dict) and f.get("type")]
    return {"score": int(data.get("score", 0)), "summary": str(data.get("summary", "")),
            "fit_note": str(data.get("fit_note", "")), "flags": flags,
            "diploma_required": data.get("diploma_required"),
            "experience_required": data.get("experience_required"),
            "distance_km": data.get("distance_km")}


def build_prompt(jobs: list, track: dict, profile: str) -> str:
    blocks = "\n\n".join(
        f"### JOB {i}\nTitle: {j['title']}\nCompany: {j['company']}\nLocation: {j['location']}\n"
        f"Contract: {j.get('contract') or 'not stated'}\nSalary: {j.get('salary') or 'not stated'}\n"
        f"Description: {j['description'][:2000] or 'not available (judge from the title)'}"
        for i, j in enumerate(jobs))
    return f"""
Compare each job posting below to the candidate profile.
Return ONLY a valid JSON array with exactly one object per job, each object having these keys:
- "id": the job number given in its "### JOB n" header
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
{profile}

JOB POSTINGS:
{blocks}
"""


def analyze_batch(client, jobs: list, track: dict, profile: str) -> dict:
    data = parse_json(call_llm(client, build_prompt(jobs, track, profile)))
    if isinstance(data, dict):
        data = [data]
    out = {}
    for item in data:
        try:
            idx = int(item.get("id"))
            if 0 <= idx < len(jobs):
                out[idx] = normalize(item)
        except (TypeError, ValueError, AttributeError):
            continue
    return out


def make_batches(candidates: list) -> list:
    """Groups jobs by track, then interleaves tracks so each one is analysed every run."""
    by_track = {}
    for j in candidates:
        by_track.setdefault(j["track"], []).append(j)
    lists = [[v[i:i + BATCH_SIZE] for i in range(0, len(v), BATCH_SIZE)] for v in by_track.values()]
    out = []
    for i in range(max(map(len, lists), default=0)):
        out += [l[i] for l in lists if i < len(l)]
    return out


# ---------- git ----------
def find_git():
    """Finds git even when the terminal's PATH does not include it (common right after installing)."""
    exe = shutil.which("git")
    if exe:
        return exe
    for p in (r"C:\Program Files\Git\cmd\git.exe", r"C:\Program Files (x86)\Git\cmd\git.exe",
              os.path.expandvars(r"%LOCALAPPDATA%\Programs\Git\cmd\git.exe")):
        if os.path.exists(p):
            return p
    return None


def git(*args):
    exe = find_git()
    if not exe:
        return 127, "git was not found on this PC"
    r = subprocess.run([exe, *args], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def git_pull():
    if not os.path.isdir(".git") or not find_git():
        return
    code, out = git("pull", "--rebase", "--autostash")
    print("git pull:", "ok" if code == 0 else f"skipped ({out[:150]})")


def git_push(files):
    if not os.path.isdir(".git"):
        print("This folder is not a git clone: skipping the push (see SETUP.md).")
        return
    if not find_git():
        print("git was not found: results are saved locally. Push them from VS Code "
              "(Source Control: commit jobs.json and seen_jobs.json, then Sync Changes).")
        return
    # Safety: never upload the private files, even if they were committed by mistake.
    tracked = git("ls-files", ".env", "profile.txt")[1].strip()
    if tracked:
        print(f"SAFETY STOP: these private files are tracked by git: {tracked.split()}. "
              "Nothing was uploaded. Untrack them with:  git rm --cached .env profile.txt  (see SETUP.md).")
        return
    git("add", *files)
    if git("diff", "--cached", "--quiet", "--", *files)[0] == 0:
        print("Nothing new to push.")
        return
    # Commit ONLY these files, even if other files happen to be staged.
    code, out = git("commit", "-m", f"jobs: update {datetime.now():%Y-%m-%d %H:%M}", "--", *files)
    if code != 0:
        print(f"git commit FAILED, nothing was uploaded: {out[:300]}")
        if "tell me who you are" in out or "user.email" in out or "user.name" in out:
            print('Fix: run   git config --global user.name "Your Name"   and   '
                  'git config --global user.email "you@example.com"   (see SETUP.md).')
        return
    code, out = git("push")
    print("git push: done, the dashboard will refresh in a minute or two." if code == 0
          else f"git push FAILED: {out[:600]}")


def preflight() -> None:
    """Stops right away (instead of after 20 minutes) when the network blocks secure connections."""
    for url in ("https://github.com", "https://generativelanguage.googleapis.com", "https://www.hellowork.com"):
        try:
            requests.head(url, timeout=10, headers=HEADERS)
        except requests.exceptions.SSLError:
            raise SystemExit(f"Your network is blocking secure connections to {url} (certificate error). "
                             "Check for a VPN, proxy, antivirus web protection, or a Wi-Fi login page, "
                             "or switch to another network, then run again.")
        except requests.exceptions.RequestException as e:
            print(f"Warning: could not reach {url} ({str(e)[:80]})")


# ---------- main ----------
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def main():
    global HOURS_OLD
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, help="look-back window in hours (default 72)")
    ap.add_argument("--no-push", action="store_true", help="do not push to GitHub")
    ap.add_argument("--debug", action="store_true", help="save the HTML of the first result pages in debug/")
    args = ap.parse_args()
    if args.hours:
        HOURS_OLD = args.hours
    DEBUG["always"] = args.debug

    profile = load_profile()
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is missing: put it in the .env file (see SETUP.md).")
    preflight()
    print(f"=== Radar run {datetime.now():%Y-%m-%d %H:%M} | window {HOURS_OLD} h | sources: "
          f"{', '.join(JOBSPY_SITES + ['hellowork', 'francetravail'])} ===")
    git_pull()

    seen = set(load_json(SEEN_FILE, []))
    existing = load_json(JOBS_FILE, [])
    collected, keys = [], set()

    def add(job, track_name):
        k = dedupe_key(job)
        if job["url"] in seen or k in seen or k in keys:
            return
        keys.add(k)
        collected.append({**job, "track": track_name})

    # 1. Collect
    for track in TRACKS:
        print(f"== Track: {track['label']}")
        for q in track["queries"]:
            counts = {}
            for name, fn in (("indeed+linkedin", fetch_jobspy), ("hellowork", fetch_hellowork),
                             ("francetravail", fetch_francetravail), ("adzuna", fetch_adzuna)):
                found = fn(q)
                counts[name] = len(found)
                for job in found:
                    add(job, track["name"])
                time.sleep(8 if name.startswith("indeed") else 1.5)
            print(f"  {q}: {counts}")
    by_source = {}
    for j in collected:
        by_source[j["source"]] = by_source.get(j["source"], 0) + 1
    print(f"{len(collected)} new unique jobs. By source: {by_source}")

    # 2. Keyword gate
    track_by_name = {t["name"]: t for t in TRACKS}
    candidates, dropped = [], []
    for job in collected:
        if passes_quick_filter(job, track_by_name[job["track"]]):
            candidates.append(job)
        else:
            seen.update([job["url"], dedupe_key(job)])
            dropped.append(f"{job['track']} | {job['title']} @ {job['company']}")
    os.makedirs("debug", exist_ok=True)
    with open(os.path.join("debug", "dropped_titles.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(dropped))
    print(f"{len(candidates)} passed the title/keyword gate; {len(dropped)} dropped "
          "(list in debug/dropped_titles.txt).")

    # 3. AI scoring in batches (jobs are marked as seen ONLY after a successful analysis)
    new_matches, failures = [], 0
    batches = make_batches(candidates)[:MAX_AI_REQUESTS]
    if batches:
        client = genai.Client()
        today = datetime.now().strftime("%Y-%m-%d")
        for n, batch in enumerate(batches, 1):
            track = track_by_name[batch[0]["track"]]
            for job in batch:
                if job.get("detail_url") and not job["description"]:
                    fetch_detail(job)
                    time.sleep(1.5)
            print(f"AI request [{n}/{len(batches)}] {track['label']}: {len(batch)} jobs")
            try:
                results = analyze_batch(client, batch, track, profile)
            except QuotaError as e:
                print(f"  Gemini quota reached ({e}). The remaining jobs will be retried next run.")
                break
            except Exception as e:
                print(f"  AI error: {e}")
                failures += 1
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    print("  Gemini is overloaded right now; waiting 2 minutes before the next batch...")
                    time.sleep(120)
                if failures >= 5:
                    print("Too many AI failures; stopping. The remaining jobs retry next run. If the errors above "
                          "mention a certificate or a connection, your network is blocking secure connections.")
                    break
                time.sleep(AI_PAUSE_SECONDS)
                continue
            if len(results) < len(batch):
                print(f"  Gemini answered for {len(results)} of {len(batch)} jobs; the others are retried next run.")
            for i, job in enumerate(batch):
                result = results.get(i)
                if result is None:
                    continue
                seen.update([job["url"], dedupe_key(job)])
                print(f"    {result['score']}/10  {job['title']} @ {job['company']}")
                if result["score"] >= track["min_score"]:
                    new_matches.append({
                        "title": job["title"], "company": job["company"], "location": job["location"],
                        "source": job["source"], "url": job["url"], "date": today,
                        "track": job["track"], "track_label": track["label"],
                        "contract": job.get("contract", ""), "salary": job.get("salary", ""), **result})
            time.sleep(AI_PAUSE_SECONDS)

    save_json(SEEN_FILE, sorted(seen))
    if new_matches:
        combined = new_matches + existing
        combined.sort(key=lambda x: (x.get("date", ""), x.get("score", 0)), reverse=True)
        save_json(JOBS_FILE, combined[:MAX_STORED_JOBS])
        print(f"Added {len(new_matches)} matches to {JOBS_FILE}.")
    else:
        print("No new matches this run.")

    if not args.no_push:
        git_push([JOBS_FILE, SEEN_FILE])


if __name__ == "__main__":
    log = open("last_run.log", "w", encoding="utf-8")
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
    try:
        sys.__stdout__.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
