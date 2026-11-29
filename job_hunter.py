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
JOBSPY_SITES = [x.strip() for x in os.environ.get("JOBSPY_SITES", "indeed").split(",") if x.strip()]
# LinkedIn answers 429 ("blocked") from GitHub servers. Add it only when running from a home IP:
# JOBSPY_SITES=indeed,linkedin
# Freshness: the workflow runs every day at 19:00 (Paris), so look back 24h.
# Overlap is harmless: already-seen jobs are skipped before any AI call.
HOURS_OLD = 24
FT_DAYS = 1                            # France Travail accepts 1, 3, 7, 14 or 31 days
RESULTS_WANTED = 15                    # per query; keep low to avoid LinkedIn 429s

BATCH_SIZE = 5                         # jobs analysed per Gemini request (saves daily quota)
MAX_AI_REQUESTS = 12                   # max Gemini requests per run (= up to 60 jobs)
AI_PAUSE_SECONDS = 15                  # stays under a 5 requests/minute free limit
MAX_STORED_JOBS = 400
GEMINI_MODEL = os.environ.get("GEMINI_MODEL") or "gemini-3.8-flash"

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

# The candidate profile is read from the CANDIDATE_PROFILE secret / environment variable,
# so nothing personal is stored in the repository.
MY_PROFILE = (os.environ.get("CANDIDATE_PROFILE") or "").strip()
if not MY_PROFILE:
    raise SystemExit("CANDIDATE_PROFILE is missing: add it as a GitHub Actions secret "
                     "(or export it locally) before running.")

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


_ft = {"token": None, "failed": False}
FT_TOKEN_URL = "https://entreprise.francetravail.fr/connexion/oauth2/access_token"


def ft_token() -> str:
    if _ft["token"]:
        return _ft["token"]
    cid = os.environ["FT_CLIENT_ID"].strip()
    secret = os.environ["FT_CLIENT_SECRET"].strip()
    last = ""
    for scope in ("api_offresdemploiv2 o2dsoffre", f"api_offresdemploiv2 o2dsoffre application_{cid}"):
        r = requests.post(
            FT_TOKEN_URL, params={"realm": "/partenaire"},
            data={"grant_type": "client_credentials", "client_id": cid,
                  "client_secret": secret, "scope": scope},
            timeout=20,
        )
        if r.ok:
            _ft["token"] = r.json()["access_token"]
            return _ft["token"]
        last = f"HTTP {r.status_code}: {r.text[:300]}"
    _ft["failed"] = True
    raise RuntimeError(f"France Travail refused the credentials ({last})")


def fetch_france_travail(query: str) -> list[dict]:
    if _ft["failed"] or not (os.environ.get("FT_CLIENT_ID") and os.environ.get("FT_CLIENT_SECRET")):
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
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", job["title"]):
        return False
    if any(bad in title for bad in GLOBAL_EXCLUDE_TITLE + track.get("exclude_title", [])):
        return False
    must = track.get("must_have_any")
    if must and not any(k in f"{title} {job['description']}".lower() for k in must):
        return False
    return True


# ---------- Stage 3: AI scoring (several jobs per request) ----------
class QuotaError(Exception):
    pass


def parse_json(text: str):
    text = (text or "").strip()
    text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\[.*\]", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def call_llm(client, prompt: str) -> str:
    def is_quota(msg):
        return "429" in msg or "RESOURCE_EXHAUSTED" in msg
    try:
        resp = client.models.generate_content(
            model=GEMINI_MODEL, contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        return resp.text
    except Exception as e:
        if is_quota(str(e)):
            raise QuotaError(str(e)[:200])
        print(f"  generate_content failed ({str(e)[:150]}); trying the Interactions API...")
        try:
            return client.interactions.create(model=GEMINI_MODEL, input=prompt).output_text
        except Exception as e2:
            if is_quota(str(e2)):
                raise QuotaError(str(e2)[:200])
            raise


def normalize(data: dict) -> dict:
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


def build_prompt(jobs: list, track: dict) -> str:
    blocks = "\n\n".join(
        f"### JOB {i}\nTitle: {j['title']}\nCompany: {j['company']}\nLocation: {j['location']}\n"
        f"Contract: {j.get('contract') or 'not stated'}\nSalary: {j.get('salary') or 'not stated'}\n"
        f"Description: {j['description'][:2500]}"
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
{MY_PROFILE}

JOB POSTINGS:
{blocks}
"""


def analyze_batch(client, jobs: list, track: dict) -> dict:
    """Returns {index: result}. Jobs missing from the answer are simply absent (retried next run)."""
    data = parse_json(call_llm(client, build_prompt(jobs, track)))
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
    """Groups jobs by track, then interleaves tracks so each one gets analysed every day."""
    by_track = {}
    for j in candidates:
        by_track.setdefault(j["track"], []).append(j)
    lists = [[v[i:i + BATCH_SIZE] for i in range(0, len(v), BATCH_SIZE)] for v in by_track.values()]
    out = []
    for i in range(max(map(len, lists), default=0)):
        out += [l[i] for l in lists if i < len(l)]
    return out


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
            found = fetch_jobspy(q) + fetch_france_travail(q)
            print(f"  Query: {q} -> {len(found)} results")
            for job in found:
                add(job, track["name"])
            time.sleep(3)
    for job in fetch_local_sites():
        add(job, job["track"])
    by_source = {}
    for j in collected:
        by_source[j["source"]] = by_source.get(j["source"], 0) + 1
    print(f"{len(collected)} new unique jobs collected. By source: {by_source}")

    # 2. Keyword gate (rejected jobs are marked as seen immediately)
    track_by_name = {t["name"]: t for t in TRACKS}
    candidates = []
    for job in collected:
        if passes_quick_filter(job, track_by_name[job["track"]]):
            candidates.append(job)
        else:
            seen.update([job["url"], dedupe_key(job)])
    print(f"{len(candidates)} passed the keyword gate.")

    # 3. AI scoring in batches. Jobs are marked as seen ONLY after a successful analysis.
    new_matches, failures = [], 0
    batches = make_batches(candidates)
    if batches:
        client = genai.Client()
        today = datetime.now().strftime("%Y-%m-%d")
        for n, batch in enumerate(batches[:MAX_AI_REQUESTS], 1):
            track = track_by_name[batch[0]["track"]]
            print(f"AI request [{n}/{min(len(batches), MAX_AI_REQUESTS)}] {track['label']}: {len(batch)} jobs")
            try:
                results = analyze_batch(client, batch, track)
            except QuotaError as e:
                print(f"  Gemini quota reached ({e}). Remaining jobs will be retried next run.")
                break
            except Exception as e:
                print(f"  AI error: {e}")
                failures += 1
                if failures >= 3:
                    print("Too many AI failures; stopping. Remaining jobs retry next run.")
                    break
                time.sleep(AI_PAUSE_SECONDS)
                continue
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
