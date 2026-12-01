# Radar - local setup (Windows)

1. Install Python 3.11+ (python.org, tick "Add python.exe to PATH") and Git.
2. In VS Code: Ctrl+Shift+P > "Git: Clone" > your Radar repository. Work in that folder.
3. Copy these files into the cloned folder (replace job_hunter.py):
   job_hunter.py, run_job_hunter.bat, requirements.txt, .gitignore, .env.example, profile.example.txt, SETUP.md
4. DELETE the old `.github/workflows/scrape-jobs.yml` (GitHub must stop running it).
5. Copy `.env.example` to `.env` and paste your Gemini key. Copy `profile.example.txt` to `profile.txt` (edit freely).
6. Double-click `run_job_hunter.bat`. Options: `run_job_hunter.bat --hours 168`, `--no-push`, `--debug`.
7. Open your GitHub Pages address a minute or two later (also on your phone).

Never commit `.env` or `profile.txt` (the .gitignore already excludes them).
