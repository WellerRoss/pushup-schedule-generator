# Pushups

Tools for generating a progressive push-up training plan and exporting it as a PDF (or a Google Sheet).

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you use `direnv`, copy `.envrc.example` to `.envrc` (gitignored) and update the credentials path — it will activate `.venv` and set `GOOGLE_APPLICATION_CREDENTIALS` for you automatically:

```bash
cp .envrc.example .envrc
direnv allow
```

## Generating a plan PDF

The main entry point is `pushups_complex_pdf_cli.py`, which builds a plan from `pushups_engine.py` and writes it to a PDF.

```bash
source .venv/bin/activate
python pushups_complex_pdf_cli.py
```

It will prompt for:
- Start/end sets, max-per-set, and total reps (these become a `PlanBounds`)
- A start date for the schedule
- Smoothing thresholds (caps on how much max/total/avg can jump week-over-week)
- An output PDF path

Press Enter on any prompt to accept the default shown.

### Key files

- `pushups_engine.py` — core logic: the canonical lookup table (`DF_ORIGINAL`), smoothing, distribution of reps across sets, expansion into individual workout days, and PDF export. `PlanBounds` holds the default start/end values for sets, max-per-set, and total reps.
- `pushups_complex_pdf_cli.py` — interactive CLI that collects `PlanBounds` + thresholds and calls `generate_complex_plan_pdf`.
- `constants.py` — original standalone reference implementation the engine logic was ported from.
- `pushup_scheduler.py` — separate, simpler scheduler that generates a plan and pushes it into a Google Sheet via `gspread` (requires Google service account credentials).
- `push-ups - *.csv` — reference/exported data (input, original, print, rules) from the spreadsheet-based version.

## Google Sheets scheduler

`pushup_scheduler.py` creates and shares a Google Sheet with a schedule instead of a PDF. It needs a Google service account JSON with Sheets/Drive API access. Run it directly:

```bash
python pushup_scheduler.py
```

and follow the prompts (initial pushups, start/end date, owner email, emails to share with).

### Google credentials

This scheduler authenticates with a Google Cloud service account, not your personal Google login. To set one up:

1. In the [Google Cloud Console](https://console.cloud.google.com/), create (or reuse) a project and enable the Google Sheets API and Google Drive API.
2. Create a service account, then generate a JSON key for it and download it.
3. Save the JSON somewhere outside the repo (e.g. `~/.credentials/google/your-key.json`) — **never commit this file**.
4. Point the app at it either by:
   - Setting `GOOGLE_APPLICATION_CREDENTIALS=/path/to/your-key.json` (see `.envrc` if you use `direnv`), or
   - Entering the path when `pushup_scheduler.py` prompts for `credentials_path`.
5. Share any target spreadsheet/folder with the service account's email address (found in the JSON key as `client_email`) if it needs access to pre-existing sheets.

`.gitignore` already excludes common credential filenames (`*credentials*.json`, `service_account*.json`, `.credentials/`), but always double check `git status` before committing if you're handling keys.

## License

MIT — see [LICENSE](LICENSE).
