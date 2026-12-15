# InnerSight AI

## See how AI behaves at the edges—not just on the easy examples.

An uncertainty-aware evaluation studio for building reviewed test suites, comparing API-hosted models, and understanding where predictions break down.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Storage](https://img.shields.io/badge/Storage-SQLite-003B57?logo=sqlite&logoColor=white)
![Inference](https://img.shields.io/badge/Inference-Provider%20APIs-6C5CE7)

**CPU-friendly · Human-reviewed ground truth · No local model downloads**

**Live app:** [InnerSight AI — Model evaluation](https://innersight-ai.vercel.app/)

---

## At a glance

InnerSight AI helps you evaluate classification models against realistic, labeled examples—including ambiguous, incomplete, typo-heavy, contradictory, rare, and out-of-scope inputs.

> **The point is evaluation, not blind synthetic training.** Generated and imported cases are proposals until a person reviews them. InnerSight does not train or fine-tune models.

| Build a suite            | Probe edge cases                                 | Compare models                             | Learn from results                                        |
| ------------------------ | ------------------------------------------------ | ------------------------------------------ | --------------------------------------------------------- |
| Define a task and labels | Generate deterministic cases or import a dataset | Run approved cases against configured APIs | Review errors, uncertainty, calibration, and disagreement |

## Contents

[Quick start](#quick-start-windows-powershell) ·
[First evaluation](#your-first-evaluation) ·
[How it works](#how-it-works) ·
[Supported models](#supported-providers-and-exact-model-ids) ·
[Metrics](#reading-the-metrics-correctly) ·
[GitHub](#push-to-github) ·
[Vercel](#deploying-on-vercel)

## What you can do

- **Create classification suites** with task descriptions, labels, and optional validation rules.
- **Import datasets in bulk** from UTF-8 CSV or JSON instead of adding cases one at a time.
- **Generate deterministic edge cases** covering ambiguity, missing details, typos, paraphrases, contradictions, rare combinations, and out-of-scope requests.
- **Review every label** before it becomes evaluation ground truth. Edit, approve, reject, and export cases.
- **Evaluate API-hosted models** from the server. No GPU or local inference runtime is required.
- **Inspect versioned runs** with per-model/per-case status, latency, confidence, and safe error messages.
- **Understand model quality** with accuracy, per-label precision/recall/F1, confusion matrices, edge-case breakdowns, disagreement, Brier score, and ECE when sample sizes permit.
- **Export results** as CSV or JSON without API credentials.

## Quick start (Windows PowerShell)

**Requirements:** Python 3.11+, an API key for at least one supported provider, and an internet connection for inference. No GPU is required.

```powershell
cd "D:\PY Projects\InnerSight AI"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your own provider key(s) to `.env`. Keep the actual values private; do not paste them into source code, screenshots, issue reports, or chat messages.

```dotenv
Mistral_API_Key=
OpenRouter_API_Key=
Gemini_API_Key=
Groq_API_key=
```

Run the app:

```powershell
python -m uvicorn app.main:app --reload
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)**. Interactive API documentation is at **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**.

The local SQLite database is created at `data/innersight.sqlite3`. To override its location, set `INNERSIGHT_DB_PATH`; leave it unset for the normal local path.

## Your first evaluation

1. Create a test suite and define its classification task and labels.
2. Import your labeled CSV/JSON dataset, or add cases / generate edge-case proposals.
3. Review each case, correct its expected label if needed, and approve only cases you trust.
4. Choose one or more configured model IDs and run the approved cases.
5. Inspect each model’s metrics and per-case outcomes. Export the run if you need to share or compare it.

### Dataset import

CSV accepts an input column such as `input`, `text`, `query`, `message`, `utterance`, `sentence`, or `request`, plus an optional expected-label column such as `expected_label`, `label`, `category`, `intent`, or `topic`.

```csv
text,label
"I was charged twice for my subscription",billing
"The mobile app closes whenever I open settings",technical
```

JSON can be a list of cases, an object containing a `cases` list, or an object containing a `data` list. Importing this app’s own case exports is supported.

**Limits:** UTF-8, 2 MB, and 500 rows per file. Invalid rows are reported; exact normalized duplicates are flagged. Labels are matched to the suite case-insensitively. Imported rows start in **Needs Review** and are not automatically approved. If you approve a valid duplicate with the same label, it becomes the reviewed representative and the previous matching case is marked as a duplicate; an approved run includes only that one representative.

> **Important:** “74 imported” means the rows were processed and stored—not that 74 new, approved cases are ready for a run. If the feedback also says “74 duplicates flagged,” those rows match cases already in that suite. A valid duplicate with the same label can now be approved as the representative; the previous matching case becomes a duplicate, so the run still evaluates only one copy. A duplicate with a conflicting label must be edited to resolve the conflict first.

## How it works

```mermaid
flowchart LR
    U[User] --> UI[Browser UI]
    UI --> API[FastAPI application]
    API --> DB[(SQLite)]
    API -->|server-side requests| P[Configured model APIs]
    P --> API
    API -->|validated predictions and metrics| UI
```

- **FastAPI** serves the UI and typed JSON endpoints.
- **SQLite** stores suites, cases, review decisions, versioned runs, and result snapshots.
- **Provider adapters** keep API credentials on the server and enforce exact model IDs.
- **Pydantic validation** checks model response shape, labels, confidence, and abstention.
- **Deterministic generation** creates reviewable test proposals without GPU dependencies.

Calls are made sequentially. A single retry is used for transient transport/server errors; rate limits are not retried or bypassed. A failed model/case result is recorded explicitly and does not erase results from other models.

## Supported providers and exact model IDs

The model ID shown in the UI is the ID sent to that provider. InnerSight does not silently substitute models or use a hidden judge model.

| Provider   | Server environment variable | Configured model ID                                                                          |
| ---------- | --------------------------- | -------------------------------------------------------------------------------------------- |
| Mistral    | `Mistral_API_Key`         | `mistral-small-latest`                                                                     |
| OpenRouter | `OpenRouter_API_Key`      | `openrouter/free`                                                                          |
| Gemini     | `Gemini_API_Key`          | `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite` |
| Groq       | `Groq_API_key`            | `openai/gpt-oss-120b`                                                                      |

### Mistral availability check

`mistral-small-latest` is the exact ID used by [Mistral’s API quickstart](https://docs.mistral.ai/inference/quickstarts/send-your-first-request). A `400` usually means the provider rejected the model ID, account access, or request format; a `402` indicates billing or usage access needs attention. Check the provider account and API entitlements before changing model IDs. InnerSight surfaces these failures and never falls back to another provider.

## Reading the metrics correctly

| Signal                             | What it tells you                                             | What it does *not* tell you                                 |
| ---------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------- |
| Accuracy / precision / recall / F1 | How predictions compare with approved expected labels         | How the model will perform on every real-world population     |
| Confidence                         | The confidence value reported by the model                    | A calibrated probability unless calibration has been measured |
| Agreement                          | How much the selected models overlap on their predictions     | Truth, correctness, or probability of truth                   |
| Consensus                          | Deterministic equal-weight majority over eligible predictions | A second model’s independent verification                    |

- Only reviewed/approved expected labels are used as ground truth for evaluation metrics.
- Accuracy and Brier score require at least **5** eligible predictions. Per-label precision/recall/F1 require at least **2** examples of that expected label.
- ECE uses 10 equal-width bins and is shown only with at least **20** reviewed, non-abstaining predictions.
- Brier score is based on confidence in correctness (`confidence` versus correct/incorrect), not a multiclass probability vector.
- Abstentions count as incorrect for accuracy; they are excluded from confidence calibration.
- Small samples can produce unstable numbers. Use a representative, human-labeled holdout set before drawing conclusions.

## Configuration and security

- Provider keys are read server-side from environment variables / `.env`; the browser receives key-presence status only.
- `.env` is ignored by Git. `.env.example` contains blank placeholders.
- Keys are never intentionally written to application logs, browser storage, exports, or API responses.
- Provider error bodies and request headers are not returned to the user.
- Do not expose this unauthenticated local MVP to untrusted networks. Add authentication, rate limiting, and operational monitoring before making it a shared service.
- Model availability, account entitlements, rate limits, and inference costs depend on each provider.

## Tests

Run the project’s standard-library test suite:

```powershell
python -m unittest discover -s tests -v
```

If `pytest` is installed in your environment, you can also run:

```powershell
python -m pytest -q
```

## Push to GitHub

These commands assume a new local Git repository and GitHub CLI (`gh`) installed:

```powershell
cd "D:\PY Projects\InnerSight AI"
git init -b main
git add .gitignore README.md .env.example requirements.txt app static tests
git status --short
git check-ignore .env data/innersight.sqlite3
git diff --cached --stat
git commit -m "Initial commit: InnerSight AI"
gh auth login
gh repo create innersight-ai --private --source=. --remote=origin --push
```

Review the staged file list before committing. `.env`, `.venv`, and `data/` are excluded by `.gitignore`; never force-add them. Choose `--public` instead of `--private` only if you intend to publish the source.

If you already created the GitHub repository in the browser, replace the `gh repo create ...` line with:

```powershell
git remote add origin https://github.com/MuhammadAsad29/innersight-ai.git
git push -u origin main
```

## Deploying on Vercel

Vercel supports [FastAPI’s Python runtime](https://vercel.com/docs/frameworks/backend/fastapi) and recognizes this project’s `app/main.py` entrypoint. A demo deployment can be created with:

```powershell
npm install --global vercel
vercel login
vercel link
vercel env add Mistral_API_Key production
vercel env add INNERSIGHT_DB_PATH production
vercel --prod
```

When prompted, enter the secret key privately and set `INNERSIGHT_DB_PATH` to `/tmp/innersight.sqlite3`. Add any other provider variables you plan to use with `vercel env add <EXACT_VARIABLE_NAME> production`. Do not upload `.env`.

> **Vercel persistence warning:** `/tmp` is temporary serverless storage. Its SQLite database can be reset on a cold start and is not shared reliably between function instances. This deployment is suitable only for a disposable demo; suites and evaluation history are **not durable**. For a real deployment, first replace SQLite with a persistent database (for example, managed PostgreSQL), add authentication, and configure the provider keys as Vercel environment variables. Do not treat a successful Vercel deployment as production-ready storage.

## Current MVP boundaries

- Classification evaluation only; no model training or fine-tuning.
- Synthetic data is a proposal—not ground truth—and requires human review.
- SQLite is for local development; serverless Vercel storage is temporary.
- No authentication or multi-user access control is included.
- API costs, quotas, model changes, and account eligibility remain provider-controlled.

---

**InnerSight AI** · Evaluate carefully. Review the edges. Keep uncertainty visible.
