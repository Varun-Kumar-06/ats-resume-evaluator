---
title: ATS Resume Evaluator
emoji: 📄
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8501
pinned: false
---

# ATS Resume Evaluator

Compare a resume PDF with a job description. The app shows:

- An overall match score from 0 to 100.
- A breakdown: semantic similarity, keyword coverage, and section completeness.
- A bar chart of the missing keywords.
- Which standard sections exist and which are missing.
- A JSON report you can download.
- Optional rewrite suggestions from an LLM, with an offline fallback.

The score shows how close the meanings of the two texts are. It is not a
test of the candidate's ability.

## Architecture

```text
                 +-----------------------------------+
  Resume PDF --->| pdfplumber: text extraction       |
                 +-----------------+-----------------+
                                   |
  Job description ---------------->+----------------------+
                                   |                      |
                                   v                      v
                 +--------------------------+   +---------------------+
                 | normalize_text           |   | sentence_transformers|
                 | (aliases: ML <-> machine |   | all-MiniLM-L6-v2     |
                 |  learning, k8s <-> k8s)  |   | chunked embeddings   |
                 +------------+-------------+   +----------+----------+
                              |                            |
                              v                            v
                 +--------------------------+   +---------------------+
                 | _top_jd_keywords (TF-IDF)|   | cosine_similarity   |
                 | parse_sections + weights |   | -> semantic score   |
                 +------------+-------------+   +----------+----------+
                              |                            |
                              +-------------+--------------+
                                            |
                                            v
                         +---------------------------------------+
                         | evaluate_text: score breakdown        |
                         | overall, semantic, coverage, sections |
                         +------------------+--------------------+
                                            |
                    +-----------------------+-----------------------+
                    |                       |                       |
                    v                       v                       v
          +-------------------+   +-------------------+   +-------------------+
          | streamlit_app.py  |   | CLI (ats_evaluator|   | suggest_rewrites  |
          | upload, metrics,  |   | .py --suggest     |   | LLM from .env, or |
          | chart, JSON       |   | --no-llm)         |   | offline tips      |
          +-------------------+   +-------------------+   +-------------------+
```

## Files

- `ats_evaluator.py`: scoring, keyword matching, sections, CLI, and LLM tips.
- `streamlit_app.py`: the web app (Streamlit).
- `Dockerfile`: image for Hugging Face Spaces (Docker SDK, port 8501).
- `requirements.txt`: pinned Python packages for the app (no dev tools).
- `requirements-dev.txt`: adds `pytest` for tests.
- `tests/test_evaluator.py`: pytest tests.
- `.env.example`: template for LLM settings. Copy it to `.env`.

## Setup (fresh clone, 3 commands)

```bash
python -m venv venv
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Use `venv\Scripts\activate` on Windows or `source venv/bin/activate` on
macOS/Linux before the last two commands if your shell needs the virtual
environment active. The first run downloads the embedding model
`all-MiniLM-L6-v2` (about 90 MB). Later runs use the local cache.

## Usage

### Web app

```bash
streamlit run streamlit_app.py
```

Open `http://localhost:8501`, upload a resume PDF, edit the job description,
and read the metrics, chart, and section report. Click **Download JSON report**
to save the result.

### Command line

```bash
python ats_evaluator.py sample_resume.pdf
python ats_evaluator.py sample_resume.pdf --jd-file jd.txt --top-n 10
python ats_evaluator.py sample_resume.pdf --suggest
python ats_evaluator.py sample_resume.pdf --suggest --no-llm
```

| Flag | What it does |
| --- | --- |
| `-j`, `--jd-file` | Read the job description from a text file. |
| `-n`, `--top-n` | Set how many top keywords to check (default 10). |
| `-s`, `--suggest` | Print rewrite suggestions. |
| `--no-llm` | Do not call the LLM. Use only the offline path. |

Without `--suggest`, the tool makes no LLM call.

## Score breakdown

`evaluate_text` and `evaluate_resume` return a dict:

```json
{
  "overall": 85.1,
  "semantic_similarity": 77.8,
  "keyword_coverage": 0.88,
  "section_completeness": 1.0,
  "missing_keywords": ["cloud deployment"]
}
```

- `overall = 0.5 * semantic_similarity + 0.3 * keyword_coverage * 100 + 0.2 * section_completeness * 100`
- `semantic_similarity`: cosine similarity of chunk-averaged embeddings, 0 to 100.
- `keyword_coverage`: average section-weighted presence of the top job description
  keywords, 0 to 1.
- `section_completeness`: the part of the four standard sections that exist, 0 to 1.
- `missing_keywords`: top keywords that the resume does not show fully.

Related terms count as the same skill. For example, `ML` counts as
`machine learning`, and `k8s` counts as `kubernetes`.

## Sections and weights

The section parser finds `SUMMARY`, `SKILLS`, `EXPERIENCE`, and `EDUCATION`,
including common aliases such as `Profile`, `Technical Skills`,
`Work Experience`, and `Academic Background`.

| Section | Weight for a keyword | Reason |
| --- | --- | --- |
| SKILLS | 1.0 | A direct list of skills. |
| EXPERIENCE | 1.0 | Proof that the skill was used. |
| EDUCATION | 0.6 | A partial signal. |
| SUMMARY | 0.4 | A claim, not proof. |
| Text above the first header | 0.5 | Name, title, and contact details. |

A keyword counts fully only at 1.0. A keyword in SUMMARY or EDUCATION is
still reported as missing, so the candidate knows to add it to SKILLS or
EXPERIENCE.

## LLM rewrite suggestions

Copy `.env.example` to `.env` and fill in your values:

```text
ARK_API_KEY=your_api_key
ARK_MODEL=your_model_endpoint_id
# ARK_BASE_URL=https://ark.cn-oschina-1.volces.com/api/v3/chat/completions
```

The API key stays in `.env`. The file is in `.gitignore` and is not
committed. The LLM is BytePlus ModelArk, which uses an OpenAI-compatible
chat API.

- `--suggest` asks the LLM for concrete edits such as "Add a bullet under
  EXPERIENCE that shows Docker usage."
- If the key or model is missing, or the request fails, the tool uses
  offline tips instead and says why.
- `--no-llm` always uses the offline path, with no API cost.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

The tests cover alias matching, empty input, missing keywords, section
parsing and weights, offline suggestions, CLI flags, and the Streamlit
report builder.

## Deploy

### Hugging Face Spaces (Docker)

The `Dockerfile` builds a CPU-only image and downloads the embedding model
at build time. The `README.md` front matter sets `sdk: docker` and
`app_port: 8501`.

```bash
hf auth login
hf repos create <username>/ats-resume-evaluator --type space --sdk docker
hf upload <username>/ats-resume-evaluator streamlit_app.py --repo-type space
hf upload <username>/ats-resume-evaluator ats_evaluator.py --repo-type space
hf upload <username>/ats-resume-evaluator requirements.txt --repo-type space
hf upload <username>/ats-resume-evaluator Dockerfile --repo-type space
hf upload <username>/ats-resume-evaluator README.md --repo-type space
hf upload <username>/ats-resume-evaluator sample_resume.pdf --repo-type space
hf upload <username>/ats-resume-evaluator .dockerignore --repo-type space
```

Do not upload `.env` or `requirements-dev.txt`. To use LLM tips on the Space,
add `ARK_API_KEY` and `ARK_MODEL` as Space secrets in the Space settings.

Note (December 2026): Hugging Face accepts only `gradio`, `docker`, or
`static` as a new Space SDK, and Docker or Gradio Spaces on free
`cpu-basic` hardware need a PRO subscription. A free Space can only be
static, so it cannot run this Python app.

### Streamlit Community Cloud (free, public GitHub repo)

1. Push this repo to a public GitHub repository.
2. Sign in at https://share.streamlit.io with GitHub.
3. Click **Create app**, pick the repo and branch, and set the main file to
   `streamlit_app.py`.
4. Optional: add `ARK_API_KEY` and `ARK_MODEL` in the app secrets settings
   to turn on LLM tips. Without them, the app uses offline tips.

`requirements.txt` is installed as-is. `requirements-dev.txt` is not needed.
