# Deploy the NCERT Gradio demo to Hugging Face Spaces

This setup is for a portfolio demo. It uses a CPU Space, downloads the prepared
Chroma/BM25 index from a Hugging Face Dataset repository at startup, and calls
Groq or AIRouter for answer generation. It is not configured as a production
student service.

**Plan requirement:** Hugging Face currently requires a PRO subscription for a
personal account to create Gradio or Docker Spaces, including `cpu-basic`.
The Dataset repository can remain private, but hosting the app there is not a
free option for a personal account. Check current [Spaces plan requirements](https://huggingface.co/docs/hub/spaces-overview)
before deploying.

## 1. Upload the prepared index

Install/update the Hugging Face CLI and authenticate locally:

```powershell
python -m pip install --upgrade huggingface_hub
hf auth login
hf repos create YOUR_HF_USERNAME/ncert-rag-index --repo-type dataset --private
```

Upload the existing index to that private Dataset repository. Replace the
repository name with your Hugging Face username (it may differ from your GitHub
username):

```powershell
hf upload YOUR_HF_USERNAME/ncert-rag-index .\data\vector_db . --repo-type dataset
```

The upload should include `chroma.sqlite3`, the Chroma collection directories,
and `bm25_index.pkl`. Do not upload `.env`, API keys, feedback databases, or raw
user conversations.

## 2. Create the Space repository

Create a private Space with the **Docker** SDK, then clone its Git repository:

```powershell
hf repos create YOUR_HF_USERNAME/ncert-rag-demo --repo-type space --sdk docker --private
git clone https://huggingface.co/spaces/YOUR_HF_USERNAME/ncert-rag-demo ..\ncert-rag-demo
```

From the project root, copy these items to `..\ncert-rag-demo`:

- `README_HF_SPACE.md` (copy as the Space repository's `README.md`)
- `Dockerfile`
- `.dockerignore`
- `requirements-space.txt`
- `app.py`
- `src/`

The deployment README has the Space metadata (`sdk: docker`, port `7860`). Commit
and push these files to the Space repository:

```powershell
$spaceDir = Resolve-Path ..\ncert-rag-demo
Copy-Item app.py, Dockerfile, .dockerignore, requirements-space.txt -Destination $spaceDir
Copy-Item README_HF_SPACE.md (Join-Path $spaceDir README.md)
Copy-Item src (Join-Path $spaceDir src) -Recurse
git -C $spaceDir add README.md Dockerfile .dockerignore requirements-space.txt app.py src
git -C $spaceDir commit -m "Prepare NCERT Gradio demo for Spaces"
git -C $spaceDir push
```

Keep the Space private while checking its startup logs and question flow.

## 3. Configure Space variables and secrets

Add these settings in the Space's **Settings** page:

| Name | Type | Value |
| --- | --- | --- |
| `VECTOR_DB_REPO` | Variable | `YOUR_HF_USERNAME/ncert-rag-index` |
| `GENERATION_PROVIDER` | Variable | `groq` or `airouter` |
| `GROQ_MODEL` | Variable | `openai/gpt-oss-20b` (when using Groq) |
| `GROQ_API_KEY` | Secret | Required when using Groq |
| `AIROUTER_MODEL` | Variable | `tencent/hy4-flash` (when using AIRouter) |
| `AIROUTER_BASE_URL` | Variable | `https://api.airouter.in/v1` (when using AIRouter) |
| `AIROUTER_API_KEY` | Secret | Required when using AIRouter |

If the Dataset repository is private, add `HF_TOKEN` as a **Secret** with read
access to that Dataset. A public Dataset does not need `HF_TOKEN`.

Never commit secrets or put them in Space variables; use the Secret field.

## 4. Verify the demo

Wait for the Space to build and start. Startup should log a nonzero chunk count.
Then check:

1. An in-scope question returns an answer with grade, subject, and page citations.
2. An unrelated question produces a fallback.
3. Two separate browser sessions do not share conversation history or feedback.
4. Restarting the Space downloads and loads the index again.
5. Logs show no API key or other secret values.

The free Space filesystem is temporary, so feedback stored in SQLite can be
lost after a restart. The index is re-downloaded from the Dataset repository on
startup. The first startup can take longer while embedding and reranking models
are downloaded and loaded.

## Current demo limits

- The app uses an in-memory, per-browser request throttle. It is a basic guard
  for a demo and does not replace account authentication, a shared global
  provider budget, or production rate limiting.
- The NCERT source index is a local snapshot; rebuilding it and publishing a
  versioned index remains a manual step.
- The saved evaluation run is small and does not establish a production latency
  or answer-quality guarantee.
