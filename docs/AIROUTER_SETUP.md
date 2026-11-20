# Connect AIRouter

AIRouter is an optional OpenAI-compatible provider for RAG answers and RAGAS
judging. You can use it just for RAGAS while keeping Groq as the answer model.

## 1. Create an AIRouter key

Create an AIRouter account, make an API key, and add prepaid credits. AIRouter's
published pricing has a $1 minimum credit purchase plus a service fee and tax.
Do not commit the API key or paste it into chat.

## 2. Add AIRouter settings to `.env`

Use AIRouter only as the RAGAS judge (keep the current answer provider):

```env
RAGAS_JUDGE_PROVIDER=airouter
AIROUTER_API_KEY=your_airouter_key
AIROUTER_BASE_URL=https://api.airouter.in/v1
RAGAS_JUDGE_MODEL=tencent/hy4-flash
```

To use AIRouter for both answers and judging, also set:

```env
GENERATION_PROVIDER=airouter
AIROUTER_MODEL=tencent/hy4-flash
```

The default model ID is a starting value. Confirm the exact `provider/model`
slug shown in AIRouter's live model catalog and set it in `.env` if it differs.

## 3. Install and run

From the project directory:

```powershell
pip install -r requirements.txt
python eval_ragas.py --score-existing --stratified
```

`--score-existing` reuses saved answers and retrieved contexts, so it runs only
the RAGAS judge. To generate fresh answers through the selected provider and
evaluate the stratified 18-question sample, run:

```powershell
python eval_ragas.py -n 18 --stratified
```

Restart the app after changing `.env` if you enabled AIRouter for answer
generation. Generation and judging providers are independently configurable.
