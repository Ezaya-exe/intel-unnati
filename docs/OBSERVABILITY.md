# RAG evaluation and monitoring

## RAGAS evaluation

Install the project dependencies, configure `GROQ_API_KEY`, then run:

```bash
python eval_ragas.py -n 5   # quick sample
python eval_ragas.py       # all 50 questions
python eval_ragas.py -n 18 --stratified  # spread the sample across grade/subject groups
```

The script writes per-question scores to `data/evaluation/ragas_scores.csv`
and mean `faithfulness` and `answer_relevancy` scores to
`data/evaluation/ragas_summary.json`. Evaluation uses Groq both to generate
answers and to judge the metrics, so it makes billable/rate-limited API calls.
Stratified runs write separate `*_stratified` result files. A saved response set
can be rescored without calling the RAG generator using
`python eval_ragas.py --score-existing --stratified`.

## Langfuse tracing

Create a Langfuse project, create its API keys, and set these environment
variables in `.env` for local use:

```env
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Set `LANGFUSE_BASE_URL` to the endpoint for your Langfuse region or self-hosted
instance. Restart the app after setting the variables. Every `ask()` and
`ask_stream()` call creates a parent `rag_request` trace. Retrieval appears as
one or more nested `vector_retrieval` spans, including grade fallback searches.
They include elapsed time, result count, backend, and zero database cost
because ChromaDB runs locally. LLM calls use the LangChain callback for model
timing and token usage when the provider includes usage in its response.

Estimated LLM cost appears after you define pricing for the model in Langfuse
Project Settings → Models. For AIRouter, add the exact model ID from
`AIROUTER_MODEL` (currently `tencent/hy4-flash`) and its input/output token
prices from AIRouter's pricing page. End-to-end latency and retrieval/source
metrics appear on the parent RAG trace; token usage and estimated cost appear
on its nested LLM generation. Langfuse needs token usage plus a matching model
price to calculate cost. If AIRouter does not return usage, traces still show
timing, but estimated cost will be unavailable until usage is ingested.

When credentials are not set, tracing is disabled and the RAG app works
without Langfuse. The SDK is optional at runtime; install project dependencies
to enable export.
