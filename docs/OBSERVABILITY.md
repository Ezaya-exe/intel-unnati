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

Create a Langfuse project and set these environment variables (in `.env` for
local use):

```env
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Set `LANGFUSE_BASE_URL` to the endpoint for your Langfuse region or self-hosted
instance. Restart the app after setting the variables. Groq LLM calls are
recorded through the LangChain callback with model timing and token usage.
Configure the matching Groq model's pricing in Langfuse to see estimated LLM
costs. Retrieval appears as a `vector_retrieval` span with elapsed time, result
count, and `database_cost: 0` because ChromaDB runs locally in this project.
When credentials are not set, tracing is disabled and the RAG app works
without Langfuse.
