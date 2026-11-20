"""
NCERT Doubt Solver - Core Module
Implements conversation history, citations, and fallback logic
"""
import sys
import time
from pathlib import Path
from typing import Optional, Dict, Any, List

from dotenv import load_dotenv
load_dotenv()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval.vector_store import NCERTVectorStore
from utils.timer import Timer
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
SCOPE_RELEVANCE_THRESHOLD = float(os.environ.get("RAG_SCOPE_THRESHOLD", "-3.82"))
GRADE_FALLBACK_MARGIN = float(os.environ.get("RAG_GRADE_FALLBACK_MARGIN", "1.5"))

# NCERT-related keywords for scope checking
NCERT_KEYWORDS = [
    'ncert', 'textbook', 'chapter', 'class', 'grade', 'math', 'science',
    'social', 'history', 'geography', 'civics', 'economics', 'physics',
    'chemistry', 'biology', 'english', 'equation',
    'theorem', 'formula', 'definition', 'explain', 'what is', 'how to',
    'solve', 'calculate', 'find', 'prove', 'describe', 'compare',
    'photosynthesis', 'rational', 'integer', 'fraction', 'democracy',
    'constitution', 'climate', 'ecosystem', 'cell', 'atom', 'molecule',
    'water cycle', 'solar system', 'energy', 'force', 'motion',
]


def is_in_scope(
    question: str,
    context_results: List[Dict],
    threshold: float = SCOPE_RELEVANCE_THRESHOLD,
) -> bool:
    """Check if question is within NCERT scope based on retrieved context relevance."""
    if not context_results:
        return False

    # CachedReranker writes ``rerank_score``. Prefer it so this gate uses the
    # actual cross-encoder relevance score instead of silently reading zero.
    available_scores = []
    for chunk in context_results:
        score = chunk.get('rerank_score', chunk.get('relevance_score', chunk.get('score')))
        if score is not None:
            available_scores.append(float(score))
    return max(available_scores) >= threshold if available_scores else True


def filter_relevant_chunks(
    context_results: List[Dict],
    threshold: float = SCOPE_RELEVANCE_THRESHOLD,
) -> List[Dict]:
    """Drop low-relevance reranked chunks before they can ground an answer."""
    filtered = []
    for chunk in context_results:
        score = chunk.get('rerank_score', chunk.get('relevance_score', chunk.get('score')))
        if score is None or float(score) >= threshold:
            filtered.append(chunk)
    return filtered


def format_citations(sources: List[Dict]) -> List[Dict]:
    """Format sources into citation format"""
    citations = []
    for i, source in enumerate(sources, 1):
        citation = {
            'index': i,
            'text': source.get('text', '')[:200] + '...' if len(source.get('text', '')) > 200 else source.get('text', ''),
            'grade': source.get('metadata', {}).get('grade', 'N/A'),
            'subject': source.get('metadata', {}).get('subject', 'N/A'),
            'page': source.get('metadata', {}).get('page_number', source.get('metadata', {}).get('page', 'N/A')),
            'source_file': source.get('metadata', {}).get(
                'source_file', source.get('metadata', {}).get('textbook', 'N/A')
            ),
        }
        citations.append(citation)
    return citations


class NCERTDoubtSolver:
    """
    Main doubt solver class with:
    - Conversation history
    - Citations
    - "I don't know" fallback
    """

    def __init__(
        self,
        use_wsl_server: bool = False,
        vector_db_path: Optional[str] = None,
    ):
        """Initialize the doubt solver"""
        logger.info("Initializing NCERT Doubt Solver...")

        # Initialize vector store
        self.vector_store = NCERTVectorStore(persist_directory=vector_db_path)

        logger.info("Doubt Solver initialized!")

    def _generate_answer(self, context: str, question: str) -> str:
        """Generate answer using Groq or local GGUF model."""
        try:
            import os
            provider = os.environ.get("GENERATION_PROVIDER", "groq").lower()

            if provider in {"groq", "airouter"}:
                from generation.groq_generator import generate_answer_groq
                result = generate_answer_groq(context, question)
            else:
                from generation.qwen_gguf import generate_answer_gguf
                result = generate_answer_gguf(context, question)

            if result.get("thinking"):
                logger.debug(f"Thinking Process:\n{result['thinking']}")

            return result["answer"]

        except Exception as e:
            logger.error(f"Generation error: {e}")
            raise

    def _search_with_observability(self, query: str, n_results: int, filters,
                                   use_expansion: bool = True):
        """Trace local vector retrieval and record its latency and result count."""
        def search():
            return self.vector_store.advanced_search(
                query=query,
                n_results=n_results,
                filters=filters or None,
                use_hybrid=True,
                use_rerank=True,
                use_expansion=use_expansion,
            )

        if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
            return search()
        try:
            from langfuse import get_client
            import time as _time
            started = _time.perf_counter()
            with get_client().start_as_current_observation(
                as_type="span", name="vector_retrieval", input={"query": query, "filters": filters}
            ) as span:
                result = search()
                span.update(output={
                    "result_count": len(result.get("results", [])),
                    "latency_seconds": round(_time.perf_counter() - started, 4),
                    "backend": "ChromaDB",
                    "database_cost": 0,
                })
                return result
        except ImportError:
            logger.warning("Langfuse is configured but its SDK is unavailable; skipping retrieval trace")
            return search()

    def _retrieve_with_grade_fallback(self, question: str, n_results: int, filters):
        """Relax only the grade constraint when its passages are not relevant.

        NCERT topics move between grade editions. Keep the requested subject,
        then accept a different grade only when the same reranker scope gate
        finds supporting textbook evidence.
        """
        results = self._search_with_observability(question, n_results, filters)
        chunks = filter_relevant_chunks(results.get('results', []))
        if not filters or 'grade' not in filters:
            return results, False

        strict_score = max(
            (float(c.get('rerank_score', c.get('relevance_score', c.get('score'))))
             for c in results.get('results', [])
             if c.get('rerank_score', c.get('relevance_score', c.get('score'))) is not None),
            default=float('-inf'),
        )
        def expansion_coverage(search_results):
            terms = search_results.get('expansions', [])
            text = ' '.join(c.get('text', '') for c in search_results.get('results', [])).casefold()
            return sum(1 for term in terms if term.casefold() in text)

        strict_coverage = expansion_coverage(results)
        # A grade-matched passage can receive a deceptively good score from a
        # stray mention (e.g. a figure caption). Compare against the same
        # subject across editions when the exact-grade match is not strong.
        if strict_score >= 3.0 and strict_coverage > 0:
            return results, False

        relaxed_filters = {key: value for key, value in filters.items() if key != 'grade'}
        fallback = self._search_with_observability(
            question, n_results, relaxed_filters or None
        )
        fallback_chunks = filter_relevant_chunks(fallback.get('results', []))
        fallback_score = max(
            (float(c.get('rerank_score', c.get('relevance_score', c.get('score'))))
             for c in fallback.get('results', [])
             if c.get('rerank_score', c.get('relevance_score', c.get('score'))) is not None),
            default=float('-inf'),
        )
        fallback_coverage = expansion_coverage(fallback)
        score_gain = fallback_score >= strict_score + GRADE_FALLBACK_MARGIN
        evidence_gain = fallback_coverage > strict_coverage
        if (is_in_scope(question, fallback_chunks)
                and (score_gain or evidence_gain)):
            logger.info(
                "Grade filter relaxed for %r; using supporting textbook passages from another grade",
                question,
            )
            return fallback, True
        return results, False

    def _build_context_with_history(
        self,
        question: str,
        context: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Build context string including recent conversation history."""
        history = conversation_history or []
        if not history:
            return context

    # Compact history: last 2 turns, truncated
        history_parts = []
        for turn in history[-2:]:
            q = turn['question'][:150]
            a = turn['answer'][:200]
            history_parts.append(f"Q: {q}\nA: {a}")

        history_string = "\n".join(history_parts)

    # Context first, history second, with explicit instruction
        full_context = f"""NCERT Context:
    {context}

    Recent Conversation (use this to resolve vague references like "it", "this", "that"):
    {history_string}"""

        return full_context

    def ask(
        self,
        question: str,
        grade: Optional[int] = None,
        subject: Optional[str] = None,
        n_context_chunks: int = 5,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        include_retrieved_contexts: bool = False,
    ) -> Dict[str, Any]:
        """
        Ask a doubt and get an answer (profiled version)
        """
        timer = Timer()
        start_time = time.time()

        # Step 1: Build filters
        with timer.step("1_build_filters"):
            filters = {}
            if grade:
                filters['grade'] = grade
            if subject:
                filters['subject'] = subject

        # Step 2: Retrieve context
        with timer.step("2_advanced_search_TOTAL"):
            search_results, grade_filter_relaxed = self._retrieve_with_grade_fallback(
                question, n_context_chunks, filters
            )

        candidate_chunks = search_results.get('results', [])
        context_chunks = filter_relevant_chunks(candidate_chunks)

        # Step 3: In-scope check
        with timer.step("3_in_scope_check"):
            in_scope = is_in_scope(question, context_chunks)

        # Step 4: Build context string
        with timer.step("4_build_context"):
            context_parts = []
            citations = []

            if len(context_chunks) > 0:
                citations = format_citations(context_chunks)
                for i, chunk in enumerate(context_chunks, 1):
                    source = f"[Source {i}: Grade {chunk['metadata'].get('grade', '?')}, {chunk['metadata'].get('subject', '?')}]"
                    context_parts.append(f"{source}\n{chunk['text']}")

            context_string = "\n\n".join(context_parts)

        # Step 5: Generate
        with timer.step("5_generation_TOTAL"):
            if not in_scope:
                answer = (
                    "I don't know the answer to this question based on the NCERT textbooks. "
                    "Please ask a question related to Grade 5-10 curriculum."
                )
            else:
                with timer.step("5a_build_context_with_history"):
                    full_context = self._build_context_with_history(
                        question, context_string, conversation_history
                    )
                with timer.step("5b_llm_call"):
                    answer = self._generate_answer(full_context, question)

        latency = time.time() - start_time

        timer.print_report()

        result = {
            'question': question,
            'answer': answer,
            'citations': citations,
            'metadata': {
                'grade_filter': grade,
                'subject_filter': subject,
                'num_sources': len(citations),
                'in_scope': in_scope,
                'grade_filter_relaxed': grade_filter_relaxed,
                'latency_seconds': round(latency, 2),
                'timings': timer.report()
            }
        }
        # Keep the public response compact by default; evaluation can opt in
        # to the exact evidence used to generate the answer.
        if include_retrieved_contexts:
            result['retrieved_contexts'] = [chunk['text'] for chunk in context_chunks]
        return result
    def ask_stream(
    self,
    question: str,
    grade: Optional[int] = None,
    subject: Optional[str] = None,
    n_context_chunks: int = 5,
    conversation_history: Optional[List[Dict[str, str]]] = None,
):
        """
    Streaming version of ask().
    Yields dicts with partial state:
        {"type": "citations", "citations": [...]}   # once, at start
        {"type": "token", "text": "..."}             # many times
        {"type": "done", "answer": "...", "metadata": {...}}
    """
        start_time = time.time()

    # Step 1: Build filters
        filters = {}
        if grade:
            filters['grade'] = grade
        if subject:
            filters['subject'] = subject

    # Step 2: Retrieve context
        search_results, grade_filter_relaxed = self._retrieve_with_grade_fallback(
            question, n_context_chunks, filters
        )
        candidate_chunks = search_results.get('results', [])
        context_chunks = filter_relevant_chunks(candidate_chunks)

    # Step 3: In-scope check
        in_scope = is_in_scope(question, context_chunks)

    # Step 4: Build context string + citations
        context_parts = []
        citations = []
        if len(context_chunks) > 0:
            citations = format_citations(context_chunks)
            for i, chunk in enumerate(context_chunks, 1):
                source = f"[Source {i}: Grade {chunk['metadata'].get('grade', '?')}, {chunk['metadata'].get('subject', '?')}]"
                context_parts.append(f"{source}\n{chunk['text']}")
        context_string = "\n\n".join(context_parts)

    # Emit citations early so UI can render them
        yield {"type": "citations", "citations": citations}

    # Step 5: Generate (streaming)
        if not in_scope:
            answer = (
            "I don't know the answer to this question based on the NCERT textbooks. "
            "Please ask a question related to Grade 5-10 curriculum."
        )
            yield {"type": "token", "text": answer}
        else:
            full_context = self._build_context_with_history(
                question, context_string, conversation_history
            )

            from generation.groq_generator import generate_answer_groq_stream

            full_answer = []
            for token in generate_answer_groq_stream(full_context, question):
                full_answer.append(token)
            yield {"type": "token", "text": token}
            answer = "".join(full_answer)

        latency = time.time() - start_time

        yield {
        "type": "done",
        "answer": answer,
        "metadata": {
            'grade_filter': grade,
            'subject_filter': subject,
            'num_sources': len(citations),
            'in_scope': in_scope,
            'grade_filter_relaxed': grade_filter_relaxed,
            'latency_seconds': round(latency, 2),
            }
        }

    def get_stats(self) -> Dict:
        """Get vector store statistics"""
        return self.vector_store.get_collection_stats()


# Quick test
if __name__ == "__main__":
    solver = NCERTDoubtSolver()

    print("\n" + "=" * 60)
    print("Test 1: NCERT Question")
    result = solver.ask("What is a rational number?", grade=8, subject="Mathematics")
    print(f"Question: {result['question']}")
    print(f"Answer: {result['answer'][:300]}...")
    print(f"Citations: {len(result['citations'])}")
    print(f"Latency: {result['metadata']['latency_seconds']}s")
    print(f"In Scope: {result['metadata']['in_scope']}")

    print("\n" + "=" * 60)
    print("Test 2: Out-of-scope Question")
    result = solver.ask("Who won the FIFA World Cup 2022?")
    print(f"Question: {result['question']}")
    print(f"Answer: {result['answer'][:300]}...")
    print(f"In Scope: {result['metadata']['in_scope']}")
