---
title: NCERT Doubt Solver
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# NCERT Doubt Solver

A Gradio demo that answers NCERT questions with retrieved textbook context and
source citations. This portfolio demo uses a prepared Chroma/BM25 index and a
Groq or AIRouter generation API key configured as a Space Secret.

The Space downloads its vector index at startup from the Dataset repository set
in `VECTOR_DB_REPO`. It expects `chroma.sqlite3`, the Chroma collection files,
and `bm25_index.pkl` at the Dataset repository root.

This is a portfolio demo using a local NCERT index and a basic per-browser
request throttle. It is not a production student service.
