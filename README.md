# GitHub Contributor Helpdesk

A local RAG app for first-time open-source contributors. Ask how to sync a fork, open a pull request, or request a review. The app selects short excerpts from a curated set of GitHub Docs, links to their original sections, and lets you inspect the five passages it retrieved.

## Run locally

You need Python 3.11+ and [Ollama](https://ollama.com/download). Start Ollama, then run these commands from the project folder in PowerShell.

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:1.7b
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe ingest.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). On macOS or Linux, use `.venv/bin/python` in the last three commands. Ingestion needs internet access to fetch the docs. Once the index and models are on disk, question answering runs locally with no API key.

## How it works

```text
GitHub Docs -> heading-based chunks -> Ollama embeddings -> NumPy index
Question    -> Ollama query embedding -> top five passages by cosine similarity
Question + passages -> Qwen selects evidence blocks -> verbatim excerpts and source links
```

- [ingest.py](ingest.py) extracts the article body and preserves each heading, section URL, and multiline command example. Long sections are split into overlapping chunks. Re-running it atomically refreshes the local index in `.data/`.
- [rag.py](rag.py) declines clearly live pull-request questions and ranks the documentation for other queries. When the best similarity reaches 0.72, Qwen selects evidence blocks with a small JSON schema. The application displays those blocks verbatim and derives citations from their source passages.
- [app.py](app.py) serves the Streamlit screen. **Inspect retrieved passages** shows rank, cosine similarity, citations, and retrieval and generation timings.

The defaults can be overridden with `RAG_OLLAMA_URL`, `RAG_EMBED_MODEL`, and `RAG_CHAT_MODEL`. Rebuild the index after changing the embedding model. Document and query prefixes are chosen for Nomic.

NumPy scores every vector in the small index, so the ranking is easy to inspect. Ollama keeps question answering local. Selecting excerpts preserves the original wording. Qwen can still choose an irrelevant or incomplete excerpt, which the manual evaluation checks separately from citation matching.

## Evaluate

```powershell
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe evaluate.py --case web-sync live-pr
.\.venv\Scripts\python.exe -m unittest test_rag.py
```

The [evaluation set](eval_questions.json) has 15 answerable and five out-of-scope questions, including questions about live repository state. The runner counts expected sources at ranks one and five, expected sources cited, and correct declines. It saves answers, cited text, and every retrieved passage in `.data/evaluation.json` for manual grounding review. A selected run writes `.data/evaluation-selected.json`.

### Latest benchmark

Local run on November 26, 2026, with 16 GitHub Docs articles, 82 passages, Nomic embeddings, and Qwen3 1.7B.

| Check | Result |
| --- | ---: |
| Expected source ranked first | 11/15 |
| Expected source ranked in the top five | 15/15 |
| Answer cited the expected source | 14/15 |
| Complete answer from the cited passages, manual review | 12/15 |
| Correct declines | 5/5 |

The full run took a median of 14.9 seconds per question on this machine. The similarity cutoff was tuned using this development set. The [case-by-case review](evaluation_results.md) lists the grading criteria, the remaining misses, and how to reproduce the run.

The code-suggestion question illustrates a selection error. The correct guide ranked second in the first run, but the model used an article about requesting a reviewer. The current answer includes the code-suggestion steps and cites their source. Some unrelated reviewer instructions still appear alongside them.

## Demo

The [20-second browser demo](output/playwright/github-contributor-helpdesk.webm) shows a cited answer and a decline for a live pull-request question.

1. Ask **How do I sync my fork using the GitHub website?** Open a cited section and inspect its retrieved rank.
2. Ask **Is pull request #42 in my repository ready to merge right now?** The app should decline because it searches a snapshot of documentation.
3. Open an evaluation case and compare the expected source, the passages retrieved, and the answer to diagnose a miss.

## Data attribution

The corpus is drawn from [GitHub Docs](https://github.com/github/docs), licensed under [CC BY 4.0](https://github.com/github/docs/blob/main/LICENSE). [sources.txt](sources.txt) lists the original articles. The ingestion script extracts and chunks their text, and each displayed source links to its original page or section. This is an independent portfolio project.
