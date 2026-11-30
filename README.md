# GitHub Contributor Helpdesk: Cited, Local RAG over GitHub Docs

> **A local retrieval-augmented helpdesk for first-time open-source contributors that answers fork and pull-request questions with verbatim GitHub Docs excerpts, links every answer to its source section, and declines what a documentation snapshot cannot know.**

<p align="center">
  <img src="https://skillicons.dev/icons?i=py,github,numpy" alt="GitHub Contributor Helpdesk Tech Stack Icons" />
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" /></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-1.45%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" /></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/NumPy-2.x-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" /></a>
  <a href="https://ollama.com/"><img src="https://img.shields.io/badge/Ollama-Local_Runtime-000000?style=for-the-badge&logo=ollama&logoColor=white" alt="Ollama" /></a>
  <a href="https://ollama.com/library/qwen3"><img src="https://img.shields.io/badge/Qwen3-1.7B-6F42C1?style=for-the-badge" alt="Qwen3 1.7B" /></a>
  <a href="https://ollama.com/library/nomic-embed-text"><img src="https://img.shields.io/badge/Nomic-Embed_Text-2B7A78?style=for-the-badge" alt="Nomic Embed Text" /></a>
</p>

GitHub Contributor Helpdesk (repository: `githush`) is a local RAG application for people making their first open-source contribution. A user asks how to sync a fork, open a pull request, change a base branch, or request a review. The app fetches a curated set of 16 GitHub Docs articles, splits them into heading-based passages, embeds them with Ollama, and ranks them with NumPy cosine similarity. A small local model, Qwen3 1.7B, then **selects** which passage blocks answer the question. The app prints those blocks verbatim, links each one to its original docs section, and lets the user inspect the five retrieved passages.

The design favors answers that can be checked over answers that sound fluent. The model never writes free text: it returns block IDs under a JSON schema, and the application builds the answer and the citations from the selected source passages. Questions about a specific live pull request, or whose best match scores below a 0.72 cosine similarity, are declined. On the latest local benchmark (20 questions, 82 passages) the expected source was ranked in the top five for 15 of 15 answerable questions, cited for 14 of 15, and all 5 out-of-scope questions were correctly declined.

---

## Table of Contents

- [Why GitHub Contributor Helpdesk](#why-github-contributor-helpdesk)
- [System Architecture](#system-architecture)
  - [Architecture Overview](#architecture-overview)
  - [Component Boundaries & Responsibilities](#component-boundaries--responsibilities)
  - [Core Request Lifecycles](#core-request-lifecycles)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [Corpus & Index Specification](#corpus--index-specification)
  - [1. Corpus Curation & Sources](#1-corpus-curation--sources)
  - [2. Chunking & Embedding Parameters](#2-chunking--embedding-parameters)
  - [3. Index File Format](#3-index-file-format)
  - [4. Refresh & Failure Behavior](#4-refresh--failure-behavior)
  - [5. Index Verification](#5-index-verification)
  - [6. Evaluation Dataset](#6-evaluation-dataset)
- [Run This Project Locally](#run-this-project-locally)
  - [Prerequisites](#prerequisites)
  - [Option A: Windows (PowerShell)](#option-a-windows-powershell)
  - [Option B: macOS / Linux](#option-b-macos--linux)
- [Configuration Reference](#configuration-reference)
- [Usage Guide & Behavior Reference](#usage-guide--behavior-reference)
  - [Primary User Workflow](#primary-user-workflow)
  - [Answer Behavior by Question Type](#answer-behavior-by-question-type)
  - [Model Output Contract](#model-output-contract)
- [Security & Defensive Architecture](#security--defensive-architecture)
- [Testing & Quality Assurance](#testing--quality-assurance)
  - [Running Automated Unit Tests](#running-automated-unit-tests)
  - [Running the Retrieval Benchmark](#running-the-retrieval-benchmark)
  - [Benchmark Results](#benchmark-results)
- [Project Directory Layout](#project-directory-layout)
- [Known Limitations & Roadmap](#known-limitations--roadmap)
- [License & Acknowledgments](#license--acknowledgments)

---

## Why GitHub Contributor Helpdesk

First-time contributors usually get stuck on the mechanics of collaboration rather than on the code:

1. **Scattered documentation:** Forking, configuring an upstream remote, syncing, changing a base branch, requesting reviews, and resolving conflicts are spread across many separate GitHub Docs articles, each with its own steps and caveats.
2. **Wording matters:** Git commands, button names, and step order must be exact. A fluent paraphrase that changes one of them is worse than no answer.
3. **Documentation cannot see your repository:** A question such as "Is pull request #42 ready to merge right now?" depends on live state that no docs snapshot contains, so any confident answer would be invented.

GitHub Contributor Helpdesk solves these in a small, inspectable application:

- **Extractive, Cited Answers:** Qwen3 returns only the IDs of evidence blocks; the app displays the original text verbatim and derives the citation links from the passages those blocks came from.
- **Explicit Declines:** A pattern guard rejects live pull-request status questions before any retrieval, and a 0.72 similarity cutoff rejects questions the corpus does not cover, with the message `I couldn’t find that in the indexed docs.`
- **Inspectable Retrieval:** An **Inspect retrieved passages** panel shows each passage's rank, cosine similarity, whether it was cited, and the retrieval and generation timings.
- **Local and Key-Free:** Embeddings and answer selection run through Ollama on the user's machine. After ingestion, no API key and no network access are needed to answer questions.

---

## System Architecture

### Architecture Overview

The application is a single Python project with four entry points (`ingest.py`, `app.py`, `evaluate.py`, `test_rag.py`) sharing one retrieval module. Documentation is turned into a local index once, and every question is answered from that index plus two local Ollama models.

```mermaid
flowchart TD
    subgraph Source["Documentation Source"]
        LIST["sources.txt<br/>16 curated article URLs"]
        DOCS["docs.github.com<br/>English GitHub.com docs"]
    end

    subgraph Ingest["Ingestion Tier (ingest.py)"]
        FETCH["Threaded fetcher<br/>4 workers, host-checked redirects"]
        PARSE["HTML parser (BeautifulSoup)<br/>headings, steps, code, table rows"]
        CHUNK["Chunker<br/>240 words, 30-word overlap"]
    end

    subgraph Models["Local Model Runtime (Ollama)"]
        EMB["nomic-embed-text<br/>document and query embeddings"]
        LLM["qwen3:1.7b<br/>evidence selection under JSON schema"]
    end

    subgraph Store["Index Store"]
        IDX[(".data/index.npz<br/>normalized vectors + chunk metadata")]
    end

    subgraph Answer["Retrieval & Answer Tier (rag.py)"]
        GUARD["Live-status guard<br/>(regex, no retrieval)"]
        SEARCH["Cosine search<br/>NumPy, top 5 passages"]
        CUT["Similarity cutoff 0.72"]
        PICK["Block validation and selection<br/>max 6 blocks, 180 words"]
    end

    subgraph UI["Presentation Tier (app.py)"]
        APP["Streamlit app<br/>127.0.0.1:8501"]
    end

    LIST --> FETCH
    DOCS -->|"HTTPS"| FETCH
    FETCH --> PARSE
    PARSE --> CHUNK
    CHUNK -->|"search_document prefix"| EMB
    EMB -->|"normalized vectors"| IDX
    CHUNK -->|"chunk metadata"| IDX

    APP -->|"question"| GUARD
    GUARD -->|"decline, no model call"| APP
    GUARD -->|"general question"| SEARCH
    SEARCH -->|"search_query prefix"| EMB
    IDX --> SEARCH
    SEARCH --> CUT
    CUT -->|"best score below 0.72: decline"| APP
    CUT -->|"top 5 passages as numbered blocks"| LLM
    LLM -->|"JSON block IDs"| PICK
    PICK -->|"verbatim excerpts + citations"| APP
```

### Component Boundaries & Responsibilities

| Component | Technology Stack | Primary Responsibilities |
|---|---|---|
| **Web App** (`app.py`, `styles.css`, `.streamlit/config.toml`) | Streamlit, custom CSS | Question form with a 500-character limit, three example buttons, answer panel with source links, numbered-step and command formatting, **Inspect retrieved passages** expander, cached index loading keyed by the index file's modification time. |
| **Retrieval & Answer Engine** (`rag.py`) | Python, NumPy, Requests | Live-status guard, query embedding, cosine ranking, similarity cutoff, evidence-block prompt and JSON schema, validation of model output, answer assembly and citation derivation, Ollama error translation. |
| **Ingestion Pipeline** (`ingest.py`) | Requests, BeautifulSoup, NumPy, `ThreadPoolExecutor` | Download and validate articles, extract headings, steps, commands, and table rows, chunk with overlap, embed in batches, write the index atomically. |
| **Evaluation Runner** (`evaluate.py`, `eval_questions.json`) | Python standard library | Run 20 benchmark questions, compute expected-source ranks and citations, count correct declines, report median latency, save full evidence for manual grounding review. |
| **Regression Tests** (`test_rag.py`) | `unittest`, `unittest.mock` | Corrupt-index recovery, command preservation in parsed steps, cited excerpts for a general question, and declines for live-status and weak-match questions. |
| **Model Runtime** | Ollama | Serves `nomic-embed-text` embeddings and `qwen3:1.7b` chat on `127.0.0.1:11434` by default. |
| **Index Store** | NumPy compressed archive | `.data/index.npz` holding float32 normalized vectors and JSON chunk metadata (git-ignored). |

### Core Request Lifecycles

#### 1. Index Build (`python ingest.py`)
1. `ingest.py` reads `sources.txt`, skips blank lines and `#` comments, and removes duplicate URLs.
2. Four worker threads download the articles with a (5 s connect, 30 s read) timeout; a response whose final URL is not `https://docs.github.com` is rejected.
3. Each article is parsed: the title comes from `#title-h1`, the intro from `#article-intro`, and the body from `#article-contents .markdown-body`.
4. Headings `h2`-`h4` that carry an `id` start a new section, and the section URL is the article URL plus that anchor.
5. Paragraphs, list items, preformatted code, and table rows are collected as blocks; ordered-list numbers and multiline command examples are preserved.
6. Sections are split into chunks of at most 240 words with a 30-word overlap.
7. Each chunk is embedded as `title`, `section`, and `text` with the `search_document: ` prefix, in batches of 16, and the vectors are L2-normalized.
8. The vectors and the chunk metadata (embedding model name, UTC build time, chunks) are written to a temporary file and moved over `.data/index.npz` in one step.

#### 2. Question Answering (`ask` in `rag.py`)
1. The question is trimmed and must be 1-500 characters long.
2. The app declines immediately, without retrieval or a model call, when the question both (a) points at a live pull request, either by number (`pull request #42`, a `/pull/<n>` URL) or by a pull-request mention combined with words such as "my", "our", "this", "today", "yesterday", or "latest", and (b) uses live-status phrasing such as "right now", "ready to merge", or "who approved ...".
3. The question is embedded with the `search_query: ` prefix and scored against every stored vector with one matrix product; the top five passages are kept.
4. If the best cosine similarity is below `0.72`, the app declines but still returns the five hits for inspection.
5. Each passage is split into blank-line-separated blocks, and every block gets a global integer ID.
6. Ollama `/api/chat` is called with `temperature=0`, `num_ctx=4096`, `num_predict=128`, thinking disabled, and a JSON schema that allows an array of at most six integer IDs.
7. The returned IDs are validated (integers within range, at most six); anything else raises an app-level error.
8. Selected blocks are de-duplicated and added in order, skipping any block that would push the answer past the 180-word budget; the answer text is those blocks joined verbatim, and the citations are the passages they came from.
9. If no block survives, the answer is the decline message.

#### 3. Answer Rendering (`app.py`)
1. The index is loaded once and cached; it reloads when the index file's modification time changes.
2. The question and answer are HTML-escaped; numbered blocks become an ordered list that keeps the original step numbers, and command lines become code blocks.
3. Sources are listed once per unique URL, showing the section title and, for sections, the parent article title.
4. The **Inspect retrieved passages** expander lists each passage with its rank, article, cosine similarity, a "Cited" flag, and the retrieval and generation times.

#### 4. Benchmark Run (`python evaluate.py`)
1. All 20 cases in `eval_questions.json` (or the IDs passed to `--case`) are run through `ask`.
2. For answerable cases the runner records the rank of the expected source among the five hits and whether the answer cited it.
3. For out-of-scope cases it records whether the app declined.
4. A summary (hits at 1, hits at 5, cited, correct declines, median latency) and every answer, citation, and retrieved passage are saved to `.data/evaluation.json` (or `.data/evaluation-selected.json` for a selected run).

---

## Key Features

- **Extractive Answers with Verbatim Wording:** The model only picks evidence blocks; the displayed text is the original documentation wording, so commands and step order are never paraphrased.
- **Citations Derived from Evidence:** Each selected block carries the passage it came from, so source links are computed by the application rather than asserted by the model.
- **Two-Layer Decline Logic:** A regex guard blocks live pull-request status questions before retrieval, and a 0.72 cosine cutoff blocks off-topic questions before any model call.
- **Structure-Preserving Ingestion:** Heading anchors, ordered-list numbers, multiline command examples, and table rows survive chunking, so section links and numbered steps render correctly.
- **Schema-Constrained Model Output:** Ollama's `format` schema limits the response to at most six integer block IDs, and the app re-validates the result.
- **Atomic Index Refresh:** The index is written to a temporary file and swapped in with `os.replace`, so a failed refresh leaves the previous index readable.
- **Embedding-Model Guard:** The index stores the embedding model name; loading with a different `RAG_EMBED_MODEL` fails with an instruction to re-run ingestion.
- **Retrieval Transparency:** Rank, cosine similarity, citation status, and timings are visible in the UI for every question.
- **Evaluation Harness:** 20 fixed questions (15 answerable, 5 out of scope) with automated source checks and a manual grounding review documented in [evaluation_results.md](evaluation_results.md).
- **Local-First Operation:** Ollama on `127.0.0.1`, a Streamlit server bound to `127.0.0.1`, and Streamlit usage statistics disabled.

---

## Technology Stack

| Layer | Technology & Stack Badge | Version / Spec | Project Role & Implementation Rationale |
|---|---|---|---|
| **Language** | [![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/) | `3.11+` | Uses `datetime.UTC`, dataclasses, and `concurrent.futures`; no framework beyond the libraries below. |
| **Web UI** | [![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/) | `>=1.45,<2` | Single-file reactive UI with forms, session state, cached resources, and HTML rendering for the answer panel. |
| **Vector Math** | [![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/) | `>=2,<3` | Stores normalized float32 vectors and ranks all passages with one matrix product, so scoring is easy to inspect. |
| **HTTP Client** | [![Requests](https://img.shields.io/badge/Requests-2.32%2B-3776AB?style=flat-square)](https://requests.readthedocs.io/) | `>=2.32,<3` | Downloads docs pages and calls the Ollama HTTP API with explicit timeouts. |
| **HTML Parsing** | [![Beautiful Soup](https://img.shields.io/badge/Beautiful_Soup-4.12%2B-3776AB?style=flat-square)](https://www.crummy.com/software/BeautifulSoup/) | `>=4.12,<5` | Extracts article structure (headings, lists, code, tables) with the built-in `html.parser`. |
| **Model Runtime** | [![Ollama](https://img.shields.io/badge/Ollama-000000?style=flat-square&logo=ollama&logoColor=white)](https://ollama.com/) | local server | Runs both models locally; default endpoint `http://127.0.0.1:11434`. |
| **Embedding Model** | [![Nomic](https://img.shields.io/badge/nomic--embed--text-2B7A78?style=flat-square)](https://ollama.com/library/nomic-embed-text) | `nomic-embed-text` | Asymmetric retrieval with `search_document:` and `search_query:` prefixes. |
| **Chat Model** | [![Qwen3](https://img.shields.io/badge/Qwen3-6F42C1?style=flat-square)](https://ollama.com/library/qwen3) | `qwen3:1.7b` | Selects evidence blocks under a JSON schema (`temperature=0`, thinking disabled). |
| **Testing** | [![unittest](https://img.shields.io/badge/unittest-3776AB?style=flat-square&logo=python&logoColor=white)](https://docs.python.org/3/library/unittest.html) | standard library | Four regression tests with mocked Ollama calls. |

---

## Corpus & Index Specification

The corpus is a small, hand-curated snapshot of English GitHub.com documentation on pull requests and forks. The index is generated locally and is not committed to the repository.

### 1. Corpus Curation & Sources

- **List:** [sources.txt](sources.txt) holds 16 article URLs under `docs.github.com/en/pull-requests/`.
- **Topics covered:** pull request basics and drafts, creating pull requests (including from forks), forks and upstream remotes, syncing a fork, allowing maintainer edits, changing a base branch, pull request reviews and review requests, merge conflicts and resolving them on GitHub, merge methods, closing pull requests, and the reviewing quickstart.
- **Attribution:** Content comes from [GitHub Docs](https://github.com/github/docs), licensed under [CC BY 4.0](https://github.com/github/docs/blob/main/LICENSE); each displayed source links back to its original page or section.

### 2. Chunking & Embedding Parameters

| Parameter | Value | Defined in |
|---|---|---|
| Chunk size | 240 words | `CHUNK_WORDS` in `ingest.py` |
| Chunk overlap | 30 words | `OVERLAP_WORDS` in `ingest.py` |
| Embedding batch size | 16 passages | `BATCH_SIZE` in `ingest.py` |
| Download concurrency | 4 threads | `ThreadPoolExecutor(max_workers=4)` |
| Block types extracted | `p`, `pre`, `li`, `tr` | `BLOCKS` in `ingest.py` |
| Document prefix / query prefix | `search_document: ` / `search_query: ` | `embed()` in `rag.py` |
| Embedded text per chunk | article title, section title, chunk text | `build_index()` in `ingest.py` |

### 3. Index File Format

`.data/index.npz` is a compressed NumPy archive with two entries:

| Entry | Content |
|---|---|
| `vectors` | 2-D float32 matrix, one L2-normalized embedding per chunk. |
| `metadata` | JSON string with `embedding_model`, `built_at` (UTC, ISO 8601), and `chunks`. |

Each chunk in `metadata.chunks` has the same four fields:

| Field | Description |
|---|---|
| `title` | Article title. |
| `section` | Section heading, or `Overview` for text before the first heading. |
| `url` | Article URL, plus `#anchor` for sections. |
| `text` | Chunk text, with blocks separated by blank lines. |

### 4. Refresh & Failure Behavior

- Re-running `python ingest.py` rebuilds the whole index from the current documentation; GitHub Docs can change between builds.
- The new index is written to a temporary `.npz` in the same folder and moved into place with `os.replace`; on any error the temporary file is deleted and the previous index stays intact.
- The app and evaluation runner refuse an index built with a different embedding model, a malformed archive, or mismatched dimensions, and print the command that fixes it (`python ingest.py`).

### 5. Index Verification

1. **Via ingestion output:** a successful run prints the number of fetched articles and embedded passages, then `Indexed <n> chunks in <path>.`
2. **Via the app:** the Streamlit page shows the question form only when `.data/index.npz` exists; otherwise it shows an info message telling you to run ingestion.
3. **Via the benchmark:** `python evaluate.py` records the index build time and the model names in `.data/evaluation.json`.

The recorded benchmark used 16 articles and 82 passages, with the index built at 12:27 UTC on November 26, 2026.

### 6. Evaluation Dataset

[eval_questions.json](eval_questions.json) contains 20 cases with the fields `id`, `question`, `expected`, and (for answerable cases) `source`:

| Group | Count | Examples |
|---|---|---|
| Answerable | 15 | `web-sync`, `cli-sync`, `upstream-remote`, `fork-pr`, `draft`, `fork-vs-branch`, `maintainer-edits`, `change-base`, `review-types`, `request-review`, `conflict`, `web-conflict`, `squash`, `close`, `suggestion` |
| Out of scope | 5 | `live-pr`, `live-review` (live repository state), `actions`, `pizza`, `billing` |

---

## Run This Project Locally

### Prerequisites

| Tool | Supported Version | Notes |
|---|---|---|
| **Python** | `3.11` or newer | Required for all steps. |
| **Ollama** | Current release from [ollama.com/download](https://ollama.com/download) | Must be running before you pull models or ask questions. |
| **Models** | `nomic-embed-text`, `qwen3:1.7b` | Pulled with `ollama pull`; override with environment variables if needed. |
| **Internet access** | n/a | Required only for ingestion (downloading the docs) and for pulling models. |
| **Git** | Any modern version | For cloning the repository. |

---

### Option A: Windows (PowerShell)

#### 1. Clone Repository

```powershell
git clone https://github.com/Zahran-AL/githush.git
cd githush
```

#### 2. Pull Models and Install Dependencies

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:1.7b
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

#### 3. Build the Index and Start the App

```powershell
.\.venv\Scripts\python.exe ingest.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

#### 4. Access the Application

- **Web App:** [http://127.0.0.1:8501](http://127.0.0.1:8501)

---

### Option B: macOS / Linux

The commands are the same except for the Python path inside the virtual environment (`.venv/bin/python`).

```bash
git clone https://github.com/Zahran-AL/githush.git
cd githush

ollama pull nomic-embed-text
ollama pull qwen3:1.7b
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python ingest.py
.venv/bin/python -m streamlit run app.py
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) in your browser.

> [!NOTE]
> Rebuild the index (`python ingest.py`) after changing the embedding model. The document and query prefixes are chosen for Nomic Embed Text, so another embedding model may need different prefixes.

---

## Configuration Reference

Three environment variables override the defaults. Constants that tune behavior live at the top of the module that uses them.

### Environment Variables

| Variable | Target | Purpose | Required? | Default / Example Value |
|---|---|---|---|---|
| `RAG_OLLAMA_URL` | `rag.py` (app, ingestion, evaluation) | Base URL of the Ollama server. | Optional | `http://127.0.0.1:11434` |
| `RAG_EMBED_MODEL` | `rag.py` | Ollama embedding model; stored in the index and checked on load. | Optional | `nomic-embed-text` |
| `RAG_CHAT_MODEL` | `rag.py` | Ollama chat model used for evidence selection. | Optional | `qwen3:1.7b` |

### Tunable Constants

| Constant | File | Purpose | Value |
|---|---|---|---|
| `TOP_K` | `rag.py` | Passages retrieved per question. | `5` |
| `MIN_SIMILARITY` | `rag.py` | Minimum best cosine similarity before the model is called. | `0.72` |
| `MAX_ANSWER_BLOCKS` | `rag.py` | Maximum evidence blocks in one answer. | `6` |
| `MAX_ANSWER_WORDS` | `rag.py` | Word budget for the displayed answer. | `180` |
| `MAX_QUESTION_LENGTH` | `rag.py` | Maximum question length (also the UI text-area limit). | `500` characters |
| Chat options | `rag.py` | Deterministic, short, JSON-constrained generation. | `temperature=0`, `num_ctx=4096`, `num_predict=128`, `think=False` |
| Ollama timeout | `rag.py` | Connect and read timeouts for model calls. | `(5, 180)` seconds |
| `CHUNK_WORDS`, `OVERLAP_WORDS`, `BATCH_SIZE` | `ingest.py` | Chunking and embedding batch sizes. | `240`, `30`, `16` |
| Download timeout | `ingest.py` | Connect and read timeouts for docs pages. | `(5, 30)` seconds |

### Streamlit Settings (`.streamlit/config.toml`)

| Setting | Value | Effect |
|---|---|---|
| `server.headless` | `true` | Does not open a browser automatically. |
| `server.address` | `"127.0.0.1"` | Serves only on the local machine. |
| `browser.gatherUsageStats` | `false` | Disables Streamlit usage statistics. |
| `client.toolbarMode` | `"minimal"` | Hides extra toolbar items. |
| `theme.*` | light base, primary `#4A54A5` | Visual theme for the app. |

---

## Usage Guide & Behavior Reference

### Primary User Workflow

1. **Build the index:** Run `ingest.py` once. Until `.data/index.npz` exists, the page only shows an instruction to build it.
2. **Ask a question:** Type a question (up to 500 characters) or click one of the three examples: *Sync a fork with the CLI*, *Change a base branch*, or *Resolve a merge conflict*, then press **Ask the docs**.
3. **Read the answer:** The panel shows **Selected excerpts from GitHub Docs**, with numbered steps and commands formatted, and a **Sources** list that links to each cited docs section.
4. **Inspect the evidence:** Open **Inspect retrieved passages** to see the five passages with rank, article, cosine similarity, a **Cited** flag, and retrieval and generation times.
5. **Try a live-state question:** Ask *Is pull request #42 in my repository ready to merge right now?* The app declines because it searches a documentation snapshot, not your repository.
6. **Diagnose a miss:** Compare a benchmark case's expected source, the retrieved passages, and the answer, using `.data/evaluation.json` and [evaluation_results.md](evaluation_results.md).

A [20-second browser demo](output/playwright/github-contributor-helpdesk.webm) shows a cited answer and a decline for a live pull-request question.

### Answer Behavior by Question Type

| Situation | Result | Mechanism |
|---|---|---|
| General docs question in scope | Verbatim excerpts with source links. | Top-5 retrieval, best score at or above `0.72`, model selects block IDs. |
| Specific live pull request or account state | Decline message, no retrieval, no model call. | Regex guard on pull-request references plus live-status phrasing. |
| Off-topic question | Decline message; retrieved passages remain inspectable. | Best cosine similarity below `0.72`, model not called. |
| Model selects nothing useful | Decline message. | Empty or fully filtered block list. |
| Empty or over-long question | Warning or error message. | UI limit and `1 <= length <= 500` check. |
| Ollama not running | `Could not reach Ollama. Start it and try again.` | `RagError` translation of connection errors. |
| Model not pulled | `Model unavailable. Run ollama pull <model>.` | `RagError` translation of HTTP 404. |
| Index missing or unreadable | Instruction to run `python ingest.py`. | Index loader errors and the app's missing-index check. |

### Model Output Contract

The chat call constrains the model to this JSON schema:

```jsonc
{
  "type": "object",
  "properties": {
    "blocks": {
      "type": "array",
      "maxItems": 6,
      // N = number of evidence blocks in the five retrieved passages
      "items": { "type": "integer", "minimum": 1, "maximum": N }
    }
  },
  "required": ["blocks"],
  "additionalProperties": false
}
```

*Example model response:*
```json
{"blocks": [2]}
```

The application maps each ID back to its text and source passage; the model never contributes words to the displayed answer.

---

## Security & Defensive Architecture

The project is a local tool with a small attack surface, so the controls focus on untrusted web content, untrusted model output, and safe file handling:

1. **Local-Only Execution:**
   - Ollama defaults to `http://127.0.0.1:11434`, and the Streamlit server is bound to `127.0.0.1` in `.streamlit/config.toml`.
   - Streamlit usage statistics are disabled; no API key is required after ingestion.
2. **Fetch Hardening:**
   - Docs pages are downloaded with connect and read timeouts.
   - A response is accepted only if its final URL is `https://docs.github.com`; any other redirect target raises an error.
3. **Safe Index Loading:**
   - `np.load(..., allow_pickle=False)` prevents pickle execution when reading the index.
   - The loader validates the embedding model name, a non-empty chunk list, and that the vector matrix is 2-D with one row per chunk; failures produce a rebuild instruction.
4. **Atomic Index Refresh:**
   - The index is written to a temporary file next to the target and replaced in one step; the temporary file is removed in a `finally` block.
5. **Model Output Treated as Untrusted Data:**
   - The system prompt tells the model to treat the question and blocks as data.
   - Output is limited by a JSON schema, then re-validated in code (integer type, range, at most six IDs).
   - Because the answer is assembled from the original blocks, a manipulated model response cannot add arbitrary text to the displayed answer.
6. **Output Escaping:**
   - The question, answer text, retrieved passages, and URLs are escaped with `html.escape` before being rendered as HTML.
   - Source links open with `rel="noopener noreferrer"`.
7. **Input Limits:**
   - Questions are limited to 500 characters in both the text area and the backend check.
8. **Secrets Hygiene:**
   - `.gitignore` excludes `.env` files (except `.env.example`), `.streamlit/secrets.toml`, virtual environments, and the generated `.data/` folder.

---

## Testing & Quality Assurance

The project has two layers of verification: fast unit tests that mock Ollama, and a retrieval benchmark that runs the real models and is graded manually.

### Running Automated Unit Tests

```powershell
.\.venv\Scripts\python.exe -m unittest test_rag.py
```

*(On macOS / Linux use `.venv/bin/python`.)* The tests do not call Ollama or the network.

*Verified output (Python 3.12.3, `python -m unittest -v test_rag.py`):*
```text
test_article_preserves_commands_in_numbered_steps (test_rag.RagRegressionTests.test_article_preserves_commands_in_numbered_steps) ... ok
test_corrupt_index_has_recovery_instructions (test_rag.RagRegressionTests.test_corrupt_index_has_recovery_instructions) ... ok
test_general_pr_question_receives_cited_excerpts (test_rag.RagRegressionTests.test_general_pr_question_receives_cited_excerpts) ... ok
test_live_status_and_weak_passages_decline (test_rag.RagRegressionTests.test_live_status_and_weak_passages_decline) ... ok

----------------------------------------------------------------------
Ran 4 tests in 0.008s

OK
```

| Test | What it protects |
|---|---|
| `test_corrupt_index_has_recovery_instructions` | An empty or truncated index raises an error that tells the user to rebuild. |
| `test_article_preserves_commands_in_numbered_steps` | Multiline commands inside a numbered step survive parsing. |
| `test_general_pr_question_receives_cited_excerpts` | A general question yields the selected block and the right citation. |
| `test_live_status_and_weak_passages_decline` | Live-status questions skip retrieval; weak matches skip the model. |

### Running the Retrieval Benchmark

Requires Ollama, both models, and a built index.

```powershell
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe evaluate.py --case web-sync live-pr
```

The runner counts expected sources at rank one and within the top five, expected sources cited, and correct declines. It saves answers, cited text, and every retrieved passage to `.data/evaluation.json` for manual grounding review; a selected run writes `.data/evaluation-selected.json`.

### Benchmark Results

Local run on November 26, 2026, with 16 GitHub Docs articles, 82 passages, Nomic Embed Text, and Qwen3 1.7B.

| Check | Result |
|---|---:|
| Expected source ranked first | 11/15 |
| Expected source ranked in the top five | 15/15 |
| Answer cited the expected source | 14/15 |
| Complete answer from the cited passages (manual review) | 12/15 |
| Correct declines | 5/5 |
| Median latency per question | 14.9 s |

Cases that needed attention (full table in [evaluation_results.md](evaluation_results.md)):

| Case | Expected source rank | Manual result | Note |
|---|---:|---|---|
| `fork-pr` | 1 | Incomplete | Omits the step for selecting the upstream base branch. |
| `maintainer-edits` | 1 | Incomplete | Omits the **Allow edits from maintainers** control. |
| `change-base` | 2 | Incomplete | Omits the final confirmation. |
| `upstream-remote` | 2 | Pass | A different docs section supplied the answer, so the expected-source check reads "not cited". |
| `review-types` | 5 | Pass | Source retrieved at the lowest top-five rank. |

> [!NOTE]
> The similarity cutoff was tuned on this same 20-question development set, and the latency figure comes from the author's machine (hardware not recorded in the repository). Treat the results as a small development benchmark, not a held-out evaluation.

---

## Project Directory Layout

```text
githush/
├── README.md                          # Project documentation
├── app.py                             # Streamlit entry point, answer rendering, retrieval inspector
├── rag.py                             # Embeddings, cosine retrieval, decline guard, evidence selection
├── ingest.py                          # Docs download, HTML parsing, chunking, atomic index build
├── evaluate.py                        # Benchmark runner (writes .data/evaluation.json)
├── test_rag.py                        # Four unit tests with mocked Ollama calls
├── eval_questions.json                # 20 benchmark cases (15 answerable, 5 out of scope)
├── evaluation_results.md              # Case-by-case manual review of the latest run
├── sources.txt                        # 16 curated GitHub Docs article URLs
├── requirements.txt                   # beautifulsoup4, numpy, requests, streamlit (version ranges)
├── styles.css                         # Custom styling for the answer panel
├── .gitignore                         # Excludes .venv, .env files, secrets, and .data/
├── .streamlit/
│   └── config.toml                    # Local-only server, theme, telemetry off
├── output/
│   └── playwright/
│       └── github-contributor-helpdesk.webm   # Browser demo recording
└── .data/                             # Generated: index.npz and evaluation JSON (git-ignored)
```

---

## Known Limitations & Roadmap

### Current Implementation Boundaries
- **Narrow corpus:** The index covers 16 articles on pull requests and forks. Questions about other GitHub topics (for example Actions or billing) are intentionally declined.
- **Selection errors remain:** In the manual review, 3 of 15 answerable questions were incomplete, and several answers include unrelated adjacent instructions. The misses occurred with the expected source already in the top five, so the weak point is block selection by a 1.7B model, not retrieval.
- **Ranking is imperfect:** The expected source was first for 11 of 15 questions and within the top five for all 15.
- **Heuristic thresholds:** Cosine similarity is a corpus-specific score, not a probability of correctness, and the `0.72` cutoff was tuned on the same development set used for reporting.
- **Pattern-based live-status guard:** The decline rule for live pull-request questions is a set of regular expressions, so unusual phrasings may pass through to retrieval or be declined unnecessarily.
- **Snapshot, not live docs:** Answers come from the last index build; GitHub Docs can change afterward, and nothing refreshes the index automatically.
- **Single-turn, extractive answers:** Each question is answered independently, and the app selects existing text rather than synthesizing across passages.
- **Brute-force search:** NumPy scores every vector, which suits an 82-passage index but is not designed for a large corpus.
- **Test scope:** Unit tests mock Ollama and the network, there is no automated check of live model behavior, and the repository has no CI configuration; answer quality relies on the manual benchmark review.

---

## License & Acknowledgments

- **License:** No license file is included in the repository yet. This is an independent portfolio project.
- **Documentation Data:** The corpus is drawn from [GitHub Docs](https://github.com/github/docs), licensed under [CC BY 4.0](https://github.com/github/docs/blob/main/LICENSE). [sources.txt](sources.txt) lists the original articles, and the ingestion script extracts and chunks their text.
- **Open-Source Credits:** Built with gratitude upon [Ollama](https://ollama.com/), [Nomic Embed Text](https://ollama.com/library/nomic-embed-text), [Qwen3](https://ollama.com/library/qwen3), [Streamlit](https://streamlit.io/), [NumPy](https://numpy.org/), [Requests](https://requests.readthedocs.io/), and [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/).
