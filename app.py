"""Streamlit entry point for GitHub Contributor Helpdesk."""

import re
from html import escape
from itertools import groupby
from pathlib import Path

import streamlit as st

from rag import INDEX_PATH, MAX_QUESTION_LENGTH, Answer, Index, RagError, ask

EXAMPLES = (
    ("Sync a fork with the CLI", "What GitHub CLI command updates my fork with upstream changes?"),
    ("Change a base branch", "I opened a pull request against the wrong target branch. How do I switch its base branch?"),
    ("Resolve a merge conflict", "What kind of merge conflict can I fix directly in GitHub's conflict editor?"),
)
NUMBERED_STEP = re.compile(r"(?P<number>[0-9]{1,3})\.\s+(?P<text>.+)", re.DOTALL)
COMMAND_LINE = re.compile(
    r"^\s*(?:\$\s+|>\s+|gh\s+(?:repo|pr)\s+|"
    r"git\s+(?:branch|checkout|clone|fetch|merge|pull|push|rebase|remote|status|switch)\b)"
)


@st.cache_resource(show_spinner=False, max_entries=1)
def load_index(modified_ns: int) -> Index:
    return Index.load()


def select_example(question: str) -> None:
    st.session_state.question = question


def format_excerpt_lines(text: str) -> str:
    parts = []
    for is_command, lines in groupby(text.splitlines(), key=lambda line: bool(COMMAND_LINE.match(line))):
        if is_command:
            command = escape("\n".join(lines))
            parts.append(f"<pre><code>{command}</code></pre>")
        else:
            prose = "<br>".join(escape(line) for line in lines)
            parts.append(f"<p>{prose}</p>")
    return "".join(parts)


def format_excerpts(text: str) -> str:
    blocks = [block for block in text.split("\n\n") if block.strip()]
    parts = []
    for is_numbered, block_group in groupby(blocks, key=lambda block: bool(NUMBERED_STEP.fullmatch(block))):
        if is_numbered:
            parts.append("<ol>")
            for block in block_group:
                step = NUMBERED_STEP.fullmatch(block)
                parts.append(f'<li value="{step["number"]}">{format_excerpt_lines(step["text"])}</li>')
            parts.append("</ol>")
        else:
            parts.extend(format_excerpt_lines(block) for block in block_group)
    return "".join(parts)


def render_answer(question: str, answer: Answer) -> str:
    header = (
        '<header class="answer-header"><h2 id="answer-heading">Answer</h2>'
        f'<p class="answer-question">{escape(question)}</p></header>'
    )
    if answer.declined:
        body = f'<p class="answer-decline" role="status">{escape(answer.text)}</p>'
        return f'<section class="answer-panel" aria-labelledby="answer-heading">{header}{body}</section>'

    links = []
    seen = set()
    for chunk in answer.cited_chunks:
        if chunk.url in seen:
            continue
        seen.add(chunk.url)
        section = chunk.section != "Overview"
        title = chunk.section if section else chunk.title
        article = (
            f'<span class="answer-source-article">{escape(chunk.title)}</span>'
            if section else ""
        )
        links.append(
            f'<li><a href="{escape(chunk.url)}" target="_blank" rel="noopener noreferrer">'
            f'<span class="answer-source-title">{escape(title)}</span>{article}</a></li>'
        )

    return (
        '<section class="answer-panel" aria-labelledby="answer-heading">'
        f'{header}<div class="answer-main">'
        '<p class="answer-note">Selected excerpts from GitHub Docs</p>'
        f'<div class="answer-prose">{format_excerpts(answer.text)}</div></div>'
        '<section class="answer-sources" aria-labelledby="answer-sources-heading">'
        '<h3 id="answer-sources-heading">Sources</h3>'
        f'<ul>{"".join(links)}</ul></section></section>'
    )


st.set_page_config(page_title="GitHub Contributor Helpdesk", layout="centered")
st.html(Path(__file__).with_name("styles.css"))
st.title("GitHub Contributor Helpdesk")
st.html('<p class="helpdesk-intro">Ask about forks, pull requests, or code reviews. '
        'Get a short answer with links to the relevant GitHub Docs sections.</p>')

if not INDEX_PATH.exists():
    st.info("Build the search index with `python ingest.py`, then reload this page.")
    st.stop()

with st.form("question_form", border=False):
    question = st.text_area(
        "Your question",
        key="question",
        placeholder="How do I update my fork from the upstream repository?",
        max_chars=MAX_QUESTION_LENGTH,
        height=100,
    )
    submitted = st.form_submit_button("Ask the docs", type="primary")

with st.container(key="helpdesk_examples"):
    st.caption("Try an example")
    for column, (label, example) in zip(st.columns(3), EXAMPLES):
        column.button(label, on_click=select_example, args=(example,))

if submitted:
    st.session_state.pop("result", None)
    if not question.strip():
        st.warning("Enter a question or choose an example above.")
    else:
        try:
            with st.spinner("Searching GitHub Docs and writing an answer…"):
                index = load_index(INDEX_PATH.stat().st_mtime_ns)
                st.session_state.result = (question.strip(), ask(question, index))
        except RagError as error:
            st.error(str(error))
        except FileNotFoundError:
            st.error("The index is missing. Run `python ingest.py` first.")

if "result" in st.session_state:
    asked_question, answer = st.session_state.result
    st.html(render_answer(asked_question, answer))

    if answer.hits:
        with st.expander("Inspect retrieved passages"):
            st.caption(
                f"Retrieval {answer.retrieval_ms / 1000:.2f} s · "
                f"Generation {answer.generation_ms / 1000:.2f} s"
            )
            for position, hit in enumerate(answer.hits, start=1):
                chunk = hit.chunk
                st.markdown(f"**{position}. [{chunk.section}]({chunk.url})**")
                status = " · Cited" if position in answer.citations else ""
                st.caption(f"{chunk.title} · Cosine similarity {hit.score:.3f}{status}")
                st.html(f'<div class="excerpt">{escape(chunk.text)}</div>')
                if position < len(answer.hits):
                    st.divider()

st.divider()
st.caption("Independent portfolio project. Documentation by GitHub, licensed CC BY 4.0.")
