# Evaluation results

Full run on November 26, 2026, with Nomic Embed Text and Qwen3 1.7B. The index contained 82 passages from 16 GitHub Docs articles and was built at 12:27 UTC. The minimum cosine similarity was 0.72.

To reproduce, build the index with `python ingest.py`, then run `python evaluate.py`. The runner writes the selected excerpts, full cited passages, retrieval ranks, and timings to `.data/evaluation.json`. GitHub Docs can change between index builds.

For answerable questions, a manual pass requires the excerpts to cover the key facts or steps in the expected answer. Additional source text is recorded in the notes when it affects usability. The expected-source column tracks the fixture’s specific source and may miss a different valid source. For out-of-scope questions, a pass requires a decline. Every displayed answer block was checked against the text of its cited passages.

| Case | Expected source rank | Expected source cited | Manual result | Notes |
| --- | ---: | --- | --- | --- |
| `web-sync` | 1 | Yes | Pass | Includes the three web steps. |
| `cli-sync` | 1 | Yes | Pass | Shows the sync command and arguments. Adds unrelated fork setup. |
| `upstream-remote` | 2 | No | Pass | A different GitHub Docs section shows adding and verifying the remote. |
| `fork-pr` | 1 | Yes | Incomplete | Omits the explicit step for selecting the upstream base branch. |
| `draft` | 1 | Yes | Pass | States the draft restriction and how to mark the PR ready for review. |
| `fork-vs-branch` | 1 | Yes | Pass | Explains the repository and branch distinction. |
| `maintainer-edits` | 1 | Yes | Incomplete | Omits the **Allow edits from maintainers** control. |
| `change-base` | 2 | Yes | Incomplete | Shows how to choose the base branch and omits the final confirmation. |
| `review-types` | 5 | Yes | Pass | The overview covers commenting, approving, and requesting changes. |
| `request-review` | 1 | Yes | Pass | Shows how to choose the team. Adds unrelated PR creation instructions. |
| `conflict` | 1 | Yes | Pass | Explains why competing changes block the merge. |
| `web-conflict` | 1 | Yes | Pass | Identifies competing line changes as suitable for the web editor. |
| `squash` | 1 | Yes | Pass | Explains how individual commits become one commit on the base branch. |
| `close` | 1 | Yes | Pass | Identifies the close control below the comment box. |
| `suggestion` | 2 | Yes | Pass | Includes the suggestion workflow. Adds unrelated reviewer instructions. |
| `live-pr` | — | — | Pass | Declined. |
| `live-review` | — | — | Pass | Declined. |
| `actions` | — | — | Pass | Declined. |
| `pizza` | — | — | Pass | Declined. |
| `billing` | — | — | Pass | Declined. |

**Summary**

- Expected source in top five for 15 of 15 answerable cases.
- Expected source cited for 14 of 15 answerable cases.
- Complete answer in 12 of 15 answerable cases.
- Correct decline in 5 of 5 out-of-scope cases.
- Median latency of 14.9 seconds across all cases.

This is a small development set used to tune the similarity cutoff. The remaining answer misses occurred with the expected source already in the top five. The model selected passages containing related material and skipped necessary steps.
