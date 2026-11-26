import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from ingest import parse_article
from rag import NO_ANSWER, Chunk, Hit, Index, RagError, ask


class RagRegressionTests(unittest.TestCase):
    def test_corrupt_index_has_recovery_instructions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.npz"
            for content in (b"", b"PK\x03\x04truncated"):
                with self.subTest(content=content):
                    path.write_bytes(content)
                    with self.assertRaisesRegex(RagError, "Rebuild"):
                        Index.load(path)

    def test_article_preserves_commands_in_numbered_steps(self):
        html = """
        <h1 id="title-h1">Commands</h1>
        <div id="article-contents"><div class="markdown-body">
          <ol><li>Run these commands:<pre>git status
git switch main</pre></li></ol>
        </div></div>
        """
        chunk, = parse_article(html, "https://docs.github.com/example")
        self.assertEqual(chunk.text, "1. Run these commands:\ngit status\ngit switch main")

    def test_general_pr_question_receives_cited_excerpts(self):
        chunk = Chunk(
            "Changing the base branch", "Steps", "https://docs.github.com/example#steps",
            "Open the pull request.\n\nChoose the new base branch and click Change base.",
        )
        index = Mock()
        index.search.return_value = [Hit(chunk, 0.7477)]
        model_output = {"message": {"content": json.dumps({"blocks": [2]})}}
        with patch("rag.ollama", return_value=model_output):
            answer = ask("Is it possible to change the base branch of a pull request I opened?", index)
        self.assertEqual(answer.text, "Choose the new base branch and click Change base.")
        self.assertEqual(answer.cited_chunks, (chunk,))

    def test_live_status_and_weak_passages_decline(self):
        index = Mock()
        with patch("rag.ollama") as ollama:
            answer = ask("Is pull request #42 in my repo ready to merge right now?", index)
            self.assertEqual(answer.text, NO_ANSWER)
            index.search.assert_not_called()
            index.search.return_value = [Hit(Chunk("Forks", "Overview", "url", "Fork a repo."), 0.47)]
            self.assertTrue(ask("How long do I bake a pizza?", index).declined)
            ollama.assert_not_called()


if __name__ == "__main__":
    unittest.main()
