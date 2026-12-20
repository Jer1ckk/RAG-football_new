import unittest
from datetime import datetime
from unittest.mock import patch

from sportsfinder.rag import providers
from sportsfinder.rag.answer import Source, answer_question, build_prompt, clean_citations
from sportsfinder.rag.providers import LLMError, OllamaLLM, llm_from_env

SOURCES = [
    Source(1, 10, "Salah injured", "GOAL", datetime(2026, 4, 25), "https://a/10", "Salah hurt his hamstring."),
    Source(2, 11, "Salah back", "SoccerNews", datetime(2026, 5, 2), "https://a/11", "Salah returned to training."),
]


class FakeLLM:
    name = "fake/model"

    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.messages = reply, error, None

    def complete(self, messages):
        self.messages = messages
        if self.error:
            raise LLMError(self.error)
        return self.reply


class AnswerTest(unittest.TestCase):
    def test_prompt_contains_numbered_dated_passages(self):
        from datetime import date

        system, user = build_prompt("Is Salah injured?", SOURCES, today=date(2026, 12, 6))
        self.assertIn("ONLY the numbered news passages", system.content)
        self.assertIn("Today is 6 December 2026.", system.content)
        self.assertIn("[1] Salah injured (GOAL, 25 April 2026)\nSalah hurt his hamstring.", user.content)
        self.assertTrue(user.content.endswith("Question (asked on 6 December 2026; give dates for anything that can change): Is Salah injured?"))

    def test_citations_kept_and_invalid_dropped(self):
        text, cited = clean_citations("He was hurt [1] but is back [2, 7]. Rumour [9].", {1, 2})
        self.assertEqual(text, "He was hurt [1] but is back [2]. Rumour.")
        self.assertEqual(cited, [1, 2])

    def test_answer(self):
        llm = FakeLLM("Salah was injured [1] and has returned [2].")
        answer = answer_question("Is Salah fit?", SOURCES, llm)
        self.assertEqual(answer.cited, [1, 2])
        self.assertEqual(answer.model, "fake/model")
        self.assertIsNone(answer.error)

    def test_llm_failure_keeps_sources(self):
        answer = answer_question("Is Salah fit?", SOURCES, FakeLLM(error="could not reach ollama"))
        self.assertIsNone(answer.text)
        self.assertEqual(len(answer.sources), 2)
        self.assertIn("could not reach", answer.error)

    def test_no_sources_skips_llm(self):
        llm = FakeLLM("should not be called")
        self.assertIn("do not answer", answer_question("?", [], llm).text)
        self.assertIsNone(llm.messages)


class StalenessTest(unittest.TestCase):
    def test_note_only_when_newest_cited_article_is_old(self):
        from datetime import date

        from sportsfinder.rag.answer import staleness_note

        note = staleness_note(SOURCES, [1, 2], today=date(2026, 12, 6))
        self.assertEqual(note, "The newest article this answer uses is from 2 May 2026 (7 months ago). It may be out of date.")
        self.assertIsNone(staleness_note(SOURCES, [2], today=date(2026, 5, 6)))  # 4 days old
        self.assertIsNone(staleness_note(SOURCES, [], today=date(2026, 12, 6)))  # nothing cited (refusal)


class ProviderTest(unittest.TestCase):
    def test_env_selection(self):
        with patch.object(providers, "load_dotenv"), patch.dict("os.environ", {}, clear=True):
            llm = llm_from_env()
            self.assertEqual((llm.name, llm.url), ("ollama/qwen3:8b", "http://localhost:11434"))
        with patch.object(providers, "load_dotenv"), patch.dict("os.environ", {"LLM_MODEL": "gemma3:4b"}, clear=True):
            self.assertEqual(llm_from_env().name, "ollama/gemma3:4b")
        with patch.object(providers, "load_dotenv"), patch.dict("os.environ", {"OLLAMA_URL": "http://ollama.invalid/"}, clear=True):
            self.assertEqual(llm_from_env().url, "http://ollama.invalid")

    def test_ollama_strips_thinking_and_sends_think_false(self):
        reply = {"message": {"content": "<think>hmm</think>\nSalah is out [1]."}}
        with patch.object(providers, "_post", return_value=reply) as post:
            text = OllamaLLM("qwen3:8b").complete([providers.Message("user", "q")])
        self.assertEqual(text, "Salah is out [1].")
        self.assertFalse(post.call_args.args[1]["think"])
        self.assertGreaterEqual(post.call_args.args[1]["options"]["num_ctx"], 8192)

    def test_thinking_without_opening_tag_is_removed(self):
        self.assertEqual(providers.THINK_BLOCK.sub("", "Let me see.\n</think>\n\nSalah is out [1].").strip(), "Salah is out [1].")
        self.assertEqual(providers.THINK_BLOCK.sub("", "Salah is out [1]."), "Salah is out [1].")

    def test_unreachable_server(self):
        with self.assertRaisesRegex(LLMError, "could not reach"):
            OllamaLLM("x", "http://127.0.0.1:9").complete([providers.Message("user", "q")])
        with self.assertRaisesRegex(LLMError, "could not reach"):
            list(OllamaLLM("x", "http://127.0.0.1:9").stream([providers.Message("user", "q")]))


if __name__ == "__main__":
    unittest.main()
