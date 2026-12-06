import threading
import unittest

from sportsfinder.api.scheduler import Refresher


class RefresherTest(unittest.TestCase):
    def test_run_once_crawls_then_updates_even_after_partial_crawl(self):
        calls = []
        refresher = Refresher(60, crawl=lambda: calls.append("crawl") or "exit code 1",
                              update=lambda: calls.append("update") or "ok")
        self.assertTrue(refresher.run_once())
        self.assertEqual(calls, ["crawl", "update"])
        status = refresher.status()
        self.assertEqual((status["crawl"], status["update"], status["running"]), ("exit code 1", "ok", False))
        self.assertIsNotNone(status["last_finished"])

    def test_overlapping_runs_are_refused(self):
        entered, release = threading.Event(), threading.Event()

        def slow_crawl():
            entered.set()
            release.wait(5)
            return "ok"

        refresher = Refresher(60, crawl=slow_crawl, update=lambda: "ok")
        first = threading.Thread(target=refresher.run_once)
        first.start()
        entered.wait(5)
        self.assertTrue(refresher.status()["running"])
        self.assertFalse(refresher.run_once())  # second run while the first is going
        release.set()
        first.join(5)
        self.assertTrue(refresher.run_once())

    def test_loop_runs_on_interval_and_stops(self):
        done = threading.Event()
        refresher = Refresher(0.001, crawl=lambda: "ok", update=lambda: done.set() or "ok")  # 0.06 s
        refresher.start()
        self.assertTrue(done.wait(5))
        refresher.stop()

    def test_env_zero_disables(self):
        from unittest.mock import patch

        with patch("sportsfinder.api.scheduler.load_dotenv"), patch.dict("os.environ", {"REFRESH_MINUTES": "0"}):
            self.assertIsNone(Refresher.from_env())
        with patch("sportsfinder.api.scheduler.load_dotenv"), patch.dict("os.environ", {"REFRESH_MINUTES": "15"}):
            self.assertEqual(Refresher.from_env().interval, 900)


if __name__ == "__main__":
    unittest.main()
