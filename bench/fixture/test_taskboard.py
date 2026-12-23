import unittest
from datetime import date

import taskboard as tb


class TestAddTask(unittest.TestCase):
    def test_defaults_and_id(self):
        tasks = []
        t = tb.add_task(tasks, "write tests")
        self.assertEqual(t["id"], 1)
        self.assertEqual(t["priority"], "normal")
        self.assertIsNone(t["due"])
        self.assertFalse(t["done"])

    def test_ids_do_not_repeat_after_removal(self):
        tasks = []
        a = tb.add_task(tasks, "a")
        b = tb.add_task(tasks, "b")
        self.assertTrue(tb.remove_task(tasks, a["id"]))
        c = tb.add_task(tasks, "c")
        self.assertNotIn(c["id"], (a["id"], b["id"]))
        self.assertGreater(c["id"], 2)

    def test_rejects_bad_priority_and_empty_title(self):
        tasks = []
        with self.assertRaises(ValueError):
            tb.add_task(tasks, "x", priority="urgent")
        with self.assertRaises(ValueError):
            tb.add_task(tasks, "   ")
        self.assertEqual(tasks, [])


class TestCompleteAndRemove(unittest.TestCase):
    def test_complete_missing_is_false(self):
        tasks = []
        self.assertFalse(tb.complete_task(tasks, 42))

    def test_complete_sets_done(self):
        tasks = []
        t = tb.add_task(tasks, "x")
        self.assertTrue(tb.complete_task(tasks, t["id"]))
        self.assertTrue(t["done"])

    def test_remove_missing_is_false(self):
        self.assertFalse(tb.remove_task([], 7))


class TestOverdue(unittest.TestCase):
    def test_only_strictly_before_today_and_open(self):
        today = date(2026, 12, 23)
        tasks = []
        tb.add_task(tasks, "yesterday", due=date(2026, 12, 22))
        tb.add_task(tasks, "today", due=today)
        done = tb.add_task(tasks, "done overdue", due=date(2026, 12, 1))
        done["done"] = True
        tb.add_task(tasks, "no due")
        overdue = tb.overdue_tasks(tasks, today=today)
        self.assertEqual([t["title"] for t in overdue], ["yesterday"])


class TestSummary(unittest.TestCase):
    def test_counts(self):
        tasks = []
        tb.add_task(tasks, "a", priority="high")
        tb.add_task(tasks, "b", priority="low")
        d = tb.add_task(tasks, "c")
        tb.complete_task(tasks, d["id"])
        s = tb.summary(tasks)
        self.assertEqual(s["total"], 3)
        self.assertEqual(s["done"], 1)
        self.assertEqual(s["open"], 2)
        self.assertEqual(s["by_priority"], {"low": 1, "normal": 1, "high": 1})

    def test_next_due_skips_done_and_missing_due_last(self):
        tasks = []
        tb.add_task(tasks, "no due")
        tb.add_task(tasks, "later", due=date(2026, 12, 30))
        tb.add_task(tasks, "soon", due=date(2026, 12, 25))
        done = tb.add_task(tasks, "earliest but done", due=date(2026, 12, 24))
        tb.complete_task(tasks, done["id"])
        self.assertEqual(tb.summary(tasks)["next_due"], "soon")

    def test_next_due_none_when_nothing_open(self):
        tasks = []
        t = tb.add_task(tasks, "only", due=date(2026, 12, 25))
        tb.complete_task(tasks, t["id"])
        self.assertIsNone(tb.summary(tasks)["next_due"])


if __name__ == "__main__":
    unittest.main()
