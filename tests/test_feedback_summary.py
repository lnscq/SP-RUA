"""Check the published tables without loading robot assets, policies, or the simulator."""

import csv
import unittest
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RUN = EXAMPLES / "rua_feedback"
BASE = EXAMPLES / "rua_live"


def table(folder, name, key):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    records = {row[key]: row for row in rows}
    if len(records) != len(rows):
        raise ValueError(f"duplicate {key} in {name}")
    return records


class PublishedResults(unittest.TestCase):
    def test_pass_at_one(self):
        tasks = table(RUN, "tasks.csv", "task")
        prior = table(BASE, "tasks.csv", "task")
        categories = table(RUN, "categories.csv", "category")
        self.assertEqual(len(categories), 6)
        self.assertEqual(set(tasks), set(prior))
        self.assertEqual(set(tasks), {f"{c}/task{i}" for c in categories for i in range(1, 7)})
        for task, row in tasks.items():
            wins, old = int(row["successes"]), int(prior[task]["successes"])
            self.assertEqual(int(row["valid_trials"]), 20)
            self.assertEqual(int(row["infrastructure_errors"]), 0)
            self.assertEqual(wins + int(row["failures"]), 20)
            self.assertAlmostEqual(float(row["success_rate"]), wins / 20)
            self.assertEqual(int(row["prior_successes"]), old)
            self.assertEqual(int(row["both_success"]) + int(row["gained"]), wins)
            self.assertEqual(int(row["both_success"]) + int(row["lost"]), old)
        for group, row in categories.items():
            subset = [t for name, t in tasks.items() if name.startswith(group + "/")]
            for field in ("valid_trials", "successes", "prior_successes", "gained", "lost"):
                self.assertEqual(int(row[field]), sum(int(t[field]) for t in subset))
            self.assertAlmostEqual(float(row["success_rate"]), int(row["successes"]) / 120)
        counts = [
            sum(int(t[k]) for t in tasks.values())
            for k in ("successes", "prior_successes", "gained", "lost")
        ]
        self.assertEqual(counts, [388, 381, 16, 9])
        self.assertIn(
            f"{counts[0] / 720:.2%} ({counts[0]}/720 valid trials)", (RUN / "metrics.txt").read_text()
        )

    def test_ordered_progress(self):
        tasks = table(RUN, "tasks.csv", "task")
        long = table(RUN, "long_horizon.csv", "task")
        self.assertEqual(set(long), {t for t in tasks if t.startswith("Long-Horizon-Execution/")})
        total = earned = partial = full = 0
        fractions = []
        for task, row in long.items():
            n = int(row["max_score"])
            dist = [int(row[f"exactly_{i}"]) for i in range(n + 1)]
            self.assertEqual(sum(dist), 20)
            self.assertEqual(dist[-1], int(tasks[task]["successes"]))
            self.assertEqual(sum(dist[1:-1]), int(row["partial"]))
            points = sum(i * count for i, count in enumerate(dist))
            self.assertEqual(points, int(row["earned_steps"]))
            self.assertAlmostEqual(points / (20 * n), float(row["mean_completion"]))
            fractions.append(points / n)
            full += dist[-1]
            partial += sum(dist[1:-1])
            earned += points
            total += n * 20
        self.assertEqual((full, partial, earned, total), (20, 8, 48, 280))
        self.assertEqual(f"{sum(fractions) / 120:.2%}", "18.89%")
        self.assertEqual(f"{earned / total:.2%}", "17.14%")


if __name__ == "__main__":
    unittest.main(verbosity=2)
