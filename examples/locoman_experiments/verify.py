"""Check the published aggregates against the episode tables, using only Python."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O")


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows):
    d = {(r["task"], r["scene"]): r for r in rows}
    assert len(d) == len(rows), "Duplicate task/scene"
    return d


def paired(a, b, keys):
    return Counter((int(a[k]["success"]), int(b[k]["success"])) for k in keys)


def check_ablation():
    rows = read("ablation/episodes.csv")
    assert len(rows) == 3480
    arms = {a: index([r for r in rows if r["group"] == a])
            for a in ("full", "once", "memory", "stance", "object")}
    base = arms["full"]
    arms["object_ref"] = {k: base[k] for k in arms["object"]}
    for r in read("ablation/pairs.csv"):
        arm, group = arms[r["arm"]], r["category"]
        keys = [k for k in arm if group == "All" or k[0].split("-")[0] == group]
        counts = paired(base, arm, keys)
        assert (len(keys), counts[0, 1] + counts[1, 1], counts[0, 1], counts[1, 0]) == tuple(
            int(r[c]) for c in ("n", "successes", "gained", "lost")), r
    print("ablation", {a: sum(int(r["success"]) for r in d.values()) for a, d in arms.items()})


def check_online(folder, per_task):
    rows = read(folder + "/episodes.csv")
    assert len(rows) == 3 * 36 * per_task
    stages = defaultdict(list)
    for s in read(folder + "/stages.csv"):
        stages[s["arm"], s["id"]].append(int(s["completed"]))
    arms = {}
    for a in ("opening", "gate", "online"):
        d = arms[a] = index([r for r in rows if r["arm"] == a])
        assert Counter(t for t, _ in d) == dict.fromkeys({t for t, _ in d}, per_task)
        assert len(d) == 36 * per_task and d.keys() == arms["opening"].keys()
        for k, r in d.items():
            assert r["xml_sha256"] == arms["opening"][k]["xml_sha256"]
            if r["category"] == "Long":
                steps = stages.pop((a, r["id"]))
                assert len(steps) == int(r["total_steps"]) and sum(steps) == int(r["completed_steps"])
                assert abs(sum(steps) / len(steps) - float(r["progress"])) < 1e-5
    assert not stages
    for a in ("opening", "gate"):
        for r in read(folder + "/vs_" + a + ".csv"):
            if r["group"] != "All":
                continue
            c = paired(arms[a], arms["online"], arms[a])
            assert (c[1, 1]+c[1, 0], c[1, 1]+c[0, 1], c[0, 1], c[1, 0]) == tuple(
                int(r[k]) for k in ("base", "new", "rescued", "lost")), r
    if folder == "online":
        for row in read("online/groups.csv") + read("online/tasks.csv"):
            g = row["group"]
            for a, d in arms.items():
                subset = [r for r in d.values() if g in ("All", r["category"], r["task"])
                          or (g == "Five" and r["category"] != "Long")]
                assert len(subset) == int(row["n"])
                assert sum(int(r["success"]) for r in subset) == int(row[a])
                if g == "Long":
                    mean = 100 * sum(float(r["progress"]) for r in subset) / len(subset)
                    assert abs(mean - float(row[a + "_progress"])) < 0.001
    print(folder, {a: sum(int(r["success"]) for r in d.values()) for a, d in arms.items()})


def check_other():
    models = index(read("models_10/comparison.csv"))
    audit = json.loads((ROOT / "models_10/analysis/verification.json").read_text())
    assert len(models) == audit["checked_pairs"] == 360
    labels = {(True, True): "both_pass", (False, False): "both_fail",
              (True, False): "qwen_only", (False, True): "astra_only"}
    assert Counter(labels[r["qwen"] == "success", r["astra"] == "success"]
                   for r in models.values()) == audit["pairs"]
    pulses = read("development/pulse/pairs.csv")
    for direction, expected in [("neutral", (40, 53)), ("left", (33, 38)), ("right", (31, 36)),
                                ("selector", (64, 69))]:
        rows = (read("development/selector/pairs.csv") if direction == "selector"
                else [r for r in pulses if r["direction"] == direction])
        assert len(index(rows)) == (108 if direction == "selector" else 90)
        assert tuple(sum(int(r[k]) for r in rows) for k in ("old", "new")) == expected
    assert len(read("practice/recordings.csv")) == 46
    assert len(read("literature/paper121.csv")) == 121 and len(read("literature/matches.csv")) == 5
    print("models, development comparisons and inventories OK")


if __name__ == "__main__":
    check_ablation()
    check_online("online", 20)
    check_online("development/dev", 3)
    check_online("development/validation", 3)
    check_other()
