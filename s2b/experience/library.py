"""Export shared, sensor-selected parameters. Training histories are kept outside the policy bank."""

from collections import Counter

from s2b.agent import save
from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.onboard.reflect import read

from .resets import DATA2, TRAIN

PUBLIC = ROOT / "experience"


def export():
    summaries = {}

    def source(name):
        path = TRAIN / name / "summary.json"
        summaries[name] = checksum(path)
        return read(path)

    entries = {}

    def put(op, chosen):
        entries[op] = dict(candidate=chosen["candidate"], params=chosen["params"])

    for op, name in [("pinch", "hand"), ("low", "low_view"), ("wide", "brace"), ("cross", "step")]:
        put(op, source("development/shared/" + name)["chosen"])
    entries["covered"] = dict(entries["pinch"])
    for op, item in source("development/priors")["mechanisms"].items():
        put(op, item["chosen"])
    put("sequence", source("sequence")["chosen"])
    pedal = [r for r in source("pedal") if r["candidate"] == 0]
    assert pedal and all(r["params"] == pedal[0]["params"] for r in pedal)
    put("tread", pedal[0])
    lessons = read(PUBLIC / "lessons.json")
    assert len(lessons) == len({r["id"] for r in lessons})
    for op in ("relative", "demonstration"):
        entries[op] = {}
    for op, entry in entries.items():
        entry["lessons"] = [r["id"] for r in lessons if op in r["operations"]]
        assert entry["lessons"]
    bank = TRAIN / "bank"
    assert len(read(bank / "tracks.json")["skills"]) == len(read(bank / "bank.json")["skills"]) == 216
    save(PUBLIC / "options.json", entries)
    save(bank / "options.json", entries)
    save(bank / "lessons.json", lessons)
    history = []
    for item in sorted(TRAIN.rglob("experience.json")):
        rel = item.relative_to(TRAIN)
        if rel.parts[0] == "pilot":
            continue
        if not (item.parent / "archive.npz").exists():
            raise ValueError(str(item))
        history.append(dict(path=rel.parent.as_posix(), sha256=checksum(item)))
    by_type = Counter(r["path"].split("/")[0] for r in history)
    save(TRAIN / "history.json", history)
    save(
        TRAIN / "provenance.json",
        dict(
            sources=summaries,
            split=checksum(DATA2 / "split.json"),
            history=checksum(TRAIN / "history.json"),
            counts=dict(by_type),
            lessons=checksum(bank / "lessons.json"),
            options=checksum(bank / "options.json"),
            selection="sensor proxies on train and development only",
        ),
    )
    print(len(history), by_type)
    print({op: entry.get("candidate") for op, entry in entries.items()})


if __name__ == "__main__":
    export()
