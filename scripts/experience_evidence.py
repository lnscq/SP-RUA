"""Extract reproducible, compact practice statistics without looking at official outcomes."""

from collections import Counter

import numpy as np

from s2b.agent import save
from s2b.experience.library import PUBLIC
from s2b.experience.resets import TRAIN, index
from s2b.locoman.freeze import checksum
from s2b.onboard.reflect import read


def summary(name):
    return read(TRAIN / name / "summary.json")


def shared(name):
    s = summary("development/shared/" + name)
    idx = s["chosen"]["candidate"]
    rows = [r for r in s["trials"] if r["candidate"] == idx]
    variants = {}
    for v, label in enumerate(("unmodified_dev", "object_shift", "joint_shift")):
        records = [r for r in rows if r["variation"] == v]
        item = dict(n=len(records), mean_reward=float(np.mean([r["reward"] for r in records])))
        if records and "held" in records[0]:
            item["sustained_proxy"] = sum(r["held"] > 0.8 for r in records)
        variants[label] = item
    out = dict(
        candidate=idx,
        attempts=len(s["trials"]),
        chosen_n=len(rows),
        variation=variants,
        shortlist=[dict(id=r["candidate"], score=r["combined"]) for r in s["options"]],
    )
    if "leave_one_out" in s:
        x = list(s["leave_one_out"].values())
        out["same_winner_after_removing_group"] = dict(n=len(x), same=x.count(idx))
    return out


def evidence():
    split = index()
    source = read(TRAIN / "provenance.json")
    for k, sha in source["sources"].items():
        if checksum(TRAIN / k / "summary.json") != sha:
            raise ValueError("updated candidate metrics")
    assert checksum(TRAIN / "history.json") == source["history"]
    tracking = summary("tracking")
    assert len(tracking) == len(summary("candidate")) == 216
    assert {r["episode"] for r in tracking} == {i for a in split.values() for i in a["train"]}
    rounds = [len(r["history"]) - 1 for r in tracking]
    assert min(rounds) == max(rounds) == 5
    tracks = {}
    for field in ("palm_m", "wrist_m", "angle_rad", "foot_m", "pelvis_m"):
        start = np.array([r["history"][0][field] for r in tracking])
        best = np.array([r["history"][r["best"]][field] for r in tracking])
        tracks[field] = dict(
            start_median=float(np.median(start)),
            selected_median=float(np.median(best)),
            lower=int(np.sum(best < start)),
            higher=int(np.sum(best > start)),
        )
    seq = summary("sequence")
    chosen = seq["chosen"]["candidate"]
    entries = [r for r in seq["trials"] if r["candidate"] == chosen]
    tasks = {i: k for k, m in split.items() for v in m.values() for i in v}
    retry = summary("retry")
    return dict(
        scope="Development metrics only. Repeated observations are not independent task successes.",
        records=sum(source["counts"].values()),
        record_types=source["counts"],
        pilot_count=len(read(TRAIN / "pilot/audit.json")),
        tasks=len(split),
        resets={k: sum(len(m[k]) for m in split.values()) for k in ("train", "dev", "validation")},
        tracking=dict(
            demonstrations=len(tracking),
            runs=sum(rounds),
            medians=tracks,
            best_round=Counter(r["best"] for r in tracking),
            replay_max_abs=max(r["max_feedback_deviation"] for r in summary("candidate")),
        ),
        shared={k: shared(k) for k in ("hand", "low_view", "brace", "step")},
        sequence=dict(
            attempts=len(seq["trials"]),
            conditions=len(entries),
            instructions=len({tasks[r["episode"]] for r in entries}),
            chosen=chosen,
            options=seq["options"],
        ),
        retry=dict(
            attempts=len(retry["trials"]),
            unique_conditions=len({(r["episode"], r["variation"]) for r in retry["trials"]}),
            triggered=sum(r["retried"] for r in retry["trials"]),
            restored=sum(r["recovered"] for r in retry["trials"]),
            unique_triggered=len({(r["episode"], r["variation"]) for r in retry["trials"] if r["retried"]}),
        ),
        vlm_reflection={k: v["动作"] for k, v in summary("reflection").items()},
    )


if __name__ == "__main__":
    result = evidence()
    save(PUBLIC / "evidence.json", result)
    print(result["retry"], result["tracking"]["medians"]["palm_m"], result["sequence"]["instructions"])
