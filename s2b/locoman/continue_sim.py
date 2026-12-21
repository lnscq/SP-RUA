"""Inspect what happens after an early success without changing the benchmark's result."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from s2b.agent import save
from s2b.model import World, DT
from .audit import resolve, integrate
from .episode import Driver, jsonable, FOCUS
from .live import DATA, sha
from .motion import compile_phases


def continue_one(job):
    folder, seconds = job
    sub = resolve(folder)
    spec = json.loads((sub / "plan.json").read_text())
    result = json.loads((sub / "result.json").read_text())
    if result["status"] != "success" or result["persistent"]:
        raise ValueError("expected a nonpersistent success")
    task = folder.name
    w = World(spec["scene"])
    if "physics" in spec:
        assert spec["physics"] == integrate(w, spec["physics"]["mode"])
    cmd = compile_phases(w, spec["program"]["phases"])
    n0 = result["control_steps"]
    steps = min(round(result["seconds"] / DT), max(n0 + round(seconds / DT), len(cmd.ref) - 1))
    diff = steps + 1 - len(cmd.ref)
    if diff > 0:
        for k in ("ref", "fingers", "hold"):
            a = getattr(cmd, k)
            setattr(cmd, k, np.concatenate((a, np.repeat(a[-1:], diff, axis=0))))
    driver = Driver(w)
    log, diagnostic = driver.run(cmd, formal=False, until=steps * DT)
    assert len(log["qpos"]) == steps + 1
    with np.load(sub / "rollout.npz") as src:
        for k in ("qpos", "qvel", "actual", "ref", "ctrl", "palm", "fingers", "shaft", "time", "focus"):
            np.testing.assert_array_equal(src[k], log[k][: len(src[k])])
    d, m = driver.d, driver.m
    info = dict(
        official_success_s=result["sim_seconds"],
        extended_to_s=steps * DT,
        rollout_sha256=sha(sub / "rollout.npz"),
        identical_prefix=True,
        fell=diagnostic["metrics"]["fall_seen"],
        final_positions_m=log["focus"][-1],
    )
    if task == "drawer":
        obj = m.geom(FOCUS[task][1]).id
        supports = {
            m.geom(int(b if int(a) == obj else a)).name for a, b in d.contact.geom if obj in (a, b)
        }
        info.update(
            can_contacts=sorted(supports),
            can_on_drawer_floor="drawer_upper_bottom_collision" in supports,
            final_drawer_m=diagnostic["metrics"]["end_drawer_m"],
            can_max_speed_last_second_m_s=np.linalg.norm(
                np.diff(log["focus"][-51:, 1], axis=0), axis=-1
            ).max()
            / DT,
        )
    if task == "lid":
        info.update(hinge_rad=diagnostic["metrics"]["hinge_end_rad"])
    if task == "kick":
        radius = float(m.geom(FOCUS[task][0]).size[0])
        clearance = log["focus"][:, 0, 0] - log["focus"][:, 1, 0] - radius
        info.update(
            ball_radius_m=radius,
            whole_ball_clearance_at_end_m=clearance[-1],
            whole_ball_clearance_peak_m=clearance.max(),
        )
    save(sub / "follow_through.json", jsonable(info))
    np.savez_compressed(
        sub / "follow_through.npz",
        **{k: v for k, v in log.items() if k in ("qpos", "actual", "ref", "time", "focus", "ctrl")},
    )
    return jsonable(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DATA / "calibration")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument(
        "--tasks", nargs="+", choices=("lid", "kick", "drawer"), default=["lid", "kick", "drawer"]
    )
    a = p.parse_args()
    with ProcessPoolExecutor(len(a.tasks)) as pool:
        rows = dict(zip(a.tasks, pool.map(continue_one, [(a.folder / k, a.seconds) for k in a.tasks])))
    print(json.dumps(rows, indent=2))
