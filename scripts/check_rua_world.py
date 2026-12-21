"""After sealing, check non-robot dynamics against each original MJCF, including unnamed colliders."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from s2b.onboard.reflect import read
from s2b.rua import backend, batch


def environment_indices(m):
    mask = m.body_rootid != m.body("pelvis").id
    return dict(
        body=np.flatnonzero(mask),
        geom=np.flatnonzero(mask[m.geom_bodyid] & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))),
        jnt=np.flatnonzero(mask[m.jnt_bodyid]),
        dof=np.flatnonzero(mask[m.dof_bodyid]),
    )


def compare(ref, changed):
    a, b = environment_indices(ref), environment_indices(changed)
    fields = dict(
        body="mass gravcomp inertia ipos iquat pos quat",
        geom="type size pos quat friction solref solimp condim contype conaffinity margin gap",
        jnt="type axis pos range limited stiffness",
        dof="damping armature frictionloss",
    )
    for group, names in fields.items():
        if len(a[group]) != len(b[group]):
            raise ValueError(f"changed number of {group}")
        if group != "dof":
            name = "joint" if group == "jnt" else group
            source = [getattr(ref, name)(i).name for i in a[group]]
            dest = [getattr(changed, name)(i).name for i in b[group]]
            if source != dest:
                raise ValueError(f"changed {group} order")
        for field in names.split():
            key = f"{group}_{field}"
            np.testing.assert_allclose(
                getattr(ref, key)[a[group]],
                getattr(changed, key)[b[group]],
                atol=1e-8,
                rtol=1e-8,
                err_msg=key,
            )
    d1, d2 = mj.MjData(ref), mj.MjData(changed)
    mj.mj_forward(ref, d1)
    mj.mj_forward(changed, d2)
    for group, key in [("body", "xpos"), ("body", "xmat"), ("geom", "geom_xpos"), ("geom", "geom_xmat")]:
        np.testing.assert_allclose(
            getattr(d1, key)[a[group]], getattr(d2, key)[b[group]], rtol=1e-8, atol=1e-8, err_msg=key
        )
    for attr in (
        "timestep",
        "solver",
        "integrator",
        "cone",
        "gravity",
        "iterations",
        "ls_iterations",
        "impratio",
        "tolerance",
        "ls_tolerance",
        "noslip_iterations",
    ):
        np.testing.assert_array_equal(getattr(ref.opt, attr), getattr(changed.opt, attr), err_msg=attr)
    return dict(bodies=len(a["body"]) - 1, colliders=len(a["geom"]), joints=len(a["jnt"]), dofs=len(a["dof"]))


def inspect(item):
    base, row = item
    scene = read(batch.folder(base, row) / "environment.json")
    if scene != backend.setup(row["task"], row["scene"]):
        raise ValueError("scene definition changed")
    ref = mj.MjModel.from_xml_path(str(backend.xml_path(row["task"], row["scene"])))
    w = backend.world(scene)
    return dict(id=row["id"], **compare(ref, w.m))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=batch.DEFAULT)
    parser.add_argument("--workers", type=int, default=12)
    opt = parser.parse_args()
    batch.sealed(opt.root)
    items = batch.locked(opt.root)
    done = []
    with ProcessPoolExecutor(opt.workers) as pool:
        for row in pool.map(inspect, [(opt.root, r) for r in items]):
            done.append(row)
            if len(done) % 60 == 0:
                print("verified", len(done), flush=True)
    report = dict(
        episodes=len(done),
        all_matched=True,
        totals={k: sum(r[k] for r in done) for k in ("bodies", "colliders", "joints", "dofs")},
        cases=done,
    )
    batch.atomic(opt.root / "world_check.json", report)
    print("complete", report["totals"])


if __name__ == "__main__":
    main()
