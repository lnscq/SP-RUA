"""Train effect heads on archived RGB and encoder measurements. No evaluator data is opened."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from continuation.effect import HEADS, N_BODY, N_GEOMETRY, SCALES, encode, predict
from s2b.agent import save
from s2b.experience.practice import load_command
from s2b.experience.resets import TRAIN, index
from s2b.locoman.freeze import checksum
from s2b.model import ROOT
from s2b.onboard.reflect import read

FAMILIES = ("guided", "hold", "transport", "landing", "portable")
ROOT_OUT = ROOT / "results/subgoal/continuation/effect"


def example(item):
    family, r, fold, group = item
    folder = TRAIN / family / f"{r['episode']:06d}" / f"{r['candidate']:04d}"
    cmd = load_command(folder)
    with np.load(folder / "feedback.npz", allow_pickle=False) as stream:
        poses = stream["poses"][0]
    vector = encode(r["features"], poses, cmd, r["params"])
    # Before release, a sustained mismatch resists the commanded closure.
    held = min(
        np.clip((r["signals"][p]["asymmetry"] - 0.00035) / 0.0022, 0, 1) for p in ("lift", "transport")
    )
    obs = r["deposit"]
    visual = obs.get("visual", 0.0) if r["features"]["role"] == "level" else np.nan
    y = np.array([held, obs["error"], obs["tilt"], visual])
    return vector, y, fold, group, r["episode"], r["candidate"], family


def build(cache):
    entries = index()
    group = {i: j for j, (_, g) in enumerate(sorted(entries.items())) for i in g["train"]}
    # One complete start per task in each fold. The number is used for splitting only.
    fold = {i: k for g in entries.values() for k, i in enumerate(g["train"])}
    excluded = {i for g in entries.values() for key in ("dev", "validation") for i in g[key]}
    jobs = []
    source = {}
    for family in FAMILIES:
        path = TRAIN / family / "deposits.json"
        source[family] = checksum(path)
        for r in read(path):
            i = r["episode"]
            if i not in group or i in excluded:
                raise ValueError("non-training record")
            jobs.append((family, r, fold[i], group[i]))
    with ThreadPoolExecutor(12) as workers:
        columns = list(zip(*workers.map(example, jobs), strict=True))
    data = {
        name: np.array(values)
        for name, values in zip(
            ("x", "y", "fold", "group", "episode", "choice", "family"), columns, strict=True
        )
    }
    np.savez_compressed(cache, **data)
    save(
        cache.with_suffix(".json"),
        {
            "source": source,
            "rows": len(jobs),
            "tasks": len(set(data["group"])),
            "starts": len(set(data["episode"])),
            "sha256": checksum(cache),
        },
    )
    print("Training only", data["x"].shape, "heads", np.isfinite(data["y"]).sum(0), flush=True)
    return data


def fit(X, y, *, members, seed=10):
    import torch

    torch.set_num_threads(1)
    mu = X.mean(0)
    sd = np.maximum(X.std(0), 0.002)
    x = torch.as_tensor(np.clip((X - mu) / sd, -4, 4), dtype=torch.float32)
    mask = torch.as_tensor(np.isfinite(y), dtype=torch.float32)
    target = torch.as_tensor(np.nan_to_num(np.clip(y / SCALES, 0.0, 1.0)), dtype=torch.float32)
    params = {"members": np.array(members), "center": mu, "scale": sd}
    for m in range(members):
        torch.manual_seed(seed + m)
        layers = torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], 32),
            torch.nn.Tanh(),
            torch.nn.Dropout(0.13),
            torch.nn.Linear(32, len(HEADS)),
        )
        opt = torch.optim.AdamW(layers.parameters(), lr=0.012, weight_decay=0.05)
        for _ in range(105):
            opt.zero_grad()
            out = layers(x)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out, target, reduction="none")
            error = ((loss * mask).sum(0) / mask.sum(0).clamp_min(1.0)).mean()
            error.backward()
            opt.step()
        layers.eval()
        for key, par in zip(("w", "b", "v", "c"), layers.parameters(), strict=True):
            params[f"{m}_{key}"] = par.detach().numpy().T.copy()
        with torch.no_grad():
            expected = layers(x[:4]).sigmoid().numpy() * SCALES
        current = predict(X[:4], dict(params, members=np.array(m + 1)))[-1]
        np.testing.assert_allclose(current, expected, atol=1e-6)
    return params


def measure(y, preds):
    errors = {}
    for j, target in enumerate(HEADS):
        valid = np.isfinite(y[:, j])
        d = abs(y[valid, j] - preds[valid, j])
        errors[target] = {
            "mae": round(float(d.mean()), 6),
            "rmse": round(float(np.mean(d**2) ** 0.5), 6),
            "n": len(d),
        }
    return errors


def rank_quality(rows, preds):
    """For starts with paired interventions, compare the observed outcome of the top-ranked candidate."""
    y = rows["y"]

    def utility(matrix):
        retain, distance, _tilt, visual = matrix.T
        cue = np.where(np.isfinite(y[:, 3]), visual, np.exp(-distance / 0.09))
        return retain * (0.55 + 0.45 * cue)

    obs = utility(y)
    estimates = utility(preds)
    differences = []
    for name in np.unique(rows["family"]):
        for i in np.unique(rows["episode"]):
            mask = (rows["family"] == name) & (rows["episode"] == i)
            if mask.sum() < 2:
                continue
            values = obs[mask]
            pick = estimates[mask]
            # Equal predictions receive the average utility of the tied group.
            chosen = values[np.isclose(pick, pick.max(), atol=1.0e-5)].mean()
            differences.append([chosen, values.mean(), values.max(), chosen - values.mean()])
    return dict(
        zip(("top", "mean", "oracle", "gain"), np.round(np.mean(differences, 0), 5).tolist(), strict=True),
        sets=len(differences),
    )


def crosscheck(rows, key):
    x = rows["x"]
    y = rows["y"]
    split = rows[key]
    results = {name: np.full_like(y, np.nan) for name in ("constant", "state", "action_only", "combined")}
    selectors = {
        "state": slice(0, N_BODY + N_GEOMETRY),
        "action_only": slice(N_BODY + N_GEOMETRY, None),
        "combined": slice(None),
    }
    for fold in sorted(set(split.tolist())):
        train = split != fold
        if set(rows["episode"][train]) & set(rows["episode"][~train]):
            raise AssertionError("same start on both sides")
        results["constant"][~train] = np.nanmean(y[train], axis=0)
        for name, s in selectors.items():
            model = fit(x[train, s], y[train], members=3)
            results[name][~train] = predict(x[~train, s], model).mean(0)
        print("held out", key, fold, len(split[~train]), flush=True)
    report = {}
    for name, p in results.items():
        if not np.isfinite(p).all():
            raise ValueError("incomplete predictions")
        report[name] = {"errors": measure(y, p), "rank": rank_quality(rows, p)}
        print(
            key,
            name,
            [round(e["mae"], 4) for e in report[name]["errors"].values()],
            report[name]["rank"],
            flush=True,
        )
    np.savez_compressed(ROOT_OUT / f"predictions_{key}.npz", **results)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()
    ROOT_OUT.mkdir(exist_ok=True, parents=True)
    file = ROOT_OUT / "rows.npz"
    if not file.exists() or args.rebuild:
        rows = build(file)
    else:
        cached = read(file.with_suffix(".json"))
        if cached["sha256"] != checksum(file) or any(
            checksum(TRAIN / fam / "deposits.json") != cached["source"][fam] for fam in FAMILIES
        ):
            raise ValueError("cache differs from the measured dataset")
        with np.load(file, allow_pickle=False) as data:
            rows = {k: data[k] for k in data.files}
    report = {"data": read(file.with_suffix(".json"))}
    for key in ("fold", "group"):
        report[key] = crosscheck(rows, key)
    weights = fit(rows["x"], rows["y"], members=7)
    file = ROOT_OUT / "effect.npz"
    np.savez_compressed(file, **weights)
    report.update(
        model=checksum(file), features=len(weights["center"]), members=int(weights["members"].item())
    )
    save(ROOT_OUT / "metrics.json", report)


if __name__ == "__main__":
    main()
