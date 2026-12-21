"""Consolidate and retrieve a small action memory. No task names, poses or images in the library."""

import hashlib
import json
from copy import deepcopy

import numpy as np

from .repertoire import alternatives
from .skills import PARAMS, layout, settings

VERSION = "relative-skills-v1"


def sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def shortlist(history, limit=8):
    """Always include the measured default. Cover distinct strong regions of residual space."""
    selected = {}
    for key, samples in sorted(history.items()):
        first = [s for s in samples if s["trial"].startswith("first/")]
        eligible = [s for s in samples if s["reward"] >= 0.8 and s not in first]
        chosen = first.copy()
        while eligible and len(chosen) < limit + len(first):

            def rank(s):
                distance = min(
                    (
                        np.sqrt(np.mean([(v - o["weights"][k]) ** 2 for k, v in s["weights"].items()]))
                        for o in chosen
                        if o not in first
                    ),
                    default=0.0,
                )
                return s["reward"] + 0.23 * min(0.6, distance)

            pick = max(eligible, key=rank)
            chosen.append(pick)
            eligible.remove(pick)
        selected[key] = chosen
    return selected


def record(features, weights):
    """Gate transfer by shape and role. Always re-estimate the contact frame."""
    settings(features, weights)
    return dict(
        actions=[f["action"] for f in features],
        shape=[
            dict(width_m=round(f["width"], 4), aspect=round(f["height"] / f["width"], 4)) for f in features
        ],
        weights=deepcopy(weights),
    )


def validate(bank):
    if (
        not isinstance(bank, dict)
        or set(bank) != {"format", "skills"}
        or bank["format"] != VERSION
        or not isinstance(bank["skills"], list)
    ):
        raise ValueError("invalid memory")
    seen = set()
    for entry in bank["skills"]:
        if type(entry) != dict or set(entry) != {"actions", "shape", "weights"}:
            raise ValueError("unexpected memory field")
        actions = entry["actions"]
        if (
            type(actions) != list
            or not 1 <= len(actions) <= 6
            or any(type(k) != str or k not in PARAMS for k in actions)
        ):
            raise ValueError("unrecognized skill")
        key = tuple(actions)
        if key in seen:
            raise ValueError("duplicate key")
        seen.add(key)
        if not isinstance(entry["shape"], list) or len(entry["shape"]) != len(actions):
            raise ValueError("missing geometry guard")
        for shape in entry["shape"]:
            if (
                type(shape) != dict
                or set(shape) != {"width_m", "aspect"}
                or any(type(v) not in (int, float) or not 0.001 <= v < 100.0 for v in shape.values())
            ):
                raise ValueError("invalid scale")
        if not isinstance(entry["weights"], dict):
            raise ValueError("invalid weights")
        settings([dict(action=k) for k in actions], entry["weights"])
    return bank


def compatible(entry, features):
    if entry["actions"] != [f["action"] for f in features]:
        return False
    for f, g in zip(features, entry["shape"], strict=True):
        for x, y in [(f["width"], g["width_m"]), (f["height"] / f["width"], g["aspect"])]:
            if not (0.48 < x / y < 2.1):
                return False
    return True


def retrieve(features, instruction, bank=None):
    """Return an observation-conditioned program and residuals, or the unmodified primitive."""
    if bank is not None:
        validate(bank)
        for candidate in alternatives(features, instruction):
            for entry in bank["skills"]:
                if compatible(entry, candidate):
                    return candidate, deepcopy(entry["weights"]), True
    return features, dict.fromkeys(layout(features), 0.0), False


def select(sources, short, checks):
    """Prefer repeatability across practice views. Protect strong defaults from marginal gains."""
    table = []
    groups = {}
    for sig, rows in short.items():
        for i, s in enumerate(rows):
            values = [s["reward"], *(check[sig][i]["reward"] for check in checks)]
            # A candidate has to work in the original viewpoint as well.
            confidence = (
                float(0.50 * values[0] + 0.35 * np.mean(values[1:]) + 0.15 * min(values))
                if checks
                else values[0]
            )
            metrics = dict(
                primitive=sig, index=i, trial=s["trial"], evidence=values, confidence=round(confidence, 7)
            )
            table.append(metrics)
            key = sources[sig]["src"]
            if key not in groups:
                groups[key] = []
            groups[key].append(metrics)
    selected = []
    entries = []
    for key, rows in sorted(groups.items()):
        default = next(r for r in rows if r["trial"].startswith("first/"))
        valid = [r for r in rows if r["evidence"][0] >= 0.8]
        best = max(valid, key=lambda r: r["confidence"], default=default)
        if default["evidence"][0] >= 0.8 and best["confidence"] <= default["confidence"] + 0.10:
            best = default
        if best["evidence"][0] < 0.8:
            continue
        sig = best["primitive"]
        sample = short[sig][best["index"]]
        entries.append(record(sources[sig]["features"], sample["weights"]))
        selected.append(best)
    return validate(dict(format=VERSION, skills=entries)), dict(choices=selected, candidates=table)


def decide(features, instruction, bank):
    """Fail closed on an unsupported or semantically incomplete intention."""
    if not features:
        raise ValueError("no grounded program")
    actions = [f["action"] for f in features]
    if any(op not in PARAMS for op in actions) or len(set(actions)) != len(actions):
        raise ValueError("unknown or repeated primitive")
    if len(actions) > 1 and (
        len(actions) != 2 or actions[0] != "pull" or actions[1] not in ("carry", "sweep")
    ):
        raise ValueError("unsupported sequence")
    if any(word in instruction.lower() for word in ("pick up", "lift", "grasp")) and "carry" not in actions:
        raise ValueError("required lift missing")
    for f in features:
        if set(f) != {
            "action",
            "tool",
            "center",
            "goal",
            "angle",
            "width",
            "height",
            "support",
            "box",
            "feature_points",
        }:
            raise ValueError("unexpected feature field")
        if f["tool"] not in ("left", "right", "both", "feet"):
            raise ValueError("unknown effector")
        if not 0.0 < f["width"] < 3 or not 0.0 < f["height"] < 2:
            raise ValueError("invalid visual extent")
        if not np.isfinite([f["support"], f["angle"]]).all():
            raise ValueError("invalid direction")
        for name in ("center", "goal"):
            point = f[name]
            if point is None and name == "goal":
                continue
            if np.shape(point) != (3,) or not np.isfinite(point).all() or np.linalg.norm(point) > 6:
                raise ValueError("invalid visual reconstruction")
    return retrieve(features, instruction, bank)
