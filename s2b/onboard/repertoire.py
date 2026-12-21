"""Cross-entropy search of contact-relative motor parameters using local evidence."""

from copy import deepcopy

import numpy as np
from scipy.stats import qmc

from .skills import layout, signature


def alternatives(features, instruction):
    variants = [features]
    # Substitution is allowed only for generic placement into a newly opened
    # space. A requested lift or explicit grasp is never relaxed into sliding.
    if (
        signature(features) == "pull+carry"
        and features[-1]["goal"] is None
        and not any(x in instruction.lower() for x in ("lift", "pick", "grasp", "hold", "carry", "upright"))
    ):
        alt = deepcopy(features)
        alt[-1]["action"] = "sweep"
        variants.append(alt)
    return variants


def proposals(features, count, seed, history, prefixes=()):
    names = layout(features)
    n = len(names)
    if count < 1:
        return []
    if not history:
        # Cover the entire bounded residual space once, including both signs.
        values = qmc.LatinHypercube(n, seed=seed).random(count) * 2 - 1
    else:
        ordered = sorted(history, key=lambda x: -x["reward"])
        elite = ordered[: max(2, round(len(ordered) * 0.22))]
        a = np.array([[s["weights"][k] for k in names] for s in elite])
        mu = 0.55 * a[0] + 0.45 * a.mean(0)
        sd = np.maximum(a.std(0), max(0.10, 0.35 / np.sqrt(len(ordered) / count)))
        noise = np.random.default_rng(seed).normal(size=(count, n))
        values = np.clip(mu + noise * sd, -1, 1)
        values[0] = mu
        if count > 3:
            # Probe the immediate neighbourhood as well as the full distribution.
            near = max(2, count // 3)
            values[1:near] = np.clip(a[0] + noise[1:near] * np.minimum(0.12, sd * 0.25), -1, 1)
            # Transfer a confirmed prerequisite across continuations. The
            # search of the second subskill then has a smaller effective dimension.
            if prefixes and len(features) > 1:
                fields = layout(features[:1])
                for j, entry in enumerate(prefixes):
                    values[2 + j % max(1, count - 3) : count - 1 : len(prefixes), : len(fields)] = [
                        entry["weights"][k] for k in fields
                    ]
            values[-1] = np.tanh(noise[-1])
    return [dict(zip(names, x.round(6).tolist(), strict=True)) for x in values]


def share_prefix(features, history):
    if len(features) < 2 or features[0]["action"] != "pull":
        return []
    valid = [
        r
        for sig, rows in history.items()
        if sig.startswith("pull+")
        for r in rows
        if r["signals"].get("pull_edge_m", 0) >= max(features[0]["width"], 0.07)
    ]
    return sorted(valid, key=lambda x: -x["reward"])[:3]
