"""Ground interaction from camera-measured elevation, bearing and surface width."""

import re

import numpy as np

from s2b.curves import smooth
from s2b.locoman.motion import Path
from s2b.onboard.skills import neutral
from s2b.onboard.vision import mode, normal, pixel_box

from .hardware import frame


def foot_request(text, sem, moves):
    words = text.lower()
    if re.search(r"\b(step|walk|climb|cross)\b", words):
        if re.search(r"\b(over|across|cross)\b", words):
            return "cross"
        if re.search(r"\b(on|onto|depress|press|down)\b", words):
            return "tread"
        if sem.get("contact") in ("cross", "tread"):
            return sem["contact"]
    return None


def locate(view, op, sem, moves):
    b = sem.get("box") or (moves[0].get("box") if moves else None)
    region = pixel_box(b, view.rgb.shape)
    pts = view.xyz[view.mask(region)]
    middle = (region[:2] + region[2:]) * 0.5
    ground = view.ground(middle)
    if not (0.18 < ground[0] < 2.3):
        raise ValueError("outside walking envelope")
    if op == "cross":
        # Estimate the low obstacle above the ground. Fit its long axis to the elevated points.
        low = pts[(pts[:, 2] > 0.046) & (pts[:, 2] < 0.30)]
        low = low[np.linalg.norm((low - ground)[:, :2], axis=1) < 0.55]
        if len(low) < 34:
            raise ValueError("cannot locate raised strip")
        z = float(np.percentile(low[:, 2], 90))
        a = normal(view, region, ground, z)
        u, v = frame(a)
        front, back = np.percentile(low @ u, [5, 94])
        left, right = np.percentile(low @ v, [3, 97])
        c = u * 0.5 * (front + back) + v * 0.5 * (left + right)
        depth = float(np.clip(back - front, 0.052, 0.16))
        width = float(right - left)
        if width < 0.18 or z > 0.226:
            raise ValueError("not a low barrier")
        # A near-normal crossing keeps the forward and rear foot in a common corridor.
        offset = float(np.clip(-c @ v, -0.32 * width, 0.32 * width))
        c += v * offset
    else:
        band = pts[
            (pts[:, 2] > 0.018)
            & (pts[:, 2] < 0.124)
            & (np.linalg.norm((pts - ground)[:, :2], axis=1) < 0.145)
        ]
        if len(band) < 16:
            raise ValueError("no visible tread")
        z = mode(band[:, 2])
        c = view.ground(middle, z)
        c = 0.57 * c + 0.43 * np.median(band, 0)
        c[2] = 0.0
        a = float(np.arctan2(c[1], c[0]))
        u, v = frame(a)
        width = float(np.clip(np.ptp(band @ v), 0.055, 0.21))
        depth = float(np.clip(np.ptp(band @ u), 0.048, 0.16))
    return dict(center=c.tolist(), width=width, height=z, depth=depth, box=region.tolist(), angle=a)


def command(op, f, k):
    p = Path(neutral())
    c = np.array(f["center"])
    a = f["angle"]
    u, v = frame(a)
    sign = k.get("lead", 1)
    heading = float(np.degrees(a))
    step = k.get("step", 0.129)
    bias = k.get("compensate", 0.0)
    if op == "cross":
        # Account for toe and heel independently. The rear foot has to clear the same obstacle.
        x0 = 0.148 + 0.5 * f["depth"] + k.get("margin", 0.03)
        x1 = 0.084 + 0.5 * f["depth"] + k.get("margin", 0.03)
        start = c - (x0 - bias) * u
        end = c + (x1 + bias) * u
        n = max(3, int(np.ceil(max(np.linalg.norm(start[:2]) / step, abs(a) / 0.22))) + 1)
        p.walk(
            "approach",
            [*start[:2], heading],
            steps=n,
            period=0.59,
            rise=0.048,
            lead="left" if start[1] > 0 else "right",
            swing=0.043,
            tau=0.25,
        )
        p.wait("inspect", 0.34)
        peak = np.clip(f["height"] + k.get("clearance", 0.076), 0.128, 0.275)
        p.walk(
            "engage",
            [*end[:2], heading],
            steps=2,
            period=k.get("period", 1.38),
            rise=peak,
            lead="left" if sign > 0 else "right",
            tau=k.get("tau", 0.24),
            double=0.13,
            support=k.get("support", 0.985),
            bend=0.032,
            swing=0.092,
        )
        target = end + u * k.get("exit", 0.53)
        p.walk(
            "exit", [*target[:2], heading], steps=4 if "exit" in k else 5, rise=0.065, period=0.62, tau=0.26
        )
    elif op == "tread":
        # The toe presses the front part of the raised pad. The other leg supports the pelvis.
        toe = 0.091 + k.get("margin", 0.03) - bias
        end = c - u * toe - sign * v * 0.10
        n = max(3, int(np.ceil(max(np.linalg.norm(end[:2]) / step, abs(a) / 0.22))) + 1)
        lead = sign if (n - 2) % 2 == 0 else -sign
        if "isolate" in k:
            # First plant both feet outside the raised surface. Then lift before advancing the toe.
            staged = c - k["isolate"] * u - sign * k.get("lane", 0.10) * v
            n = max(3, int(np.ceil(max(np.linalg.norm(staged[:2]) / step, abs(a) / 0.22))) + 1)
            p.walk(
                "approach",
                [*staged[:2], heading],
                steps=n,
                period=0.57,
                rise=0.05,
                tau=0.255,
                lead="left" if staged[1] > 0 else "right",
                swing=0.04,
            )
            p.wait("inspect", 0.38)
            end = c - u * toe - sign * v * k.get("lane", 0.10)
            p.walk(
                "engage",
                [*end[:2], heading],
                steps=2,
                period=k.get("period", 1.38),
                lead="left" if sign > 0 else "right",
                rise=0.085,
                swing=0.046,
                tau=k.get("tau", 0.24),
                support=k.get("support", 0.93),
                double=0.12,
            )
        else:
            p.walk(
                "engage",
                [*end[:2], heading],
                steps=n,
                period=k.get("period", 1.38) * 0.48,
                lead="left" if lead > 0 else "right",
                rise=0.058,
                swing=0.036,
                tau=k.get("tau", 0.24),
            )
        press = end + sign * 0.10 * v
        press[:2] += k.get("advance", 0.039) * u[:2]
        press[2] = p.base[4, 2] + k.get("contact", 0.003)
        foot = "left_foot" if sign > 0 else "right_foot"
        p.pose(
            "press",
            0.81,
            body=[0.018, 0.023 * sign, 0.021, 10, 0],
            **{foot: [*press, 0.0, k.get("push", 8.0), heading]},
        )
        p.wait("load", 0.92)
    else:
        raise ValueError("unsupported foot operation")
    p.wait("observe", 0.67 if "exit" in k and op == "cross" else 1.35)
    cmd = p.finish()
    # Broaden the vertical clearance window, without changing the swing start or touchdown.
    for j in (4, 5):
        i, t = [int(round(x * 50)) for x in cmd.phases["engage"]]
        z = cmd.ref[i : t + 1, j, 2]
        mask = (z - z[0]) > 1.0e-6
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for start, end in edges.reshape(-1, 2):
            if end - start < 6:
                continue
            height = np.ptp(z[start - 1 : end + 1])
            if op == "tread":
                if end != edges[-1]:
                    continue
                height = max(height, f["height"] + k.get("clearance", 0.076))
            t = np.linspace(0, 1, end - start + 2)
            shape = k.get("shape", 0.305)
            profile = smooth(np.clip(np.minimum(t, 1.0 - t) / shape, 0.0, 1.0))
            z[start:end] = z[0] + height * profile[1:-1]
    cmd.check(12)
    return cmd
