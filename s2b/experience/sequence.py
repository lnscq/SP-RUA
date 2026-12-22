"""Segment a local demonstration by O6 events. Reacquire visual anchors and test each new load."""

import re

import numpy as np
from scipy.ndimage import gaussian_filter1d

from s2b.rua import client
from s2b.sim import Command

from .recover import signal
from .sensitivity import lag


def request(text, sem, moves):
    """Multi-stage manipulation including access to a hidden destination. One grammar for all instructions."""
    words = text.lower()
    start = bool(re.search(r"\b(put|place|insert|take|move|lift|carry|pick)\b", words))
    dependency = bool(re.search(r"\b(then|after|before|while|open|close|shut)\b", words))
    lead = sem.get("contact") in {"slide", "depress", "swing", "fold"} or len(moves) > 1
    return start and (dependency or (lead and bool(re.match(r"^(put|place|insert|take)\b", words))))


def spans(digits):
    events = []
    for j, channel in enumerate(digits.reshape(-1, 2, 6)[:, :, 2:].mean(2).T):
        active = gaussian_filter1d(channel, 4) > 0.41
        bounds = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
        for a, b in bounds:
            if b - a >= 18:
                events.append((int(a), int(b), j))
    return sorted(events)[:8]


def compile_track(bank, idx, k):
    with np.load(bank / f"track_{idx:04d}.npz", allow_pickle=False) as d:
        ref = d["ref"]
        digits = d["fingers"]
        images = d["gray"]
        looks = d["frames"]
    n = len(ref)
    stages = spans(digits)
    count = np.ones(n, int)
    for a, b, h in stages:
        sl = slice(6 * h, 6 * h + 6)
        expected = np.percentile(digits[a:b, sl], 88, axis=0)
        # A modest advance and dwell compensate for O6 closure latency. Pause only in double support.
        end = min(b, a + 18)
        candidates = np.arange(a, end)
        height = ref[candidates, 4:, 2].max(1)
        m = int(candidates[np.argmin(height)])
        if height.min() < 0.075:
            count[m] += int(k["settle"])
        if b < n - 1 and ref[b, 4:, 2].max() < 0.075:
            count[b] += int(k["release"])
        if k["settle"]:
            digits[max(0, a - 5) : b, sl] = np.maximum(digits[max(0, a - 5) : b, sl], expected)
            digits[max(0, a - 75) : b, 6 * h + 1] = np.maximum(digits[max(0, a - 75) : b, 6 * h + 1], 1.10)
            digits[b : min(b + 50, n), 6 * h + 2 : 6 * h + 6] = np.minimum(
                0.10, digits[b : min(b + 50, n), 6 * h + 2 : 6 * h + 6]
            )
    sample = np.repeat(np.arange(n), count)
    offsets = np.r_[0, np.cumsum(count)]
    events = [dict(start=int(offsets[a]), finish=int(offsets[b] - 1), hand=h) for a, b, h in stages]
    anchors = {int(offsets[t]): frame for t, frame in zip(looks, images, strict=True)}
    cmd = Command(
        ref[sample], digits[sample], np.zeros(len(sample)), {"imitate": [0.0, (len(sample) - 1) / 50.0]}
    )
    cmd.check(12)
    return cmd, Stage(cmd, anchors, events, k)


class Stage:
    def __init__(self, cmd, anchors, events, k):
        self.anchors = anchors
        self.events = events
        self.k = k
        self.changes = []
        self.looks = set(anchors)
        self.readings = [[] for _ in events]
        for event in events:
            self.looks.update([event["start"], event["finish"], min(len(cmd.ref) - 1, event["finish"] + 30)])
        self.last = -1

    def __call__(self, cmd, i, odom, q, rgb, lens):
        if i <= self.last:
            return
        self.last = i
        if i in self.anchors:
            d = client.visual_delta(self.anchors[i], rgb, odom, lens)
            # Correct only moving, unoccluded reaches. Avoid opening a grip to follow the background.
            for event in self.events:
                if event["start"] <= i < event["finish"]:
                    d[event["hand"]] *= 0.18
            d *= self.k["gain"]
            if np.any(d):
                client.adjust(cmd, i, d)
            self.changes.append(dict(tick=i, event="anchor", delta=d.tolist()))
        for j, event in enumerate(self.events):
            a, b, h = event["start"], event["finish"], event["hand"]
            if i < a or i > b:
                continue
            readings = self.readings[j]
            readings.append(lag(q, cmd.fingers[i], h))
            if i == a:
                self.changes.append(dict(tick=i, event="new_contact", hand=h))
            if i == b:
                state, level = signal(readings[120:-5]) if len(readings) > 134 else ("unknown", 0.0)
                self.changes.append(dict(tick=i, event="pre_release", hand=h, state=state, load=level))
