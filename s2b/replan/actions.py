"""Build executable alternatives from the current RGB packet and the frozen contact library."""

import numpy as np

from s2b.experience import carry, hardware, measure, policy, recover, workpieces
from s2b.experience.coupling import at, stretch
from s2b.experience.measure import FAILURES
from s2b.onboard.memory import compatible
from s2b.onboard.skills import Builder
from s2b.onboard.vision import View, pixel_box
from s2b.subgoal import chain, motion

from . import tray
from .measure import aperture, fit_upright, opening_access
from .recall import agrees, related
from .techniques import clear_object, compact_sweep, low_bar, widen


def disposition(plan):
    if plan["mechanism"] == "none":
        return "none"
    if related(plan["grip"], plan["destination"]):
        return "destination"
    return plan["mechanism_role"]


def can_slide(instruction, f, item):
    """Can a direct sweep reach a lower gap with no other step or explicit lift required?"""
    if any(word in instruction.lower() for word in ("pick up", "lift", "grasp", "carry")):
        return False
    u, v = hardware.frame(f["angle"])
    shift = np.subtract(item["center"], f["center"])
    return bool(
        -0.015 < shift @ u < 0.42
        and abs(shift @ v) < max(0.076, 0.5 * f["width"])
        and abs(item["support"] - f["support"]) < 0.038
        and item["height"] < 0.21
        and item["width"] < 0.095
    )


def sweep(f, item, dest, memory, with_pull, *, retry=None, budget=None):
    feat = [
        dict(f, action="pull", tool="both", goal=None),
        dict(
            item, angle=f["angle"], action="sweep", tool="both", goal=None if with_pull else dest.tolist()
        ),
    ]
    for entry in memory["skills"]:
        if not compatible(entry, feat):
            continue
        weights = dict(entry["weights"])
        if with_pull and retry:
            for k, d in retry.items():
                if k != "arm":
                    weights["0/" + k] = float(np.clip(weights["0/" + k] + d, -1, 1))
            feat[0]["tool"] = "left" if retry["arm"] > 0 else "right"
            feat[1]["tool"] = "left" if retry["arm"] < 0 else "right"
        record = {
            "route": "relative",
            "program": "pull+sweep" if with_pull else "sweep",
            "features": feat,
            "weights": weights,
            "lessons": ["prior"],
        }
        b = Builder(feat, weights)
        if with_pull:
            cmd = b.finish()[0]
            if budget is not None and len(cmd.ref) > budget:
                cmd = compact_sweep(cmd, budget)
                record["parallel_prep"] = True
        else:
            side = b.side(feat[0])
            b.stance(feat[0], b.knobs[0], side * 0.045, 0.79)
            b.sweep(feat[1], b.knobs[1])
            b.p.wait("observe", 0.64)
            cmd = b.p.finish()
        record["clearance"] = True
        return policy.Runner(clear_object(cmd, feat[1])), record
    raise ValueError("no compatible sliding technique")


class Menu:
    """A physical action is exposed only after compiling the suffix against the live prefix."""

    def __init__(self, supervisor, i, session):
        self.ctrl, self.i, self.session = supervisor, i, session
        self.bank, self.memory = supervisor.bank, supervisor.memory
        self.ready = {}
        self.evidence = {}
        self.reasons = []
        self.sources = {}

    def reject(self, stage, error):
        text = str(error).strip()
        reason = {"stage": stage, "reason": text[:118] or "unresolved contact"}
        if reason not in self.reasons:
            self.reasons.append(reason)

    def offer(self, name, description, runner, record, origin):
        if name in self.ready:
            return
        duration = len(runner.cmd.ref)
        if self.i + duration > self.ctrl.horizon:
            raise ValueError(
                f"needs {(duration - 1) / 50:.2f}s, only {(self.ctrl.horizon - self.i - 1) / 50:.2f}s available"
            )
        # append only mutates the new private runner. The active prefix stays untouched.
        joined = chain.append(self.ctrl.base, runner, self.i, f"return{self.ctrl.leg}")
        self.ready[name] = (description, joined, record)
        self.sources[name] = {
            "program": record["program"],
            "method": origin,
            "seconds": round((duration - 1) / 50, 2),
        }

    def contact(self, name, description, op, f, origin):
        entry = policy.library(self.bank)[op]
        rec = {"route": "contact", "program": op, "features": f, "lessons": entry["lessons"]}
        if op == "pinch" and f["width"] > 0.076:
            # An item near the aperture limit needs the palm further out. Scale
            # the offset with radius, leave the thumb more room and close slowly.
            extra = min(0.022, 0.5 * (f["width"] - 0.076))
            k = dict(
                entry["params"],
                dx=extra,
                dy=extra,
                grip_x=-extra,
                grip_y=0.003 + 1.4 * extra,
                lat_cap=0.04,
                fine=0.52,
                thumb=0.055,
                grip=0.06,
                dwell=2.66,
                search=0.048,
            )
            hand = dict(f, reach_class="hand")
            # A wide surface can block the pads on the way up and then slip
            # free. Let the finger error settle before authorizing transport.
            cmd = stretch(carry.make(hand, k), {"lift": 0.56})
            runner = policy.Runner(cmd, recover.Recovery(cmd, hand, k, entry["settings"]))
            rec["enclosure"] = k
        else:
            runner = policy.compile_program(rec, self.bank, self.memory)
        if op == "swing":
            motion.stop(runner.cmd, at(runner.cmd, "open"))
        self.offer(name, description, runner, rec, origin)

    def access(self, plan, f, gap, source, item):
        op = "draw" if gap is not None else "swing"
        old = self.ctrl.record
        if (
            op == old["program"] == "swing"
            and old.get("alternate", {}).get("technique") == "lower and hook"
        ):
            cmd, depth, across = widen(old["features"], f, old["alternate"]["arm"])
            rec = dict(old, features=f, alternate={"technique": "push from the inside"})
            self.evidence.update(edge_pull_mm=round(depth * 1000), edge_turn_mm=round(across * 1000))
            self.offer(
                "widen_access",
                "The edge has moved but the door is only partly open. Widen it by pushing from inside.",
                policy.Runner(cmd),
                rec,
                source,
            )
            return
        if op == "swing" and plan["state"] not in ("closed", "uncertain"):
            raise ValueError("door already appears open")
        needed = max(0.078, item["width"] + 0.028) if item else 0.115
        if gap is not None and gap >= needed:
            raise ValueError("measured extension already substantial")
        if gap is not None and gap >= 0.060 and plan["state"] == "open" and disposition(plan) == "source":
            raise ValueError("do not repull an apparently open source")
        retried = self.ctrl.record["program"] == op
        if retried:
            if self.ctrl.record.get("alternate"):
                raise ValueError("alternate contact already tried")
            entry = policy.library(self.bank)[op]
            if op == "draw":
                k = dict(entry["params"], depth=0.12, along=0.19, side=-0.12)
                cmd = hardware.pull(f, k, self.memory)
            elif f["center"][2] < 0.77 and f.get("projection", 0) > 0.028:
                k = {"technique": "lower and hook", "arm": entry["params"]["arm"]}
                cmd = low_bar(f, k["arm"])
            else:
                k = dict(entry["params"], side=-0.50, depth=0.50, distance=-0.45, bend=0.68, twist=-0.35)
                cmd = hardware.Motion(f).swing(k)
                motion.stop(cmd, at(cmd, "open"))
            rec = {
                "route": "contact",
                "program": op,
                "features": f,
                "lessons": entry["lessons"],
                "alternate": k,
            }
            self.offer(
                "retry_access",
                "Try a changed grip and approach on the remeasured, still closed or insufficient opening.",
                policy.Runner(cmd),
                rec,
                source,
            )
        else:
            self.contact(
                "open_access", "Open the observed mechanism first, then inspect again.", op, f, source
            )

    def pickup(self, item, goal, destination, source):
        c = np.array(item["center"])
        d = np.linalg.norm((goal - c)[:2])
        if not (
            np.isfinite(goal).all()
            and 0.105 < d < 0.91
            and 0.28 < goal[2] < 1.35
            and abs(goal[2] - item["support"]) < 0.45
        ):
            raise ValueError("target and receiver require a different stance or path")
        f = dict(
            item,
            role="drop",
            goal_box=destination.tolist(),
            action="carry",
            tool="both",
            goal=goal.tolist(),
        )
        self.contact(
            "place_object",
            "Grasp the located object, check the grip, then transfer it to the measured opening.",
            "pinch",
            f,
            source,
        )

    def extract(self, view, regions):
        if self.ctrl.record["program"] == "extract":
            raise ValueError("no repeat extraction without a new method")
        if not (regions.get("target") and regions.get("receiver")):
            raise ValueError("both endpoints must be observed before reaching in")
        reasons = []
        for item in regions["target"]:
            for dest in regions["receiver"]:
                if agrees(item["box"], dest["box"]):
                    continue
                try:
                    f = tray.measure(view, item["box"], dest["box"])
                    cmd, h = tray.make(f)
                    ctrl = tray.Grip(cmd, f, h)
                    self.evidence.update(
                        horizontal_span_mm=round(f["length"] * 1000),
                        diameter_mm=round(f["width"] * 1000),
                        vertical_space_mm=round((f["cover"] - f["support"]) * 1000),
                    )
                    self.offer(
                        "extract_object",
                        "A horizontal object is visible between two levels. Reach under the upper edge, close, extract horizontally, then check the lift.",
                        policy.Runner(cmd, ctrl),
                        {"program": "extract", "route": "contact", "features": f},
                        item["source"] + " + " + dest["source"],
                    )
                    return
                except FAILURES as exc:
                    reasons.append(str(exc))
        raise ValueError(reasons[-1] if reasons else "coincident endpoints")

    def build(self, plan, regions):
        if plan["need"] == "done":
            self.reject("verify", "no further subtask proposed")
            return
        v = View(self.session.scan.dest)
        role = disposition(plan)
        self.evidence["mechanism_role"] = role
        grip = gap = grip_src = None
        if role != "none":
            try:
                grip_src, grip, gap = opening_access(v, regions, dict(plan, mechanism_role=role))
            except FAILURES as exc:
                self.reject("mechanism", exc)
        if gap is not None:
            self.evidence["extension_mm"] = round(1000 * gap)
        item = None
        target = None
        fits = []
        if plan["posture"] == "lying":
            self.reject("acquisition", "horizontal pickup not supported by upright grasp")
        else:
            if not regions.get("target"):
                self.reject("acquisition", "no current target box")
            for hint in regions.get("target", []):
                try:
                    f = fit_upright(v, hint["box"])
                    fits.append((f, hint))
                except FAILURES as exc:
                    self.reject("acquisition", exc)
            if fits:
                item, target = max(fits, key=lambda p: p[0]["score"])
                if any(np.linalg.norm(np.subtract(f["center"], item["center"])) > 0.075 for f, _ in fits):
                    self.reject("acquisition", "conflicting current target locations")
                    item = target = None
                else:
                    self.evidence.update(
                        width_mm=round(item["width"] * 1000),
                        height_mm=round(item["height"] * 1000),
                        contour=round(item["score"], 3),
                    )
        if plan["need"] == "close":
            self.reject("close", "no verified closing path from this stance")
            return
        if (
            role == "source"
            and plan["mechanism"] == "slide"
            and plan["state"] == "open"
            and item is None
            and plan["need"] in ("access", "transfer")
        ):
            try:
                self.extract(v, regions)
                return
            except FAILURES as exc:
                self.reject("extraction", exc)
        if grip is not None:
            try:
                self.access(plan, grip, gap, grip_src, item)
            except FAILURES as exc:
                self.reject("access", exc)
        if role == "destination" and plan["mechanism"] == "slide":
            if grip is None:
                self.reject("transfer", "missing measured drawer opening")
                return
            if item is None:
                return
            goal = None
            try:
                goal = aperture(grip, gap, item)
                self.ready.pop("open_access", None)
                self.ready.pop("retry_access", None)
                self.sources = {k: v for k, v in self.sources.items() if k in self.ready}
                self.pickup(item, goal, np.array(grip["box"]), target["source"] + " + aperture")
            except FAILURES as exc:
                self.reject("transfer", exc)
            if can_slide(self.ctrl.planner.instruction, grip, item):
                try:
                    with_pull = goal is None and gap < 0.09
                    if with_pull and not ({"retry_access", "open_access"} & self.ready.keys()):
                        raise ValueError("no confirmed pull prerequisite")
                    if not with_pull and goal is None:
                        raise ValueError("insufficient opening for sliding")
                    retry = self.ready.get("retry_access", (None, None, {}))[2].get("alternate")
                    runner, rec = sweep(
                        grip,
                        item,
                        goal,
                        self.memory,
                        with_pull,
                        retry=retry,
                        budget=self.ctrl.horizon - self.i,
                    )
                    if with_pull:
                        self.offer(
                            "pull_then_sweep",
                            "Open and inspect the drawer before sweeping the aligned object.",
                            runner,
                            rec,
                            grip_src,
                        )
                        # Both choices start with the same remeasured pull. Keep the one
                        # with an inspection boundary and an optional, already checked transfer.
                        for other in ("open_access", "retry_access"):
                            self.ready.pop(other, None)
                            self.sources.pop(other, None)
                    else:
                        self.offer(
                            "slide_into",
                            "Use a short direct slide into the measured open cavity below the item.",
                            runner,
                            rec,
                            grip_src,
                        )
                except FAILURES as exc:
                    self.reject("slide", exc)
            return
        if role != "none":
            opened = gap > 0.09 if gap is not None else plan["state"] == "open"
            if not opened or (grip is None and plan["mechanism"] == "slide"):
                self.reject("transfer", "access needs confirmation before transfer")
                return
        if not regions.get("receiver"):
            self.reject("destination", "no current receiver box")
        if not regions.get("target") or plan["posture"] == "lying":
            return
        for dest in regions.get("receiver", []):
            b = pixel_box(dest["box"], v.rgb.shape)
            if item is not None:
                if agrees(target["box"], dest["box"]):
                    self.reject("destination", "receiver coincides with target")
                    continue
                try:
                    g = workpieces.receptacle(v, b, item)
                    self.pickup(item, g, b, target["source"] + " + " + dest["source"])
                    break
                except FAILURES as exc:
                    self.reject("transfer", exc)
            # Reuse the opening contact selector for two-sided transfers. It may never
            # select a whole demonstration or a single lift in place of the requested transfer.
            if plan["posture"] == "other" and role == "none":
                try:
                    hint = regions["target"][0]
                    if agrees(hint["box"], dest["box"]):
                        raise ValueError("unresolved transfer regions")
                    move = {"action": "carry", "box": hint["box"], "goal": dest["box"]}
                    op, feat = measure.pickup(v, "put onto", {}, [move])
                    if op != "wide" or feat["role"] != "place":
                        raise ValueError("no supported two-handed approach")
                    self.contact(
                        "move_load",
                        "Transfer this broad object onto the observed surface.",
                        op,
                        feat,
                        hint["source"],
                    )
                    break
                except FAILURES as exc:
                    self.reject("bilateral transfer", exc)
