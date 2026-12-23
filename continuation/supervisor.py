"""Give the agent executable, bounded continuations after an unresolved contact."""

from collections import deque
from copy import copy, deepcopy

import numpy as np
from PIL import Image

from s2b.agent import save
from s2b.experience import policy, recover
from s2b.experience.coupling import at
from s2b.experience.measure import FAILURES
from s2b.experience.sensitivity import lag
from s2b.model import DT
from s2b.replan import tray
from s2b.replan.actions import Menu
from s2b.replan.edges import gap_evidence
from s2b.replan.recall import agrees
from s2b.replan.scene import Session
from s2b.replan.supervisor import CHECK, RepairSupervisor, new_angle
from s2b.rua.episode import scan_cmd
from s2b.subgoal import motion
from s2b.subgoal.agent import preserve_pending

from . import (
    bridge,
    contact,
    custody,
    delivery,
    extract,
    flank,
    grip,
    landmark,
    pair,
    panels,
    pedal,
    pocket,
    receiver,
)
from .placement import raised_surface
from .routes import Opening, release_start

REVIEW = """Re-evaluate the last physical effect from the current image before giving up.
If a necessary operation is unfinished choose a DIFFERENT feasible strategy. Prefer a direct
correction to a missed, still visible contact. If access, acquisition, or placement is unresolved
and the workspace is nearby, use scan_here to locate the next contact from this stance. A scan
is not itself an accomplished goal. Hold when already done, obstructed, carrying, or out of options.
Do not repeat an opening when the interior is visible."""


def repeated(action, proposal, attempts):
    """Block a previously executed contact unless the pose, target or method has changed."""

    def points(record):
        features = record.get("features", [])
        values = features if isinstance(features, list) else [features]
        return np.asarray([f[k] for f in values for k in ("center", "goal") if f.get(k) is not None])

    new = points(proposal)
    if not new.size:
        return False
    for name, old in attempts:
        if name != action or any(
            proposal.get(k) != old.get(k) for k in ("program", "alternate", "technique", "enclosure")
        ):
            continue
        previous = points(old)
        if previous.shape == new.shape and np.max(np.linalg.norm(previous - new, axis=1)) < 0.034:
            return True
    return False


class PocketMenu(Menu):
    def extract(self, view, regions):
        if not self.ctrl.use_access or self.ctrl.record["program"] == "extract":
            return super().extract(view, regions)
        try:
            return super().extract(view, regions)
        except FAILURES as exc:
            reason = str(exc)
        for source in regions.get("target", []):
            for dest in regions.get("receiver", []):
                if agrees(source["box"], dest["box"]):
                    continue
                try:
                    f = pocket.measure(view, source["box"], dest["box"])
                    cmd, hand = tray.make(f)
                    active = tray.Grip(cmd, f, hand)
                    if f["profile"] == "projected silhouette" and f["extension"] > 2.5 * f["width"]:
                        f["appearance"] = pocket.appearance(view, f)
                        if f["appearance"] is not None:
                            active = extract.Vertical(cmd, f, hand)
                    self.offer(
                        "extract_object",
                        "The source is already open. Reach into the tray, grasp a visible transverse object, pull clear, then check before lifting it to the receiver.",
                        policy.Runner(cmd, active),
                        {"program": "extract", "route": "contact", "features": f},
                        source["source"] + " + " + dest["source"] + " + " + f["profile"],
                    )
                    self.evidence.update(
                        horizontal_span_mm=round(f["length"] * 1000),
                        diameter_mm=round(f["width"] * 1000),
                        extension_mm=round(f["extension"] * 1000),
                        vertical_space_mm=round((f["cover"] - f["support"]) * 1000),
                    )
                    return
                except FAILURES as exc:
                    reason = str(exc)
        raise ValueError(reason)


class LocalMenu(PocketMenu):
    """Reuse the contact generators in the coordinate system of the new images."""

    def __init__(self, manager, i, session, odom):
        self.odom = odom
        self.frame = session.scan.frame
        view = copy(manager)
        view.record = deepcopy(manager.prior)
        if "features" in view.record:
            view.record["features"] = self.frame.inverse().feature(view.record["features"])
        super().__init__(view, i, session)

    def offer(self, name, description, runner, record, origin):
        if name in self.ready:
            return
        tr = bridge.compile_local(
            self.ctrl.cmd,
            self.i,
            self.odom,
            runner,
            record,
            self.ctrl.horizon,
            f"local{self.ctrl.leg}",
            scan_frame=self.frame,
            loaded=self.ctrl.unsafe_to_release(self.i),
        )
        self.ready[name] = description, tr.runner, tr.record
        self.sources[name] = {
            "program": record["program"],
            "method": origin,
            "seconds": round(tr.info["ticks"] * DT, 2),
            "continuation": tr.info,
        }


class AdaptiveSupervisor(RepairSupervisor):
    def __init__(self, *args, variant, start_pose=None, **kwargs):
        self.start_pose = start_pose
        self.variant = variant
        self.use_reach = variant == "reach"
        self.use_feedback = variant == "feedback"
        self.use_loaded = self.use_feedback or variant == "loaded"
        self.use_guard = self.use_loaded or variant in ("guard", "reach")
        self.two_hands = self.use_guard or variant == "coupled"
        self.digits = [deque(maxlen=14) for _ in range(2)]
        self.first_hold = None
        self.pad_update = None
        self.contact_views = set()
        self.hovering = False
        self.windows = []
        self.mark = None
        self.use_access = self.two_hands or variant == "access"
        self.use_servo = self.use_access or variant == "servo"
        self.palms = None
        self.readings = [deque(maxlen=14) for _ in range(2)]
        self.prior = None
        self.nrecover = 0
        self.adjusted = False
        self.withdraw_at = None
        self.tried = []
        self.appearance = None
        self.sweep_views = {}
        self.before = None
        super().__init__(*args, **kwargs)

    def open(self, packet, dest):
        if self.use_reach:
            try:
                alternative = flank.free_side(packet, self.base, self.horizon)
                if alternative:
                    self.base, info = alternative
                    self.log.append(info)
            except FAILURES as exc:
                self.log.append({"event": "flank_rejected", "tick": 0, "reason": str(exc)[:120]})
        if self.two_hands:
            try:
                adjusted = panels.correct(packet, self.record, self.bank, self.memory, self.horizon)
                if adjusted:
                    self.base, self.record, info = adjusted
                    self.log.append(info)
                    save(dest / "first_skill.json", self.record)
            except FAILURES as exc:
                self.log.append({"event": "plane_rejected", "tick": 0, "reason": str(exc)[:120]})
        if self.variant in ("select", "learned"):
            source = dest if self.planner.replay is None else self.planner.replay.parent
            opening = Opening(self, packet, source)
            opening.build()
            if opening.dispatch(dest):
                return
        super().open(packet, dest)
        if self.record["program"] == "pull+sweep":
            f = self.record["features"][1]
            self.appearance = contact.signature(np.array(Image.open(packet / "rgb_0000.png")), f["box"])

    def schedule(self):
        super().schedule()
        if self.record.get("review_release_early"):
            index = release_start(self.cmd, self.base.policy.h)
            self.pending = {i: row for i, row in self.pending.items() if row["key"] != "position"}
            self.checkpoint(
                index,
                "position",
                "Check the held item before coordinated opening and descent above the receiving surface.",
            )

    def hand_state(self, i):
        digits = self.cmd.fingers[i].reshape(2, 6)[:, 2:].mean(axis=1)
        return {
            side: {"closed": bool(digits[h] > 0.30), "resistance": recover.signal(self.readings[h])[0]}
            for h, side in enumerate(("left", "right"))
        }

    def unsafe_to_release(self, i):
        return any(x["closed"] and x["resistance"] != "empty" for x in self.hand_state(i).values())

    def switch(self, nxt):
        self.palms = None
        self.sweep_views.clear()
        self.log.extend(self.base.changes)
        self.base = nxt
        self.halted = False
        self.pending.clear()
        self.early.clear()
        self.rescan = None
        self.withdraw_at = None

    def step(self, i, odom, q, rgb, lens):
        if i <= self.last:
            return super().step(i, odom, q, rgb, lens)
        for h in range(2):
            self.readings[h].append(lag(q, self.cmd.fingers[i], h))
            if self.use_guard:
                span = slice(h * 6, h * 6 + 6)
                self.digits[h].append(self.cmd.fingers[i, span] - q[span])
        p = self.base.policy
        if self.pad_update is not None and not self.halted:
            lift, goal, foot = self.pad_update
            if i in self.pad_views:
                self.pad_views[i] = pedal.remeasure(rgb, lens, odom, self.close_face)
            if i == lift:
                measured = pedal.toe_target(self.close_face, self.close_pad, self.pad_views.values())
                if measured:
                    goal, meta = measured
                    self.log.append(dict(tick=i, event="floor_update", **meta))
                event = pedal.align(self.cmd, i, odom, goal, foot)
                if event:
                    self.log.append(event)
                self.pad_update = None
        if (
            self.use_guard
            and isinstance(p, recover.Recovery)
            and not p.stopped
            and not self.halted
            and "lift" in self.cmd.phases
        ) and i == at(self.cmd, "lift") - 12:
            self.first_hold = motion.observe(dict(p.f, center=p.target.tolist()), odom, lens, rgb, 0.055)
        if self.use_servo and not self.halted:
            update = grip.close_residual(self.cmd, i, self.base.policy, odom, q)
            if update:
                self.log.append(update)
        key = self.pending.get(i, {}).get("key")
        if self.record["program"] == "carried_press" and i == at(self.cmd, "stabilize"):
            self.first_open = delivery.witness(self.survey, self.receiver_face, odom, lens, rgb)
        if i in self.contact_views and self.record["program"] == "carried_press":
            sample = delivery.witness(self.survey, self.receiver_face, odom, lens, rgb)
            row = {"event": "pressure_view", "tick": i, "surface_change": sample}
            self.log.append(row)
            if self.hovering:
                good, offset = delivery.ready_to_drop(odom.poses, self.close_face, self.carrying)
                row.update(inside=good, offset=offset.tolist())
                self.windows.append(row)
                if (
                    good
                    and len(self.windows) > 1
                    and i - self.windows[-2]["tick"] <= 8
                    and delivery.exposed([r["surface_change"] for r in self.windows[-2:]])
                    and recover.signal(self.readings[self.carrying.h])[0] == "loaded"
                ):
                    self.check_window(i, rgb)
        if i in self.sweep_views and self.record["program"] == "pull+sweep":
            f = self.record["features"][1]
            where = contact.localize(self.appearance, rgb, lens, odom, f)
            self.sweep_views[i] = where
            self.log.append(
                {
                    "tick": i,
                    "event": "sweep_view",
                    "estimate": where.tolist() if where is not None else None,
                }
            )
            update = contact.sweep_target(
                self.cmd, i, [v for k, v in self.sweep_views.items() if k <= i], f
            )
            if update:
                self.log.append(update)
        if key == "end" and self.record["program"] == "pull+sweep":
            self.before = contact.localize(self.appearance, rgb, lens, odom, self.record["features"][1])
        count = len(self.planner.history)
        delta = super().step(i, odom, q, rgb, lens)
        if self.use_loaded and not self.halted:
            item = self.base.policy
            if self.mark and self.mark[0] == i and item is self.mark[1]:
                hit = landmark.locate(rgb, lens.K, *odom.camera(lens), self.mark[3])
                adjusted = landmark.prepare(self.cmd, i, item, odom, landmark.agreed(self.mark[2], hit))
                self.mark = None
                if adjusted:
                    self.log.append(adjusted)
            update = landmark.aim(self.cmd, i, item, odom, q) if self.use_feedback else None
            if update is None:
                update = grip.tip_clearance(self.cmd, i, item, odom, q)
            if update:
                self.log.append(update)
        if self.use_reach and not self.halted:
            update = grip.stage_entry(self.cmd, i, self.base.policy, odom, q)
            if update:
                self.log.append(update)
            update = grip.carry_clear(self.cmd, i, self.base.policy, odom)
            if update:
                self.log.append(update)
        if self.two_hands and not self.halted:
            p = self.base.policy
            hold = pair.pair_contact(self.cmd, i, p, odom)
            if hold is not None:
                self.palms = hold
            adjustment = pair.approach_plane(self.cmd, i, p, odom, self.palms)
            if adjustment:
                self.log.append(adjustment)
        if (
            i in self.sweep_views
            and self.record["program"] == "pull+sweep"
            and self.log
            and self.log[-1].get("event") == "center_pass"
            and any(r.get("event") == "sweep_remeasure" and r["tick"] == i for r in self.log[-3:])
        ):
            update = contact.sweep_residual(
                self.cmd, i, odom, self.record["features"][1], np.asarray(self.log[-1]["shift"])
            )
            if update:
                self.log.append(update)
        p = self.base.policy
        if isinstance(p, recover.Recovery) and p.stopped and self.withdraw_at is None:
            self.withdraw_at = len(self.cmd.ref) - 1
        if self.withdraw_at == i:
            self.withdraw_at = None
            self.maybe_recover(i, odom, "withdraw")
        elif len(self.planner.history) > count and key in (
            "end",
            "contact",
            "boundary",
            "lift",
            "opening",
            "approach",
            "tray_entry",
            "extraction",
        ):
            last = self.planner.history[-1]
            if last["executed"] in ("hold", "finish", "withdraw") and (
                last["answer"]["verdict"] != "achieved" or self.planner.remaining
            ):
                self.maybe_recover(i, odom, key)
        return delta

    def maybe_recover(self, i, odom, reason):
        if self.nrecover >= 3 or self.remaining(i) < 120 or self.leg >= 4:
            return
        op = self.record["program"]
        can_correct = (
            op in ("draw", "pull+sweep")
            and hasattr(self, "hook_error")
            and not (self.repulled or self.adjusted)
        )
        can_scan = self.remaining(i) > 550 and (
            self.multi
            or op in ("sequence", "pinch", "covered", "swing", "extract", "draw", "sweep", "pull+sweep")
            or (
                op not in ("push", "kick", "strike", "press", "cross", "tread")
                and any(g["skill"] in ("acquire", "place", "open", "close") for g in self.planner.remaining)
            )
        )
        if not (can_correct or can_scan):
            return
        try:
            bridge.require_support(self.cmd, i, odom)
            if self.unsafe_to_release(i):
                raise ValueError("hand may still be carrying")
            wait = bridge.attach(self.cmd, i, motion.dwell(self.cmd, i, 14), self.horizon, f"pause{i}")
        except ValueError as e:
            self.log.append({"tick": i, "event": "blocked", "reason": str(e), "hands": self.hand_state(i)})
            return
        self.nrecover += 1
        self.prior = self.record
        self.missed = self.cmd, i
        self.scan_allowed = can_scan
        self.direct = can_correct
        self.reason = reason
        self.switch(policy.Runner(wait, log_stages=False))
        self.record = {"program": "inspect", "route": "local"}
        self.checkpoint(i + 14, "recovery", REVIEW)
        self.log.append({"tick": i, "event": "inspect_again", "after": op, "reason": reason})

    def review(self, i, check, odom, lens, rgb, q, retry):
        if check["key"] == "loaded_look":
            self.look_loaded(i, odom, rgb)
            return
        if check["key"] == "receiver":
            self.inspect_receiver(i, odom, rgb)
            return
        if check["key"] == "mouth":
            self.verify_mouth(i, odom, lens, rgb)
            return
        if check["key"] == "rim":
            self.check_rim(i, odom, rgb)
            return
        if self.use_guard and check["key"] == "lift":
            p = self.base.policy
            conflict = custody.conflict(p, self.digits[p.h], self.first_hold, odom, lens, rgb)
            self.first_hold = None
            if conflict:
                self.log.append(dict(tick=i, event="single_digit", **conflict))
                attempt = custody.retry(self.base, i, self.horizon)
                choices = {}
                if attempt is not None:
                    choices["clear_jam"] = (
                        "Disengage the isolated finger. Reacquire the source in two views and try a changed grip once."
                    )
                choices["hold"] = (
                    "Keep the current posture if the source is occluded or the hand could be carrying."
                )
                ans = self.planner.propose(
                    self.nscan + i, rgb, "Check for a jam before attempting a transfer.", choices, conflict
                )
                action = ans["action"]
                detail = {}
                if action == "clear_jam":
                    self.base = attempt
                    self.schedule()
                    detail["next_lift"] = at(self.cmd, "lift") + self.nscan
                else:
                    motion.stop(self.cmd, i)
                    self.pending.clear()
                    self.early.clear()
                    self.halted = True
                self.log_decision(i, "lift", ans, action, detail)
                return
        if check["key"] == "recovery":
            self.recovery(i, odom, lens, rgb)
        elif check["key"] == "local_dispatch":
            self.dispatch_local(i, odom, rgb)
        else:
            if self.use_feedback and check["key"] == "approach":
                source = self.base.policy.f
            super().review(i, check, odom, lens, rgb, q, retry)
            if (
                self.use_feedback
                and check["key"] == "approach"
                and self.planner.history[-1]["executed"] in ("grasp", "reaim")
            ):
                item = self.base.policy
                hit = landmark.locate(rgb, lens.K, *odom.camera(lens), source)
                if hit is not None and "preshape" in self.cmd.phases:
                    j = at(self.cmd, "preshape")
                    self.mark = (j, item, hit, source)
                    self.base.looks.add(j)
                else:
                    update = grip.outside_arc(self.cmd, i, item, odom)
                    if update:
                        self.log.append(update)
            if (
                self.use_loaded
                and check["key"] == "lift"
                and self.planner.history[-1]["executed"] == "transfer"
                and "extract" in self.cmd.phases
                and receiver.needs_view(self.base.policy, rgb.shape)
            ):
                self.checkpoint(
                    at(self.cmd, "extract"),
                    "loaded_look",
                    "Check the receiving area before moving the load.",
                )
            if (
                self.use_servo
                and check["key"] == "lift"
                and self.planner.history[-1]["executed"] == "transfer"
            ):
                correction = raised_surface(self.cmd, i, self.base.policy, odom)
                if correction:
                    self.log.append(correction)
            if (
                self.use_access
                and check["key"] == "opening"
                and self.repulled
                and self.record.get("program") == "pull+sweep"
                and not self.record.get("clearance")
                and self.planner.history[-1]["executed"] in ("sweep", "replan_sweep")
            ):
                try:
                    changed = contact.leave_clearance(self.cmd, i, self.record["features"][1])
                    if changed:
                        self.record["clearance"] = True
                        self.log.append(changed)
                        peak = at(self.cmd, "cross_above")
                        self.sweep_views = {peak + dt: None for dt in (-32, -16, -8, 0, 10, 24, 38)}
                        self.base.looks.update(self.sweep_views)
                except FAILURES as exc:
                    self.log.append({"event": "clearance_skipped", "tick": i, "reason": str(exc)})

    def look_loaded(self, i, odom, rgb):
        opts = {}
        evidence = {"reason": "Destination was clipped or covered. No confirmed opening for release."}
        p = self.base.policy
        try:
            moved, ids, frame, meta = receiver.turn(self.cmd, i, odom, p, self.horizon)
            opts["check_receiver"] = (
                "Keep the item held. Turn the body and use three views to inspect the receiving area before releasing."
            )
            evidence.update(meta)
        except FAILURES as exc:
            evidence["blocked"] = str(exc)
        opts["hold"] = "Keep holding in double support if the turn is obstructed or the load is uncertain."
        evidence["hand"] = self.hand_state(i)
        ans = self.planner.propose(
            i + self.nscan,
            rgb,
            "A clipped or covered receiver is unsafe for direct release. Verify the next action.",
            opts,
            evidence,
        )
        action = ans["action"]
        detail = {}
        if action == "check_receiver":
            self.carrying = p
            self.switch(policy.Runner(moved, log_stages=False))
            self.record = {"program": "loaded_view", "route": "local"}
            self.rescan = bridge.LocalScan(self.planner, i, ids, frame)
            self.base.looks.update(self.rescan.samples)
            self.checkpoint(len(moved.ref) - 1, "receiver", "Check destination access.")
            detail.update(meta)
        else:
            motion.stop(self.cmd, i)
            self.pending.clear()
            self.early.clear()
            self.halted = True
        self.log_decision(i, "loaded_look", ans, action, detail)

    def inspect_receiver(self, i, odom, rgb):
        info = receiver.locate(self.rescan, self.nscan, self.carrying.f)
        info["hand"] = self.hand_state(i)
        choices = {}
        try:
            face = info["surface"]
            if face["fill"] < 0.42 or face["pixels"] < 1100:
                raise ValueError("no solid top surface")
            pad = pedal.find(self.rescan.dest, face)
            info["floor_projection"] = pad
            if recover.signal(self.readings[self.carrying.h])[0] != "loaded":
                raise ValueError("loss of grip on turn")
            moved, meta = pedal.step(
                self.cmd,
                i,
                odom,
                self.rescan.frame,
                pad,
                self.carrying,
                policy.library(self.bank)["tread"]["params"],
                self.horizon,
            )
            info["motion"] = meta
            choices["press_and_check"] = (
                "Keep hold. Approach the low projecting pad with the selected foot, press and verify the lid."
            )
        except FAILURES as e:
            info["rejected"] = str(e)
        choices["hold"] = (
            "Maintain double support and keep the object in hand if no reachable actuator can be confirmed."
        )
        save(self.rescan.dest / "receiver.json", info)
        self.log.append(dict(tick=i, event="receiver_survey", **info))
        evidence = pedal.evidence(info)
        ans = self.planner.propose(
            i + self.nscan,
            rgb,
            "The receiving surface appears covered. Evaluate only whether to press the low pad. A pad measured consistently across multiple RGB views can be used even when small in the full image. If the hand is still carrying and a verified motion exists, press and observe before attempting placement. Hold if obstructed or the item is lost.",
            choices,
            evidence,
        )
        action = ans["action"]
        detail = {}
        if action == "press_and_check":
            self.survey = self.rescan
            self.receiver_face = face
            self.switch(policy.Runner(moved))
            self.record = {"program": "carried_press", "route": "local"}
            self.pad_update = pedal.correction_clock(moved, i, self.survey.frame, pad, self.carrying)
            self.close_face = self.survey.frame.feature(face)
            self.close_pad = self.survey.frame.feature(pad)
            self.pad_views = {}
            if self.pad_update and self.use_feedback:
                self.pad_views = dict.fromkeys(
                    j for j in range(self.pad_update[0] - 14, self.pad_update[0] + 1, 7) if j > i
                )
                self.base.looks.update(self.pad_views)
                self.contact_views = pedal.witness_clock(moved, self.pad_update[0], self.pad_update[2])
                self.base.looks.update(self.contact_views)
                prepared = delivery.hover(moved, i, self.pad_update[0], face, pad, self.carrying)
                self.windows = []
                self.hovering = bool(prepared)
                if prepared:
                    self.log.append(prepared)
            self.checkpoint(len(moved.ref) - 1, "mouth", "Verify the opening.")
            detail.update(meta)
        else:
            self.halted = True
        self.log_decision(i, "receiver", ans, action, detail)

    def check_window(self, i, rgb):
        proofs = [r["surface_change"] for r in self.windows[-2:]]
        evidence = {
            "hand": self.hand_state(i),
            "interior_contrast": proofs,
            "grip_inside_projected_opening": True,
        }
        options = {
            "release": "The opening is visible. Release the item now and finish the step.",
            "hold": "Keep holding the item and finish the step if the lid is in the way.",
        }
        ans = self.planner.propose(
            i + self.nscan,
            rgb,
            "Look at the bottom image. Only if the lid is raised to reveal an opening, release while the pad is pressed. The hand is already above the measured opening and can obscure part of it.",
            options,
            evidence,
        )
        self.hovering = False
        action = ans["action"]
        if action == "release":
            delivery.release_during_step(self.cmd, i, self.carrying)
            self.pending.clear()
            self.record = {"program": "finish_step", "route": "local"}
            self.checkpoint(len(self.cmd.ref) - 1, "end", "Did the item enter the opening?")
        self.log_decision(i, "visible_opening", ans, action, {"overlap_views": 2})

    def verify_mouth(self, i, odom, lens, rgb):
        proofs = [self.first_open, delivery.witness(self.survey, self.receiver_face, odom, lens, rgb)]
        info = {"hand": self.hand_state(i), "surface_change": proofs}
        options = {}
        try:
            if not delivery.exposed(proofs):
                raise ValueError("no consistent view of the cavity")
            if recover.signal(self.readings[self.carrying.h])[0] != "loaded":
                raise ValueError("uncertain retention after press")
            next_cmd, meta = delivery.move_above(
                self.cmd, i, odom, self.survey, self.receiver_face, self.carrying, self.horizon
            )
            options["over_opening"] = (
                "The lid is visibly upright and interior exposed. Keep pressure on the pedal and guide the held item above the opening."
            )
            info["motion"] = meta
        except FAILURES as exc:
            info["rejected"] = str(exc)
        options["hold"] = "Keep the grip closed if no open cavity is visible or the hand is empty."
        self.log.append(dict(tick=i, event="held_press", **info))
        ans = self.planner.propose(
            i + self.nscan,
            rgb,
            "Check the receiver in the bottom picture only. A raised lid stands behind the newly exposed cavity. Do not release yet.",
            options,
            info,
        )
        action = ans["action"]
        if action == "over_opening":
            self.switch(policy.Runner(next_cmd))
            self.record = {"program": "bring_over", "route": "local"}
            self.rim_trims = 0
            self.checkpoint(len(next_cmd.ref) - 1, "rim", "Verify the object pose before uncaging.")
        else:
            self.halted = True
        self.log_decision(i, "mouth", ans, action, {})

    def check_rim(self, i, odom, rgb):
        load = self.carrying
        face = self.receiver_face
        site = delivery.grasp_site(odom.poses, load)
        desired = delivery.goal(self.survey, face, load)
        good, diff = delivery.over_mouth(site, desired, face, self.survey.frame.yaw + face["angle"], load)
        info = {
            "hand": self.hand_state(i),
            "over_opening": good,
            "remaining_mm": np.rint(diff * 1000).astype(int).tolist(),
        }
        options = {}
        try:
            if recover.signal(self.readings[load.h])[0] != "loaded":
                raise ValueError("uncertain grip at rim")
            if good:
                next_cmd = delivery.open_hand(self.cmd, i, load, self.horizon)
                options["release"] = (
                    "The grip is above the measured opening. Open the digits and keep the foot planted."
                )
            elif self.rim_trims < 2:
                next_cmd, _ = delivery.trim(self.cmd, i, load, diff, self.horizon)
                options["align_release"] = "Correct the measured offset while holding, and check again."
        except FAILURES as exc:
            info["blocked"] = str(exc)
        options["hold"] = "Maintain the grip if the destination is blocked or the object has slipped."
        ans = self.planner.propose(
            i + self.nscan,
            rgb,
            "The lid was verified open. Is the item still over the receiver? The wrist may obscure the opening. Use the measured offset.",
            options,
            info,
        )
        action = ans["action"]
        if action == "hold":
            self.halted = True
        else:
            self.switch(policy.Runner(next_cmd))
            if action == "align_release":
                self.rim_trims += 1
                self.checkpoint(len(next_cmd.ref) - 1, "rim", "Verify after wrist alignment.")
            else:
                self.checkpoint(
                    len(next_cmd.ref) - 1, "end", "Is the item visible inside the open receptacle?"
                )
        self.log_decision(i, "rim", ans, action, {"residual_m": diff.tolist()})

    def scan_candidate(self, i, odom, angle=None):
        template, ids = new_angle(angle) if angle is not None else scan_cmd()
        frame = bridge.require_support(self.cmd, i, odom)
        tr = bridge.compile_local(
            self.cmd,
            i,
            odom,
            policy.Runner(template, log_stages=False),
            {"program": "scan", "route": "local"},
            self.horizon,
            f"view{i}",
            loaded=self.unsafe_to_release(i),
        )
        if self.horizon - len(tr.runner.cmd.ref) < 260:
            raise ValueError("no time for contact after new images")
        return tr, ids, frame

    def start_scan(self, i, candidate, detail):
        tr, ids, frame = candidate
        self.switch(tr.runner)
        self.record = tr.record
        self.rescan = bridge.LocalScan(self.planner, i + tr.info["bridge_ticks"], ids, frame)
        self.base.looks.update(self.rescan.samples)
        self.checkpoint(len(self.cmd.ref) - 1, "local_dispatch", CHECK)
        self.regions = {}
        self.last_proposal = None
        detail.update(continuation=tr.info, scan_ticks=sorted(self.nscan + k for k in self.rescan.samples))

    def log_decision(self, i, key, ans, action, detail):
        pending = preserve_pending(self.planner.remaining, ans["remaining"])
        event = self.planner.commit(action, detail)
        self.planner.remaining = event["remaining"] = pending
        save(self.planner.out / "timeline.json", self.planner.history)
        self.log.append(
            dict(
                tick=i,
                event="agent",
                check=key,
                proposed=ans["action"],
                executed=action,
                verdict=ans["verdict"],
                image_sha256=event["camera_sha256"],
                **detail,
            )
        )

    def recovery(self, i, odom, lens, rgb):
        options, compiled, rejected = {}, {}, {}
        evidence = {
            "after": self.prior["program"],
            "gate": self.reason,
            "hands": self.hand_state(i),
            "previous_observation": self.planner.history[-1]["answer"].get("observation", ""),
            "compiled": compiled,
            "rejected": rejected,
        }
        if self.direct:
            cmd, k = self.missed
            feat = self.prior["features"]
            f = feat[0] if isinstance(feat, list) else feat
            try:
                bridge.require_support(self.cmd, i, odom)
                if self.unsafe_to_release(i):
                    raise ValueError("hand may still be carrying")
                cue = gap_evidence(rgb, lens.K, *odom.camera(lens), f)
                evidence["rim"] = cue
                travel = contact.front_position(rgb, lens, odom, f)
                if travel is not None:
                    evidence["lip_offset_mm"] = round(travel * 1000)
                if (
                    travel is None
                    or travel > max(0.059, 0.56 * f["width"])
                    or (
                        cue.get("separate_transverse_edges")
                        and cue["rim_spacing_mm"] > max(105, 1000 * f["width"])
                    )
                ):
                    raise ValueError("possible open cavity")
                tail, shift = contact.hook_adjustment(cmd, k, f, self.hook_error)
                tail.phases = {"correction": [0, (len(tail.ref) - 1) * DT]}
                joined = bridge.attach(self.cmd, i, tail, self.horizon, f"hook{i}")
                options["adjust_pull"] = "Re-aim the hook using fingertip feedback, pull once, and inspect."
                compiled["adjust_pull"] = {
                    "seconds": round((len(tail.ref) - 1) * DT, 2),
                    "tip_mm": np.rint(self.hook_error * 1000).astype(int).tolist(),
                    "change_mm": np.rint(shift * 1000).astype(int).tolist(),
                }
            except FAILURES as exc:
                rejected["adjust_pull"] = str(exc)[:120]
        if (
            self.before is not None
            and self.prior["program"] == "pull+sweep"
            and hasattr(self, "pass_error")
            and not self.swept_again
        ):
            try:
                grip, item = self.prior["features"]
                now = contact.localize(self.appearance, rgb, lens, odom, item)
                travel = contact.front_position(rgb, lens, odom, grip)
                origin = bridge.require_support(self.cmd, i, odom).origin
                if self.unsafe_to_release(i) or now is None or np.linalg.norm(now - self.before) > 0.023:
                    raise ValueError("no stable empty-handed source match")
                if travel is None or travel < max(0.066, item["width"]):
                    raise ValueError("no evidence of displaced lip")
                evidence["source_distance_mm"] = round(np.linalg.norm((now - origin)[:2]) * 1000)
                if np.linalg.norm((now - origin)[:2]) > 0.70:
                    raise ValueError("measured source needs a new step")
                pass_tail, pass_shift = contact.correct_pass(*self.missed, item, self.pass_error, now)
                moved = bridge.attach(self.cmd, i, pass_tail, self.horizon, f"pass{i}")
                options["push_on"] = (
                    "Correct the hand path and sweep the matched object into the open cavity."
                )
                compiled["push_on"] = {
                    "seconds": round((len(pass_tail.ref) - 1) * DT, 2),
                    "change_mm": np.rint(pass_shift * 1000).astype(int).tolist(),
                }
            except FAILURES as exc:
                rejected["push_on"] = str(exc)[:120]
        if self.scan_allowed:
            try:
                scan = self.scan_candidate(i, odom)
                compiled["scan_here"] = {"seconds": round(scan[0].info["ticks"] * DT, 2)}
                options["scan_here"] = (
                    "Clear empty hands and take three head-camera views from here. Locate prerequisites and compile a new approach."
                )
            except FAILURES as exc:
                rejected["scan_here"] = str(exc)[:120]
        options["hold"] = "Maintain balance if no safe progress is possible or already done."
        ans = self.planner.propose(i + self.nscan, rgb, REVIEW, options, evidence)
        action = ans["action"]
        detail = {"compiled": list(compiled), "rejected": rejected}
        if action == "adjust_pull":
            self.adjusted = True
            self.switch(policy.Runner(joined, log_stages=False))
            self.record = {"program": "draw", "features": f, "route": "contact"}
            self.checkpoint(
                len(self.cmd.ref) - 1, "end", "Is a usable cavity now visible after the corrected pull?"
            )
            detail.update(continuation={"ticks": len(tail.ref) - 1}, hook_delta_m=shift.tolist())
        elif action == "push_on":
            self.swept_again = True
            self.switch(policy.Runner(moved, log_stages=False))
            self.record = {"program": "corrected_pass", "route": "local"}
            self.checkpoint(
                len(self.cmd.ref) - 1, "end", "Is the item visibly inside the receiving cavity?"
            )
            detail.update(continuation={"ticks": len(pass_tail.ref) - 1}, shift=pass_shift.tolist())
        elif action == "scan_here":
            self.feedback = []
            self.explored.clear()
            self.start_scan(i, scan, detail)
        else:
            self.halted = True
        self.log_decision(i, "recovery", ans, action, detail)

    def dispatch(self, i, rgb):
        if not self.use_access:
            return super().dispatch(i, rgb)
        self.dispatch_local(i, None, rgb, global_scan=True)

    def dispatch_local(self, i, odom, rgb, *, global_scan=False):
        session = Session(self.rescan, len(self.feedback), self.nscan)
        menu = PocketMenu(self, i, session) if global_scan else LocalMenu(self, i, session, odom)
        previous_skill = self.record if global_scan else self.prior
        previous = self.feedback[-1]["action"] if self.feedback else ""
        intent = self.last_proposal
        try:
            if (
                intent is None
                or previous == "revise"
                or (global_scan and previous in ("look_high", "look_low"))
            ):
                intent = session.propose(
                    self.planner, self.recall, previous_skill["program"], self.feedback
                )
            self.last_proposal = intent
            regions = session.locate(intent, self.recall, focused=previous == "focus", prior=self.regions)
            self.regions = {k: hints[0]["box"] for k, hints in regions.items() if hints}
            menu.build(intent, regions)
        except FAILURES as exc:
            menu.reject("perception", exc)
        if self.use_access:
            for name, (_, _, record) in list(menu.ready.items()):
                if repeated(name, record, self.tried):
                    del menu.ready[name]
                    menu.sources.pop(name, None)
                    menu.reject(
                        name, "same contact already attempted without a new method or a measured change"
                    )
        options = {k: v[0] for k, v in menu.ready.items()}
        scans = {}
        for action, desc in self.observation_options(i).items():
            if not global_scan and action in ("look_high", "look_low"):
                try:
                    scans[action] = self.scan_candidate(i, odom, -12 if action == "look_high" else 14)
                except FAILURES as exc:
                    menu.reject(action, exc)
                    continue
            options[action] = desc
        options["hold"] = "No safe progress is available within the time budget. Maintain balance."
        evidence = {
            "last_skill": previous_skill["program"],
            "proposal": intent,
            "measured": menu.evidence,
            "compiled": menu.sources,
            "rejected": menu.reasons[:6],
            "previous_feedback": deepcopy(self.feedback),
            "scan_ticks": sorted(self.nscan + j for j in self.rescan.samples),
        }
        save(session.dest / "feasibility.json", evidence)
        ans = self.planner.propose(i + self.nscan, rgb, CHECK, options, evidence)
        action = ans["action"]
        detail = {"attempt": len(self.feedback) + 1, "compiled": list(menu.ready)}
        if action in menu.ready:
            _, nxt, rec = menu.ready[action]
            save(self.rescan.dest / "skill.json", rec)
            if self.use_access and rec["program"] == "pull+sweep":
                source = self.rescan.frames[0]["image"]
                self.appearance = contact.signature(
                    np.asarray(Image.open(self.rescan.dest / source)), rec["features"][1]["box"]
                )
            self.switch(nxt)
            self.leg += 1
            self.leg_start = i
            self.record = rec
            self.tried.append((action, deepcopy(rec)))
            self.repulled = self.swept_again = self.reframed = False
            self.looked.clear()
            if not global_scan:
                self.multi = False
            self.schedule()
            if global_scan:
                detail.update(leg=self.leg, program=rec["program"], method=menu.sources[action]["method"])
            else:
                detail.update(leg=self.leg, **menu.sources[action])
            self.feedback = []
            self.explored.clear()
            self.regions = {}
            self.last_proposal = None
        elif action != "hold":
            if global_scan:
                try:
                    self.observe_again(i, action, detail)
                except FAILURES as exc:
                    detail["rejected"] = str(exc)[:140]
                    action = "hold"
            elif action in scans:
                self.start_scan(i, scans[action], detail)
            else:
                wait = bridge.attach(
                    self.cmd, i, motion.dwell(self.cmd, i, 14), self.horizon, f"recheck{i}"
                )
                self.base.cmd = wait
                self.checkpoint(i + 14, "local_dispatch", CHECK)
                detail["inserted"] = 14
            self.feedback.append(
                {
                    "action": action,
                    "failures": menu.reasons[:4],
                    "proposed": intent and intent["need"],
                    "observation": ans.get("observation", ""),
                }
            )
            self.explored.add(action)
        if action == "hold":
            if global_scan:
                motion.stop(self.cmd, i)
                self.pending.clear()
            self.halted = True
            if menu.reasons and not menu.ready:
                detail["rejected"] = menu.reasons[-1]["reason"]
        self.log_decision(i, "rescan" if global_scan else "local_dispatch", ans, action, detail)
