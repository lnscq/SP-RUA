"""Receding-horizon execution over the frozen relative, contact and segmented motion libraries."""

from copy import deepcopy

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from s2b.agent import save
from s2b.experience import policy, recover, sequence
from s2b.experience.coupling import at
from s2b.experience.measure import FAILURES
from s2b.onboard.reflect import read
from s2b.sim import Command

from . import chain, motion
from .agent import Geometry, Planner


class Supervisor:
    """The single owner of the remaining skill plan. No world, checker, pose labels or task ID."""

    planner_type = Planner

    def __init__(
        self, runner, record, packet, dest, bank, memory, nscan, limit, *, replay=None, mode="agent"
    ):
        self.bank, self.memory = bank, memory
        self.base = runner
        self.record = record
        self.nscan = nscan
        self.horizon = limit - nscan
        self.mode = mode
        self.rescan = None
        self.leg = 0
        self.leg_start = 0
        self.planner = (self.planner_type if mode == "agent" else Geometry)(
            read(packet / "observation.json")["instruction"],
            dest / "agent",
            limit,
            replay,
        )
        self.last = -1
        self.pending = {}
        self.early = {}
        self.looked = set()
        self.repulled = False
        self.swept_again = False
        self.reframed = False
        self.halted = False
        self.multi = False
        self.log = []
        self.open(packet, dest)
        self.schedule()

    @property
    def cmd(self):
        return self.base.cmd

    @property
    def changes(self):
        return sorted(self.log + self.base.changes, key=lambda row: row.get("tick", -1))

    def open(self, packet, dest):
        op = self.record["program"]
        choices = {
            "begin": f"Start the first stage of the available {op} skill. Inspect the result before the next."
        }
        info = {"skill": op}
        candidate = opener = None
        source = (
            dest if self.planner.replay is None else self.planner.replay.parent
        ) / "baseline/intent.json"
        moves = read(source)["moves"] if source.exists() else []
        if self.record["route"] == "sequence":
            candidate = motion.visible_drop(packet, moves, self.bank, self.memory)
            if candidate is None:
                opener = chain.opening_candidate(
                    packet, source.parent.parent, moves, self.bank, self.memory
                )
                if opener and len(opener[0].cmd.ref) + 550 < self.horizon:
                    choices["access"] = (
                        "Open the observed mechanism before reaching inside. Use only for a closed destination or source."
                    )
                    info.update(mechanism=opener[1]["program"], handle=opener[2])
        if candidate is not None and len(candidate[0].cmd.ref) < self.horizon:
            choices["local_pick"] = (
                "Use a geometry-guided upright grasp followed by a drop into an open receiver as the first subtask."
            )
            info.update(object=moves[0]["part"], receiver=moves[0]["destination"])
        if op == "pull+sweep":
            choices["begin"] = (
                "Open the sliding mechanism. Recheck before sweeping the object into the opening."
            )
        if op in ("pinch", "covered"):
            choices["begin"] = "Approach the upright object. Check its current position before grasping."
        ans = self.planner.propose(
            0,
            np.asarray(Image.open(packet / "rgb_0000.png")),
            "Plan ordered subgoals",
            choices,
            info,
        )
        chosen = ans["action"]
        if chosen == "local_pick" and (
            self.mode == "geometry"
            or (ans["remaining"] and ans["remaining"][0]["skill"] in ("acquire", "place"))
        ):
            self.multi = True
            self.base, self.record = candidate
            save(dest / "first_skill.json", self.record)
        elif chosen == "access":
            self.multi = True
            self.base, self.record = opener[:2]
            save(dest / "first_skill.json", self.record)
        else:
            chosen = "begin"
        self.planner.commit(chosen, {"program": self.record["program"]})

    def checkpoint(self, i, key, kind, **kwargs):
        if self.last < i < min(len(self.cmd.ref), self.horizon):
            self.pending[i] = dict(key=key, kind=kind, **kwargs)

    def schedule(self):
        self.pending.clear()
        self.early.clear()
        cmd = self.cmd
        p = self.base.policy
        end = len(cmd.ref) - 1
        if isinstance(p, recover.Recovery):
            if p.stopped:
                return
            if not p.retry:
                a = at(cmd, "approach")
                self.checkpoint(
                    a,
                    "approach",
                    "Is the original grasp site still valid after approaching, before hand entry?",
                )
                self.early[a - 14] = p.f
            self.early[at(cmd, "lift") - 12] = p.f
            self.checkpoint(
                at(cmd, "lift"),
                "lift",
                "Was the target acquired and lifted? Check the grasp before carrying.",
            )
            self.checkpoint(
                at(cmd, "position"),
                "position",
                "Has the held item reached the receiver? Check before opening fingers.",
            )
            self.checkpoint(
                end,
                "end",
                "Is the item visibly settled at the intended destination after withdrawal?",
            )
        elif self.multi and self.record["program"] in ("draw", "swing"):
            self.checkpoint(
                end,
                "end",
                "Is there visible access through the mechanism you tried to open? Is any further work needed?",
            )
        elif self.record["program"] == "pull+sweep":
            d = at(cmd, "clear_grip")
            self.early[d - 14] = self.record["features"][1]
            self.checkpoint(
                d,
                "opening",
                "Is there now a pulled-out open cavity below the object? Distinguish a protruding handle from an open drawer.",
            )
            self.early[end - 14] = self.record["features"][1]
            self.checkpoint(end, "end", "Is the displaced object now inside the opened receiver?")
        elif isinstance(p, sequence.Stage):
            # The grasping channel is also used for hooks and switches. Never assume it denotes a pickup.
            for j, e in enumerate(p.events[:5]):
                a, b = e["start"], e["finish"]
                if a + 135 < b:
                    self.checkpoint(
                        a + 134,
                        "contact",
                        "What visible effect did this contact have? If a pickup was intended, is the object held?",
                        index=j,
                    )
                self.checkpoint(
                    min(b + 30, end - 1),
                    "boundary",
                    "Check the visible result after this interaction. Which prerequisite is still unsatisfied?",
                    index=j,
                )
            self.checkpoint(
                end,
                "end",
                "Check which final effects are visible. Retain all unresolved goals.",
            )
        else:
            self.checkpoint(
                end,
                "end",
                "Check which final effects are visible. Retain all unresolved goals.",
            )

    def committed(self, i):
        # The 9-step lookahead must not start an unapproved transfer. Do not clip a dynamic
        # walking step at a diagnostic contact sample.
        future = [k for k, v in self.pending.items() if k > i and v["key"] not in ("contact", "boundary")]
        end = min(future, default=len(self.cmd.ref) - 1) + 1
        return Command(self.cmd.ref[:end], self.cmd.fingers[:end], self.cmd.hold[:end])

    def needs_image(self, i):
        return i > self.last and (i in self.pending or i in self.early or self.base.needs_image(i))

    def remaining(self, i):
        return self.horizon - i

    def can_insert(self, n):
        return len(self.cmd.ref) + n <= self.horizon

    def step(self, i, odom, q, rgb, lens):
        if i <= self.last:
            return [[0.0] * 3, [0.0] * 3]
        if self.needs_image(i) and rgb is None:
            raise ValueError("missing checkpoint camera frame")
        self.last = i
        if self.halted:
            return [[0.0] * 3, [0.0] * 3]
        if self.rescan is not None and i in self.rescan.samples:
            self.rescan.capture(i, odom, lens, rgb)
        if (
            self.record["program"] in ("pull+sweep", "draw")
            and "engage" in self.cmd.phases
            and i == at(self.cmd, "engage")
        ):
            f = self.record["features"]
            self.hook_error = motion.tip_residual(self.cmd, odom, f[0] if isinstance(f, list) else f)
        sweeping = self.rescan is None and self.record["program"] == "pull+sweep"
        if sweeping and i == at(self.cmd, "cross_above"):
            move = motion.center_pass(self.cmd, i, odom, self.record["features"][1])
            self.log.append({"tick": i, "event": "center_pass", "shift": move.tolist()})
        if sweeping and i == at(self.cmd, "lower") - 20:
            move = motion.lateral_trim(self.cmd, i, odom, self.record["features"][1])
            self.log.append({"tick": i, "event": "lateral_trim", "shift": move.tolist()})
        if sweeping and i == at(self.cmd, "lower"):
            self.pass_error = motion.tip_residual(
                self.cmd, odom, self.record["features"][1], ("lower", "slide")
            )
        review = self.pending.pop(i, None)
        if i in self.early:
            if (
                "lift" in self.cmd.phases
                and i == at(self.cmd, "lift") - 12
                and isinstance(self.base.policy, recover.Recovery)
            ):
                self.early.pop(i)
                self.source_view = motion.observe(self.base.policy.f, odom, lens, rgb, 0.04)
            else:
                self.first = motion.observe(self.early.pop(i), odom, lens, rgb)
        p = self.base.policy
        retry = None
        if (
            review
            and review["key"] == "lift"
            and not p.retry
            and self.can_insert(i + recover.OPEN - at(self.cmd, "inspect"))
        ):
            retry = deepcopy(self.base)
        delta = self.base.step(i, odom, q, rgb, lens)
        if review:
            self.review(i, review, odom, lens, rgb, q, retry)
        if isinstance(self.base.policy, recover.Recovery) and self.base.policy.stopped:
            self.pending.clear()
        return delta

    def pause(self, i, review, n):
        cmd = self.cmd
        extra = motion.insert(cmd, i, motion.dwell(cmd, i, n), f"reobserve_{i}")
        self.looked.add(review["key"])
        self.pending = {k + extra: v for k, v in self.pending.items()}
        self.early = {k + extra: v for k, v in self.early.items()}
        self.base.looks.update(k + extra for k in list(self.base.looks) if k > i)
        self.checkpoint(i + extra, **review)
        return {"inserted": extra, "until_tick": self.nscan + i + extra}

    def retry_grasp(self, i, retry, odom, q, rgb, lens):
        # The rejected branch may already have withdrawn. Generate the alternative
        # from the exact same prefix, never stepping the tracker, physics or clock twice.
        ctrl = retry.policy
        ctrl.options = dict(
            ctrl.options,
            retry=True,
            confidence=0.64,
            forward=0.22,
            inward=0.17,
            height=-0.35,
        )
        retry.step(i, odom, q, rgb, lens)
        if not ctrl.retry:
            raise ValueError("unexpected retention")
        self.base = retry
        self.schedule()
        return {"next_lift": self.nscan + at(self.cmd, "lift"), "requires_two_views": True}

    def review(self, i, check, odom, lens, rgb, q, retry):
        cmd = self.cmd
        p = self.base.policy
        key = check["key"]
        stable = motion.stable(cmd, i)
        detail = {}
        evidence = {}
        shift = fit = None
        options = {}
        if key in ("approach", "opening"):
            f = p.f if key == "approach" else self.record["features"][1]
            fit = motion.observe(f, odom, lens, rgb)
            evidence, shift = motion.displacement(f, self.first, fit)
            self.first = fit
        if key == "approach":
            options["grasp"] = "Use current grasp skill with its small local visual correction."
            if shift is not None:
                evidence["old_grasp_site"] = "invalid, calibrated shift exceeds local correction"
                options.pop("grasp")
                options["hold"] = (
                    "Remain in double support if the detected object is unrelated or not accessible."
                )
                options["reaim"] = (
                    "Two views indicate a large target shift. Move the wrist to the new measured site before closing."
                )
        elif key == "lift":
            state, load = recover.signal(p.samples)
            evidence.update(
                hand=["left", "right"][p.h],
                resistance=state,
                median_error=round(load, 5),
            )
            wr = odom.poses[p.h + 2]
            tip = wr[:3] + Rotation.from_quat(wr[3:], scalar_first=True).apply(p.offset())
            fresh = motion.observe(p.f, odom, lens, rgb, 0.04)
            conflict = motion.source_conflict(p.f, getattr(self, "source_view", None), fresh, tip)
            self.source_view = fresh
            if conflict:
                evidence["conflict"] = (
                    "Two views still match an upright object on its original support away from the fingers. The grip signal can be a jam."
                )
            if p.stopped:
                options["withdraw"] = "Empty grip. Withdraw and wait. Do not execute an empty transfer."
                if retry is not None and stable:
                    options["regrasp"] = (
                        "Withdraw, re-observe twice and try one changed enclosure if the object is still visible."
                    )
            else:
                options["transfer"] = "Carry along the cleared path to the receiver, then check again."
                if conflict and stable:
                    options["hold"] = (
                        "Do not carry an empty fist. Wait in double support if the object visibly stayed at the source."
                    )
                    if self.can_insert(15) and key not in self.looked:
                        options["look"] = "Hold for 0.3 s, recheck the unoccluded source and the gripper."
        elif key == "position":
            state, load = recover.signal(p.samples)
            evidence.update(
                hand=["left", "right"][p.h],
                resistance=state,
                median_error=round(load, 5),
            )
            if any(c.get("event") == "no_reach_back" for c in self.base.changes):
                evidence["loss"] = (
                    "Sustained resistance disappeared during transfer. Do not assume placement."
                )
            options["release"] = "Execute the planned compliant release and withdraw safely."
        elif key == "opening":
            evidence["high_hook"] = bool(
                self.hook_error[2] > 0.35 * self.record["features"][0]["height"] and not self.repulled
            )
            options["sweep"] = "Slide into an observed OPEN cavity. Do not sweep toward a closed face."
            if shift is not None:
                options["replan_sweep"] = (
                    "Recompile the slide for the shifted object if the cavity is open."
                )
            if (
                not self.repulled
                and stable
                and self.can_insert(80 + at(cmd, "clear_grip") - at(cmd, "above_grip"))
            ):
                options["repull"] = (
                    "Cavity still closed. Try one new hook with changed depth and approach, then inspect again."
                )
        elif key in ("contact", "boundary"):
            j = check["index"]
            e = p.events[j]
            state, load = recover.signal(p.readings[j][-14:])
            evidence.update(
                hand=["left", "right"][e["hand"]],
                resistance=state,
                median_error=round(load, 5),
                interaction=j + 1,
                closed_command=key == "contact",
                contact_type="unknown (may be a hook)",
            )
            options["next_stage"] = (
                "Authorize the following reference segment until the next check. It cannot repeat the preceding action."
            )
        elif key == "rescan":
            options.update(
                hold="Wait if no remaining skill is safe, visible and necessary.",
                open_access="Open a closed drawer or hinged door before insertion or pickup. Specify the exact compartment.",
                local_pick="Take one small upright item and place into a nearby, clearly OPEN receiver.",
            )
            evidence["last_skill"] = self.record["program"]
            if self.record["program"] in ("draw", "swing"):
                options.pop("open_access")
                evidence["previous_access_attempt"] = True
        elif key == "end":
            if (
                self.record["program"] == "pull+sweep"
                and not self.swept_again
                and stable
                and self.can_insert(65 + i - at(cmd, "raise_free_hand"))
            ):
                f = self.record["features"][1]
                fit = motion.observe(f, odom, lens, rgb)
                evidence, _ = motion.displacement(f, self.first, fit)
                if evidence.get("consistent") and evidence["horizontal_shift_mm"] < f["width"] * 650:
                    try:
                        replacement, diff = motion.resweep(cmd, i, f, self.pass_error)
                        options["resweep"] = (
                            "An upright object is still at the source. Try one laterally corrected pass into the visible cavity."
                        )
                    except ValueError:
                        pass
                if (
                    not self.reframed
                    and not evidence.get("consistent")
                    and self.can_insert(2 * 90 + 65 + i - at(cmd, "raise_free_hand"))
                ):
                    options["inspect_source"] = (
                        "Visibility is poor. Return the camera to the earlier clear viewpoint to verify if the object is still on its original support."
                    )
            if self.mode == "agent" and self.multi and self.leg < 3 and stable and self.remaining(i) > 950:
                try:
                    departure = chain.retreat(cmd, self.leg_start)
                    if self.can_insert(len(departure[0].ref) + 400):
                        options["rescan"] = (
                            "Retract, step back, rescan the whole workspace and plan the next unfinished subgoal."
                        )
                except ValueError:
                    pass
            options["finish"] = (
                "Wait at the end of this skill. Keep unfinished goals listed. This does not declare task success."
            )
        else:
            raise ValueError(key)
        if (
            stable
            and self.can_insert(15)
            and key in ("approach", "opening")
            and key not in self.looked
            and not getattr(p, "stopped", False)
        ):
            options["look"] = "Hold this stance for 0.30 s, observe again once if genuinely uncertain."
        if stable and key in ("opening", "contact", "boundary"):
            options["hold"] = (
                "Do not execute a dependent action if its prerequisite clearly failed and no recovery is available."
            )
        ans = self.planner.propose(i + self.nscan, rgb, check["kind"], options, evidence)
        action = ans["action"]
        if (
            key == "opening"
            and action in ("sweep", "replan_sweep")
            and ans["verdict"] == "failed"
            and "hold" in options
        ):
            action = "hold"
            detail = {"rejected": "failed prerequisite"}
        if action == "rescan":
            depart, begin, ids = departure
            self.rescan = chain.Scan(self.planner, i + begin, ids)
            self.log.extend(self.base.changes)
            self.base = policy.Runner(chain.segment(cmd, depart, i, f"skill{self.leg}"), log_stages=False)
            self.base.looks.update(self.rescan.samples)
            self.pending.clear()
            self.early.clear()
            self.checkpoint(
                len(self.cmd.ref) - 1,
                "rescan",
                "New scan. Which single physical subtask should execute now? Use the actual opening state and preserve remaining goals.",
            )
            detail = {"scan_ticks": sorted(n + self.nscan for n in self.rescan.samples)}
        elif key == "rescan" and action != "hold":
            try:
                nxt, record = self.rescan.ground(
                    action,
                    ans["directive"],
                    self.bank,
                    self.memory,
                    after_access=self.record["program"] in ("draw", "swing"),
                )
                if len(nxt.cmd.ref) + i > self.horizon:
                    raise ValueError("not enough time to finish this skill")
                if any(
                    chain.instruction_key(r.get("directive", "")) == chain.instruction_key(ans["directive"])
                    for r in self.log
                ):
                    raise ValueError("repeated directive without a changed technique")
                self.base = chain.append(self.base, nxt, i, f"return{self.leg}")
                self.leg += 1
                self.leg_start = i
                self.record = record
                self.looked.clear()
                save(self.rescan.dest / "skill.json", record)
                self.rescan = None
                self.schedule()
                detail = {"directive": ans["directive"], "program": record["program"], "leg": self.leg}
            except FAILURES as exc:
                action = "hold"
                detail = {"rejected": str(exc)[:140], "directive": ans.get("directive", "")}
        elif action == "look":
            detail = self.pause(i, check, 15)
        elif action == "reaim":
            motion.reaim(self.base, i, shift, fit)
            detail = {"wrist_delta_m": shift.tolist()}
        elif action == "regrasp":
            detail = self.retry_grasp(i, retry, odom, q, rgb, lens)
        elif action == "repull":
            segment, move = motion.repull(cmd, i, self.record["features"][0], self.hook_error)
            n = motion.insert(cmd, i, segment, "second_pull")
            self.repulled = True
            self.pending.clear()
            self.early.clear()
            self.checkpoint(i + n, **check)
            self.early[i + n - 14] = self.record["features"][1]
            self.early[len(cmd.ref) - 15] = self.record["features"][1]
            self.checkpoint(len(cmd.ref) - 1, "end", "Did the object enter the open receiver?")
            detail = {"inserted": n, "hook_delta_m": move.tolist(), "tip_error_m": self.hook_error.tolist()}
        elif action == "inspect_source":
            try:
                n = motion.reframe(cmd, i, self.record["features"][1], odom, lens, rgb)
                self.reframed = True
                self.early[i + n - 14] = self.record["features"][1]
                self.checkpoint(
                    i + n,
                    "end",
                    "Is the object still on the original support rather than inside the receiver?",
                )
                detail = {"inserted": n}
            except ValueError as exc:
                action = "finish"
                detail = {"rejected": str(exc)}
        elif action == "resweep":
            n = motion.insert(cmd, i, replacement, "second_pass")
            self.swept_again = True
            self.checkpoint(i + n, "end", "Is the object inside the receiver now?")
            detail = {"inserted": n, "second_pass_m": diff.tolist()}
        elif action == "replan_sweep":
            try:
                self.record = motion.sweep_tail(self.record, cmd, i, shift, self.bank, self.memory)
                detail = {"object_delta_m": shift.tolist()}
            except ValueError as e:
                action = "hold" if "hold" in options else "sweep"
                detail = {"rejected": str(e)}
        if action == "hold":
            motion.stop(cmd, i)
            self.halted = True
            self.pending.clear()
        event = self.planner.commit(action, detail)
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
