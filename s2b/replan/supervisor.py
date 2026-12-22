"""Closed-loop feasibility and active vision at independent skill boundaries."""

from copy import deepcopy

from s2b.agent import save
from s2b.experience import policy, recover
from s2b.experience.coupling import at
from s2b.experience.measure import FAILURES
from s2b.locoman.motion import Path
from s2b.onboard.body import robot
from s2b.subgoal import chain, motion
from s2b.subgoal.agent import preserve_pending
from s2b.subgoal.supervisor import Supervisor

from .actions import Menu
from .edges import gap_evidence
from .predicate import BoundaryPlanner
from .recall import Recall
from .scene import Session
from .techniques import align_hook


def new_angle(pitch):
    """A different real camera inclination and triangulation baseline with feet planted."""
    if pitch not in (-12, 14):
        raise ValueError("unavailable scan tilt")
    path = Path(robot())
    ids = []
    for name, sign, seconds in (("aim", 0, 0.76), ("left", -1, 0.82), ("right", 1, 1.1)):
        path.pose(name, seconds, body=[0, 0.014 * sign, 0.012, pitch, 0, sign * 11])
        path.wait(name + "_rest", 0.20)
        ids.append(path.ticks)
    path.pose("neutral", 1.0, body=[0, 0, 0, 0, 0, 0])
    path.wait("level", 0.24)
    return path.finish(), ids


CHECK = """Select one action after feasibility checks. The proposal is NOT a command. The bottom image is the
latest view. The measurements use the same workspace seen from several recent camera angles.
A drawer extension is measured beyond its grip. A positive, sufficiently large measured cavity can override
mistaking its front for a closed door. Never insert through a closed face. Use an offered direct slide for an
aligned item entering the open receiver below it if the user did not require lifting. Take a verified
action that advances the next goal. If no executable proposal remains, use focus for missing detections,
a changed view for occlusion or geometry, or revise for an incorrect subgoal. Respond to the actual failure
feedback. Do not discard unsatisfied goals. Hold only if out of safe options, done or blocked."""


class RepairSupervisor(Supervisor):
    """The original opening, observation clock, controller and checks remain intact."""

    planner_type = BoundaryPlanner

    def __init__(self, *args, mode="repair", **kwargs):
        if mode != "repair":
            raise ValueError("unexpected controller")
        self.feedback = []
        self.last_proposal = None
        self.regions = {}
        self.explored = set()
        super().__init__(*args, mode="agent", **kwargs)

    def open(self, packet, dest):
        super().open(packet, dest)
        plan = dest if self.planner.replay is None else self.planner.replay.parent
        self.recall = Recall.opening(packet, plan)

    def schedule(self):
        super().schedule()
        if self.record["program"] == "extract":
            self.checkpoint(
                at(self.cmd, "above"), "tray_entry", "Is the tray still open after approaching?"
            )
            self.checkpoint(
                at(self.cmd, "lift"),
                "extraction",
                "Has the horizontal object come out with the hand? An empty grasp must not be transferred.",
            )

    def step(self, i, odom, q, rgb, lens):
        if (
            self.record.get("alternate", {}).get("technique") == "lower and hook"
            and "enter" in self.cmd.phases
            and i > self.last
            and i == at(self.cmd, "enter")
            and not self.halted
        ):
            shift = align_hook(self.cmd, i, odom, self.record)
            self.log.append({"tick": i, "event": "adjust_hook", "shift": shift.tolist()})
        if self.record["program"] == "sweep" and i > self.last and not self.halted:
            f = self.record["features"][1]
            if "cross_above" in self.cmd.phases and i == at(self.cmd, "cross_above"):
                vec = motion.center_pass(self.cmd, i, odom, f)
                self.log.append({"tick": i, "event": "center_pass", "shift": vec.tolist()})
            if "lower" in self.cmd.phases and i == at(self.cmd, "lower") - 20:
                vec = motion.lateral_trim(self.cmd, i, odom, f)
                self.log.append({"tick": i, "event": "lateral_trim", "shift": vec.tolist()})
        return super().step(i, odom, q, rgb, lens)

    def review(self, i, check, odom, lens, rgb, q, retry):
        if check["key"] == "tray_entry":
            choices = {
                "enter_tray": "Approach the exposed item under the lip.",
                "hold": "Stop if closed or uncertain.",
            }
            self.planner.inspect_access = {"after_approach": True}
            try:
                ans = self.planner.propose(i + self.nscan, rgb, check["kind"], choices, {})
            finally:
                self.planner.inspect_access = False
            if ans["action"] == "hold":
                motion.stop(self.cmd, i)
                self.pending.clear()
                self.halted = True
            event = self.planner.commit(ans["action"], {})
            self.log.append(
                {
                    "tick": i,
                    "event": "agent",
                    "check": check["key"],
                    "proposed": ans["action"],
                    "executed": ans["action"],
                    "verdict": ans["verdict"],
                    "image_sha256": event["camera_sha256"],
                }
            )
            return
        if check["key"] == "extraction":
            p = self.base.policy
            state, level = recover.signal(p.samples)
            evidence = {"resistance": state, "median_error": round(level, 5)}
            choices = {"withdraw": "No reliable grasp. Open the empty hand and wait in double support."}
            if state == "loaded":
                choices["transfer"] = "Lift above the raised edge, transfer to the receiver and release."
            ans = self.planner.propose(i + self.nscan, rgb, check["kind"], choices, evidence)
            action = ans["action"]
            if action == "withdraw":
                ready = self.cmd.fingers[at(self.cmd, "inspect")].copy()
                motion.stop(self.cmd, i)
                self.cmd.fingers[i] = ready
                self.pending.clear()
                self.halted = True
            event = self.planner.commit(action, {})
            self.log.append(
                {
                    "tick": i,
                    "event": "agent",
                    "check": "extraction",
                    "proposed": ans["action"],
                    "executed": action,
                    "verdict": ans["verdict"],
                    "image_sha256": event["camera_sha256"],
                }
            )
            return
        if check["key"] != "rescan":
            if self.leg and check["key"] == "opening" and motion.stable(self.cmd, i):
                try:
                    cue = gap_evidence(rgb, lens.K, *odom.camera(lens), self.record["features"][0])
                except FAILURES:
                    cue = {}
                self.planner.inspect_access = cue or {"unresolved": True}
            try:
                return super().review(i, check, odom, lens, rgb, q, retry)
            finally:
                self.planner.inspect_access = False
        self.dispatch(i, rgb)

    def observation_options(self, i):
        options = {}
        if len(self.feedback) >= 3 or not motion.stable(self.cmd, i):
            return options
        if self.can_insert(14 + 250):
            if "focus" not in self.explored and self.last_proposal is not None:
                options["focus"] = (
                    "Recheck this scan with enlarged object crops and verified visual memories."
                    " Use for missed boxes, large boxes or missing grip."
                )
            if "revise" not in self.explored:
                options["revise"] = (
                    "Reformulate the physical prerequisite with the recorded failure reasons."
                )
        if self.can_insert(270 + 300) and not self.explored.intersection(("look_high", "look_low")):
            options["look_high"] = (
                "Tilt camera higher and acquire three new RGB views. Use if the target is cut off at the top."
            )
            options["look_low"] = (
                "Tilt camera down and acquire three new RGB views. Inspect a low or partially occluded contact."
            )
        return options

    def dispatch(self, i, rgb):
        session = Session(self.rescan, len(self.feedback), self.nscan)
        menu = Menu(self, i, session)
        previous = self.feedback[-1]["action"] if self.feedback else ""
        intent = self.last_proposal
        try:
            if intent is None or previous in ("revise", "look_high", "look_low"):
                intent = session.propose(self.planner, self.recall, self.record["program"], self.feedback)
            self.last_proposal = intent
            regions = session.locate(intent, self.recall, focused=previous == "focus", prior=self.regions)
            self.regions = {k: hints[0]["box"] for k, hints in regions.items() if hints}
            menu.build(intent, regions)
        except FAILURES as e:
            menu.reject("perception", e)
        options = {k: v[0] for k, v in menu.ready.items()}
        options.update(self.observation_options(i))
        options["hold"] = "No safe progress is available within the time budget. Maintain balance."
        evidence = {
            "last_skill": self.record["program"],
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
        # Neither proposing nor scanning has accomplished a pending goal.
        pending = preserve_pending(self.planner.remaining, ans["remaining"])
        detail = {"attempt": len(self.feedback) + 1, "compiled": list(menu.ready)}
        if action in menu.ready:
            _, nxt, record = menu.ready[action]
            self.base = nxt
            self.leg += 1
            self.leg_start = i
            self.record = record
            self.repulled = self.swept_again = self.reframed = False
            self.looked.clear()
            save(self.rescan.dest / "skill.json", record)
            self.rescan = None
            self.schedule()
            detail.update(program=record["program"], leg=self.leg, method=menu.sources[action]["method"])
            self.feedback = []
            self.explored.clear()
            self.last_proposal = None
            self.regions = {}
        elif action != "hold":
            try:
                self.observe_again(i, action, detail)
                self.feedback.append(
                    {
                        "action": action,
                        "failures": menu.reasons[:4],
                        "proposed": intent and intent["need"],
                        "observation": ans.get("observation", ""),
                    }
                )
                self.explored.add(action)
            except FAILURES as e:
                detail["rejected"] = str(e)[:140]
                action = "hold"
        if action == "hold":
            motion.stop(self.cmd, i)
            self.halted = True
            self.pending.clear()
            if menu.reasons and not menu.ready:
                detail.setdefault("rejected", menu.reasons[-1]["reason"])
        event = self.planner.commit(action, detail)
        self.planner.remaining = pending
        event["remaining"] = pending
        save(self.planner.out / "timeline.json", self.planner.history)
        self.log.append(
            dict(
                tick=i,
                event="agent",
                check="rescan",
                proposed=ans["action"],
                executed=action,
                verdict=ans["verdict"],
                image_sha256=event["camera_sha256"],
                **detail,
            )
        )

    def observe_again(self, i, action, detail):
        if action in ("focus", "revise"):
            wait = motion.dwell(self.cmd, i, 14)
            n = motion.insert(self.cmd, i, wait, "recheck_" + str(i))
        else:
            scan, ids = new_angle(-12 if action == "look_high" else 14)
            n = len(scan.ref) - 1
            if not self.can_insert(n + 300):
                raise ValueError("insufficient time to rescan")
            chain.reconcile(self.cmd, scan)
            nxt = policy.Runner(chain.segment(self.cmd, scan, i, "view" + str(i)), log_stages=False)
            self.rescan = chain.Scan(self.planner, i, ids)
            nxt.looks.update(self.rescan.samples)
            self.base = nxt
            self.regions = {}
            detail["scan_ticks"] = sorted(self.nscan + j for j in self.rescan.samples)
        self.checkpoint(i + n, "rescan", CHECK)
        detail["inserted"] = n
