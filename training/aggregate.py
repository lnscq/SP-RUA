"""Collapse each neutral O6 onto its wrist for PartyMimic training only.

The full collision meshes, joints, couplings, motor shafts and inertials are
restored in the independent float64 MuJoCo rollout.
"""

from xml.etree import ElementTree as ET
import json
import numpy as np
import mujoco as mj
from s2b.model import ROOT, World, vec
from s2b.g1_o6 import G1


def aggregate(w, idx):
    m, d = w.m, w.reset()
    anchor = w.kp[idx + 2]
    ids = [anchor, *sorted(w.hand_ids[idx])]
    frame = d.xmat[anchor].reshape(3, 3)
    xyz = (d.xipos[ids] - d.xpos[anchor]) @ frame
    mass = m.body_mass[ids]
    com = np.average(xyz, axis=0, weights=mass)
    R = frame.T @ d.ximat[ids].reshape(-1, 3, 3)
    inertia = ((R * m.body_inertia[ids, None, :]) @ R.transpose(0, 2, 1)).sum(0)
    r = xyz - com
    I = inertia + np.eye(3) * np.sum(mass[:, None] * r * r) - (r.T * mass) @ r
    assert np.linalg.eigvalsh(I).min() > 0
    full = I[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    return dict(mass=str(mass.sum()), pos=vec(com), fullinertia=vec(full))


def main():
    w = World({"robot": "g1_o6"})
    root = ET.parse(G1 / "g1.xml").getroot()
    root.set("model", "g1o6_rigid")
    root.find("compiler").set("meshdir", "../../../vendor/mjlab_g1/xmls/assets")
    report = {}
    for i, side in enumerate(("left", "right")):
        wrist = root.find(f".//body[@name='{side}_wrist_yaw_link']")
        inertial = aggregate(w, i)
        wrist.find("inertial").attrib = inertial
        root.find("asset").remove(root.find(f"asset/mesh[@name='{side}_rubber_hand']"))
        wrist.remove(wrist.find(f"geom[@mesh='{side}_rubber_hand']"))
        a = w.profile.palm[i]
        wrist.find(f"site[@name='{side}_palm']").set("pos", vec(a))
        # The training contact surrogate acts on the palm site, close to the
        # centre of the projected grip, exactly as PartyMimic's --grip expects.
        h = wrist.find(f"geom[@name='{side}_hand_collision']")
        h.set("fromto", vec(np.r_[a - [0.055, 0, 0], a + [0.055, 0, 0]]))
        h.set("size", ".019")
        report[side] = dict(
            wrist=inertial,
            hand_mass_kg=float(w.m.body_mass[list(w.hand_ids[i])].sum()),
            site_in_wrist_m=a.tolist(),
        )
    dest = ROOT / "training/robots/g1o6/g1o6.xml"
    ET.indent(root)
    dest.write_text(ET.tostring(root, encoding="unicode"))
    model = mj.MjModel.from_xml_path(str(dest))
    np.testing.assert_allclose(model.body_mass.sum(), w.m.body_mass.sum(), atol=1e-8)
    d = mj.MjData(model)
    d.qpos[:7], d.qpos[7:] = w.initial[:7], w.initial[w.q]
    mj.mj_forward(model, d)
    full = w.reset()

    # Check generalized mass matrix at the same pose with the finger rates fixed.
    def matrix(m, d):
        M = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, d, M)
        return M - np.diag(m.dof_armature)

    body = np.r_[0:6, w.v]
    delta = matrix(w.m, full)[np.ix_(body, body)] - matrix(model, d)
    report.update(
        total_kg=float(model.body_mass.sum()), max_mass_matrix_error=float(np.max(abs(delta)))
    )
    assert np.max(abs(delta)) < 1e-6
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
