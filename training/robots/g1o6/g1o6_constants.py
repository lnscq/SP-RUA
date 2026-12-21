"""G1 body and neutral LinkerHand O6 inertias for PartyMimic."""

from dataclasses import replace
from pathlib import Path
import mujoco
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
    FULL_COLLISION_WITHOUT_SELF,
    get_g1_robot_cfg,
)
from partymimic.g1.g1_constants import SPEC as BASE

PATH = str(Path(__file__).with_name("g1o6.xml"))


def get_spec():
    return mujoco.MjSpec.from_file(PATH)


def config():
    return replace(get_g1_robot_cfg(), spec_fn=get_spec, collisions=(FULL_COLLISION_WITHOUT_SELF,))


SPEC = replace(BASE, name="g1o6", mjcf_path=PATH, robot_cfg=config)
