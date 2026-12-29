from pathlib import Path

import mujoco
import numpy as np

from noema.scene import export
from noema.world import Playground


def test_export_recreates_online_physics():
    path = Path("scenes/playground.xml")
    assert path.read_text() == export() + "\n"
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert d.ncon == 0
    env = Playground(11)
    env.reset()
    d.qpos[:] = env.data.qpos
    d.qvel[:] = env.data.qvel
    for action in range(9):
        _, force, _ = env.step(action)
        d.ctrl[:] = force
        mujoco.mj_step(m, d, nstep=20)
        np.testing.assert_allclose(d.qpos, env.data.qpos, atol=1e-10)
