"""MuJoCo planar contact environment. The agent receives a field, not a body list."""

from __future__ import annotations

import mujoco
import numpy as np

from .sensors import limit_reflex

SIDE = 7
CHANNELS = 8
ACTIONS = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)], dtype=np.float32)
GRID = np.stack(np.meshgrid(*[np.linspace(-0.9, 0.9, SIDE)] * 2), -1).reshape(-1, 2)


def scene(drag: float, mass: float) -> str:
    bodies = []
    for i in range(3):
        damping = 1.8 if i == 0 else drag
        weight = 0.35 if i == 0 else mass
        bodies.append(f"""
          <body name="b{i}">
            <joint name="x{i}" axis="1 0 0" damping="{damping}"/>
            <joint name="y{i}" axis="0 1 0" damping="{damping}"/>
            <geom type="sphere" size="0.135" mass="{weight}"/>
          </body>""")
    return f"""
    <mujoco model="table">
      <option timestep="0.005" gravity="0 0 0" integrator="implicitfast"/>
      <default>
        <joint type="slide" limited="true" range="-0.91 0.91" solreflimit="0.01 1"/>
        <geom condim="1" solref="0.01 0.8"/>
      </default>
      <worldbody>{"".join(bodies)}</worldbody>
      <actuator>
        <motor joint="x0" gear="4" ctrllimited="true" ctrlrange="-1 1"/>
        <motor joint="y0" gear="4" ctrllimited="true" ctrlrange="-1 1"/>
      </actuator>
    </mujoco>"""


class Playground:
    """One actuated slider and two passive pucks. One action spans 100 ms."""

    def __init__(self, seed: int, *, drag: float = 0.20, mass: float = 0.24):
        self.model = mujoco.MjModel.from_xml_string(scene(drag, mass))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)

    def reset(self) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        while True:
            xy = self.rng.uniform(-0.62, 0.62, size=(3, 2))
            if min(np.linalg.norm(xy[i] - xy[j]) for i in range(3) for j in range(i)) > 0.31:
                break
        self.data.qpos[:] = xy.ravel()
        self.data.qvel[:] = self.rng.uniform(-0.3, 0.3, size=6)
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    def observe(self) -> np.ndarray:
        return field(
            self.data.qpos.reshape(3, 2),
            self.data.qvel.reshape(3, 2),
            float(self.data.ncon > 0),
        )

    def step(self, action: int) -> tuple[np.ndarray, np.ndarray, bool]:
        if not 0 <= action < len(ACTIONS):
            raise ValueError("unknown motor command")
        d = self.data
        u = limit_reflex(d.qpos[:2], d.qvel[:2], ACTIONS[action])
        d.ctrl[:] = u
        contact = False
        for _ in range(20):
            mujoco.mj_step(self.model, d)
            contact |= bool(d.ncon)
        return self.observe(), u, contact


def field(xy: np.ndarray, v: np.ndarray, touch: float) -> np.ndarray:
    """Local intensity, optical flow and proprioception at 49 sensor sites.

    Permuting the passive bodies leaves this observation unchanged. The
    simulator keeps exact coordinates for evaluation only.
    """
    distances = ((GRID[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    density = np.exp(-distances / (2 * 0.14**2))
    own = density[:, :1]
    occupancy = density.sum(-1, keepdims=True)
    flow = density @ np.tanh(v)
    return np.concatenate(
        [GRID, occupancy, flow, own, own * touch, occupancy - own], axis=1
    ).astype(np.float32)
