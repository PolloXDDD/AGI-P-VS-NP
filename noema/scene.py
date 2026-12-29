"""Export a self-contained MJCF scene with a non-overlapping initial pose."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from .world import scene


def export() -> str:
    model = ET.fromstring(scene(0.2, 0.24))
    world = model.find("worldbody")
    ET.SubElement(world, "light", pos="0 -1 3", dir="0 0 -1")
    ET.SubElement(world, "camera", name="top", pos="0 0 3.1")
    ET.SubElement(
        world,
        "geom",
        type="box",
        size="1.06 1.06 0.02",
        pos="0 0 -0.16",
        rgba=".12 .16 .20 1",
        contype="0",
        conaffinity="0",
    )
    for b, (x, y), rgb in zip(
        world.findall("body"),
        [(-0.55, 0), (0.13, -0.22), (0.38, 0.29)],
        [".93 .41 .12", ".19 .73 .91", ".48 .88 .65"],
        strict=True,
    ):
        # Offsetting both the reference joint and body keeps world coordinates
        # equal to qpos. Visual-only geometry cannot collide with the bodies.
        b.set("pos", f"{x} {y} 0")
        for joint, ref in zip(b.findall("joint"), [x, y], strict=True):
            joint.set("ref", str(ref))
        b.find("geom").set("rgba", rgb + " 1")
    ET.indent(model, space="  ")
    return ET.tostring(model, encoding="unicode")


if __name__ == "__main__":
    print(export())
