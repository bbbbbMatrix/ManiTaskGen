"""Bare-scene test: expect graceful empty outcome + warning."""

import os
import sys
import zipfile
import tempfile
import json

REPO = os.getcwd()
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "demo"))
os.chdir(REPO)

import trimesh  # noqa: E402

from demo.build_example_scene import eng_to_glb  # noqa: E402
from app import on_generate_upload  # noqa: E402

tmp = tempfile.mkdtemp()


def save(mesh, rel):
    p = os.path.join(tmp, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    mesh.vertices = eng_to_glb(mesh.vertices)
    mesh.export(p)


save(trimesh.creation.box(extents=[6, 6, 0.1]).apply_translation([0, 0, -0.05]), "stages/room.glb")
save(trimesh.creation.box(extents=[1.0, 0.8, 0.04]).apply_translation([0, 0, 0.73]), "objects/table.glb")
LEG_NAMES = []
for sx in (-1, 1):
    for sy in (-1, 1):
        leg_name = "leg_" + ("a" if sx < 0 else "b") + ("c" if sy < 0 else "d")
        LEG_NAMES.append(leg_name)
        save(
            trimesh.creation.box(extents=[0.05, 0.05, 0.71]).apply_translation([sx * 0.45, sy * 0.35, 0.355]),
            "objects/%s.glb" % leg_name,
        )
save(trimesh.creation.box(extents=[0.2, 0.2, 0.2]).apply_translation([0, 0, 0.1]), "objects/lonely_box.glb")

os.makedirs(os.path.join(tmp, "configs", "objects"), exist_ok=True)
for t in ("table", "lonely_box") + tuple(LEG_NAMES):
    json.dump(
        {"render_asset": f"../../objects/{t}.glb"},
        open(os.path.join(tmp, "configs", "objects", f"{t}.object_config.json"), "w"),
    )

instances = [
    {"template_name": "objects/table", "motion_type": "STATIC", "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]},
]
for leg_name in LEG_NAMES:
    instances.append(
        {"template_name": "objects/%s" % leg_name, "motion_type": "STATIC", "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}
    )
instances.append(
    {"template_name": "objects/lonely_box", "motion_type": "DYNAMIC", "translation": [2, 1, 0], "rotation": [1, 0, 0, 0]}
)
scene = {"stage_instance": {"template_name": "stages/room"}, "object_instances": instances}
os.makedirs(os.path.join(tmp, "configs", "scenes"), exist_ok=True)
json.dump(scene, open(os.path.join(tmp, "configs", "scenes", "bare.scene_instance.json"), "w"))

zp = os.path.join(tempfile.mkdtemp(), "bare.zip")
with zipfile.ZipFile(zp, "w") as zf:
    for root, _, files in os.walk(tmp):
        for f in files:
            full = os.path.join(root, f)
            zf.write(full, os.path.relpath(full, tmp))

print("=== BARE SCENE (expect graceful handling) ===")
try:
    status, pmd, omd, jsonl = on_generate_upload(zp, 10, 2, 2)
    print(status)
    print("outcome md:", omd[:220])
    print("process md:", pmd[:200])
except Exception as e:
    print("Raised error:", str(e)[:400])
