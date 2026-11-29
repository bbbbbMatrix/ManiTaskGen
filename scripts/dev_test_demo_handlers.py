"""Dev test: exercise the demo handlers end to end (no server)."""

import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(REPO, "demo")
sys.path.insert(0, REPO)
sys.path.insert(0, DEMO)
os.chdir(REPO)

import app  # noqa: E402
from app import on_generate_builtin, on_generate_upload, format_process_md, format_outcome_md  # noqa: E402
from scene_pack import ScenePackError, check_pack_assets, extract_zip, find_entry_scene  # noqa: E402


def main():
    # 1. Built-in path
    t0 = time.perf_counter()
    status, pmd, omd, jsonl = on_generate_builtin(20, 3, 3)
    print("=== BUILTIN ===")
    print(status)
    print("process md first lines:", pmd.splitlines()[:2])
    print("outcome md first lines:", omd.splitlines()[:2])
    print(f"jsonl: {jsonl} ({os.path.getsize(jsonl)} bytes)")
    with open(jsonl) as f:
        lines = f.readlines()
    print(f"jsonl records: {len(lines)}; first:")
    print(lines[0][:300])
    print(f"builtin first-gen total: {time.perf_counter() - t0:.1f}s")

    # 2. Upload path with the same example zip (round trip)
    t1 = time.perf_counter()
    status, pmd, omd, jsonl = on_generate_upload(
        os.path.join(REPO, "demo", "assets", "example_scene.zip"), 20, 3, 3
    )
    print("\n=== UPLOAD(example zip) ===")
    print(status)
    print(f"upload first-gen total: {time.perf_counter() - t1:.1f}s")

    # 3. Missing-mesh pack
    import zipfile, shutil, tempfile
    tmp = tempfile.mkdtemp()
    broken_zip = os.path.join(tmp, "broken.zip")
    with zipfile.ZipFile(broken_zip, "w") as zf:
        zf.writestr("configs/scenes/half.scene_instance.json", """
{"stage_instance": {"template_name": "stages/demo_room"},
 "object_instances": [{"template_name": "objects/desk", "motion_type": "STATIC",
   "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}]}
""")
        zf.writestr("stages/demo_room.glb", b"x")  # present but desk assets missing
    try:
        on_generate_upload(broken_zip, 20, 3, 3)
        print("\n=== MISSING-MESH: NO ERROR (BAD) ===")
    except Exception as e:
        print("\n=== MISSING-MESH ERROR (expected) ===")
        print(str(e)[:400])

    # 4. Not a zip
    txt = os.path.join(tmp, "notazip.zip")
    open(txt, "w").write("hello")
    try:
        on_generate_upload(txt, 20, 3, 3)
        print("=== BAD ZIP: NO ERROR (BAD) ===")
    except Exception as e:
        print("\n=== BAD ZIP ERROR (expected) ===")
        print(str(e)[:200])

    # 5. Remove a referenced object from the pack -> upload again
    mod_dir = os.path.join(tmp, "modpack")
    with zipfile.ZipFile(os.path.join(REPO, "demo", "assets", "example_scene.zip")) as zf:
        zf.extractall(mod_dir)
    scene_path = os.path.join(mod_dir, "configs", "scenes", "demo_studio.scene_instance.json")
    import json
    scene = json.load(open(scene_path))
    before = len(scene["object_instances"])
    scene["object_instances"] = [
        o for o in scene["object_instances"] if "toaster" not in o["template_name"]
    ]
    json.dump(scene, open(scene_path, "w"), indent=2)
    mod_zip = os.path.join(tmp, "mod.zip")
    with zipfile.ZipFile(mod_zip, "w") as zf:
        for root, _, files in os.walk(mod_dir):
            for f in files:
                full = os.path.join(root, f)
                zf.write(full, os.path.relpath(full, mod_dir))
    status, pmd, omd, jsonl = on_generate_upload(mod_zip, 20, 3, 3)
    with open(jsonl) as f:
        content = f.read()
    print("\n=== MODIFIED PACK (toaster removed) ===")
    print(status)
    print("toaster mentioned in results:", "toaster" in content)
    print("book still mentioned:", "book" in content)


if __name__ == "__main__":
    main()
