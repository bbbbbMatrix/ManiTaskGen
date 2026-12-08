"""Rename every object template inside a scene pack zip.

Applies a rename dict (``old_name -> new_name``) to a scene pack zip in the
same layout the demo pipeline expects:

    <pack>.zip
    ├── configs/scenes/<scene>.scene_instance.json
    ├── configs/objects/<template>.object_config.json   (render_asset rewritten)
    ├── objects/<template>.glb
    └── stages/<series>/<scene>.glb                     (stage untouched)

For every renamed template, three coordinated changes are made:

1. ``configs/objects/<old>.object_config.json`` -> ``configs/objects/<new>.object_config.json``
   (with ``render_asset`` rewritten to point at the renamed GLB)
2. ``objects/<old>.glb`` -> ``objects/<new>.glb``
3. ``object_instances[].template_name`` rewritten in the scene instance JSON

This replaces the VLM ``RenamingEngine.rename_objects_with_engine`` step for
the demo sample pack: after renaming, node names derived by
``maniskill_parser`` keep the ``<category>_<...>_<idx>`` shape, so
``StringConvertor.get_category`` (text before the first ``_``) returns the
object category.

Usage (from the repository root):
    python scripts/rename_scene_zip.py \
        --zip output/ai2thor_FloorPlan1_physics.zip \
        --dict demo/assets/floorplan1_rename_dict.json \
        --out output/ai2thor_FloorPlan1_physics_renamed.zip
"""

import argparse
import json
import zipfile


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", required=True, help="input scene pack zip")
    ap.add_argument(
        "--dict",
        required=True,
        help="JSON file with a 'rename' object mapping old -> new template names",
    )
    ap.add_argument("--out", required=True, help="output (renamed) zip path")
    args = ap.parse_args()

    with open(args.dict) as f:
        mapping = json.load(f)["rename"]
    # identity mappings are kept so every scene template must have an entry

    src = zipfile.ZipFile(args.zip)
    names = src.namelist()

    scene_entries = [
        n for n in names if n.endswith(".scene_instance.json")
    ]
    if len(scene_entries) != 1:
        raise SystemExit(f"expected exactly one scene instance, got {scene_entries}")
    scene_entry = scene_entries[0]

    scene = json.loads(src.read(scene_entry))

    # ---- consistency checks -------------------------------------------------
    templates_in_scene = {
        (o.get("template_name") or "").split("/")[-1]
        for o in scene.get("object_instances", [])
    }
    templates_in_zip = {
        n[len("configs/objects/") : -len(".object_config.json")]
        for n in names
        if n.startswith("configs/objects/") and n.endswith(".object_config.json")
    }
    unreferenced = templates_in_zip - templates_in_scene
    if unreferenced:
        print(f"note: configs without scene references (kept): {sorted(unreferenced)}")
    unknown = templates_in_scene - set(mapping)
    if unknown:
        raise SystemExit(
            f"rename dict is missing entries for scene templates: {sorted(unknown)}"
        )

    new_values = list(mapping.values())
    if len(new_values) != len(set(new_values)):
        dupes = {v for v in new_values if new_values.count(v) > 1}
        raise SystemExit(f"duplicate target names in rename dict: {sorted(dupes)}")

    # ---- rewrite scene instance --------------------------------------------
    n_inst = 0
    for obj in scene.get("object_instances", []):
        tpl = obj.get("template_name") or ""
        base = tpl.split("/")[-1]
        if base in mapping:
            obj["template_name"] = tpl[: len(tpl) - len(base)] + mapping[base]
            n_inst += 1

    # ---- write the new zip ---------------------------------------------------
    out_items = []  # (arcname, bytes)
    renamed_cfg = 0
    renamed_glb = 0
    for name in names:
        data = src.read(name)

        if name == scene_entry:
            data = json.dumps(scene, indent=2).encode()
        elif name.startswith("configs/objects/") and name.endswith(
            ".object_config.json"
        ):
            base = name[len("configs/objects/") : -len(".object_config.json")]
            cfg = json.loads(data)
            if base in mapping:
                new = mapping[base]
                if cfg.get("render_asset"):
                    cfg["render_asset"] = cfg["render_asset"].replace(
                        f"/{base}.glb", f"/{new}.glb"
                    )
                if cfg.get("collision_asset"):
                    cfg["collision_asset"] = cfg["collision_asset"].replace(
                        f"/{base}", f"/{new}"
                    )
                data = json.dumps(cfg, indent=2).encode()
                name = name.replace(f"/{base}.object_config.json", f"/{new}.object_config.json")
                renamed_cfg += 1
        elif name.startswith("objects/") and name.endswith(".glb"):
            base = name[len("objects/") : -len(".glb")]
            if base in mapping:
                name = name.replace(f"/{base}.glb", f"/{mapping[base]}.glb")
                renamed_glb += 1
        out_items.append((name, data))

    if renamed_cfg != len(mapping) or renamed_glb != len(mapping):
        raise SystemExit(
            f"expected to rename {len(mapping)} configs/glbs, "
            f"renamed {renamed_cfg} configs / {renamed_glb} glbs"
        )

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as dst:
        for name, data in out_items:
            dst.writestr(name, data)

    print(
        f"renamed {len(mapping)} templates ({n_inst} scene instance refs, "
        f"{renamed_cfg} configs, {renamed_glb} glbs) -> {args.out}"
    )


if __name__ == "__main__":
    main()
