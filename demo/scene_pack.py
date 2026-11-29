"""
Scene-pack handling for the ManiTaskGen demo.

A *scene pack* is a ZIP archive laid out like a Habitat/ReplicaCAD dataset
root — the exact input format consumed by ``ReplicaSceneParser``
(src/preprocessing/maniskill_parser.py):

    scene.zip
    ├── configs/scenes/<name>.scene_instance.json   # entry scene file
    ├── configs/objects/<template>.object_config.json
    ├── objects/<template>.glb
    ├── objects/convex/... (optional)
    ├── stages/<stage>.glb
    └── urdf/... (optional, only for articulated objects)

This module unpacks uploads safely (zip-slip / zip-bomb protection), locates
the entry scene file, verifies that all mesh/config assets referenced by the
scene actually exist inside the pack, and reports the specific missing files.
"""

import json
import os
import posixpath
import zipfile

# Safety limits for uploaded archives
MAX_UNCOMPRESSED_BYTES = 1.5 * 1024**3  # 1.5 GiB total when unpacked
MAX_FILES = 8000
ALLOWED_SUFFIXES = {
    ".json", ".glb", ".gltf", ".obj", ".ply", ".urdf", ".dae", ".mtl",
    ".png", ".jpg", ".jpeg", ".bin", ".txt", ".md", ".yml", ".yaml",
}


class ScenePackError(Exception):
    """User-facing error raised for invalid scene packs."""


def _is_unsafe_member(name: str) -> bool:
    name = name.replace("\\", "/")
    if name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        return True
    parts = name.split("/")
    return any(p == ".." for p in parts)


def extract_zip(zip_path: str, dest_dir: str) -> str:
    """Safely extract ``zip_path`` into ``dest_dir``; return the extracted root.

    The extracted root is ``dest_dir`` itself if the archive has a single top
    level entry, otherwise ``dest_dir`` is the root.
    """
    if not os.path.isfile(zip_path):
        raise ScenePackError("Uploaded file not found.")

    try:
        with zipfile.ZipFile(zip_path) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_FILES:
                raise ScenePackError(
                    f"Archive contains too many files ({len(infos)} > {MAX_FILES})."
                )
            total = sum(info.file_size for info in infos)
            if total > MAX_UNCOMPRESSED_BYTES:
                raise ScenePackError(
                    f"Archive is too large when unpacked "
                    f"({total / 1024**3:.2f} GiB > 1.5 GiB)."
                )
            for info in infos:
                if info.is_dir():
                    continue
                if _is_unsafe_member(info.filename):
                    raise ScenePackError(
                        f"Archive contains an unsafe path: {info.filename}"
                    )
                suffix = os.path.splitext(info.filename)[1].lower()
                if suffix and suffix not in ALLOWED_SUFFIXES:
                    raise ScenePackError(
                        f"Archive contains a file type not allowed for scene "
                        f"packs: {info.filename}"
                    )
            os.makedirs(dest_dir, exist_ok=True)
            for info in infos:
                if info.is_dir():
                    os.makedirs(
                        os.path.join(dest_dir, info.filename), exist_ok=True
                    )
                    continue
                target = os.path.join(dest_dir, info.filename)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)
    except zipfile.BadZipFile:
        raise ScenePackError("The uploaded file is not a valid ZIP archive.")

    return _strip_single_root(dest_dir)


def _strip_single_root(dest_dir: str) -> str:
    """If everything lives under a single top-level folder, use it as root."""
    entries = [e for e in os.listdir(dest_dir) if e != "__MACOSX"]
    if len(entries) == 1 and os.path.isdir(os.path.join(dest_dir, entries[0])):
        return os.path.join(dest_dir, entries[0])
    return dest_dir


def find_entry_scene(pack_dir: str) -> str:
    """Locate the entry scene_instance.json inside an unpacked pack."""
    candidates = []
    preferred_dir = os.path.join(pack_dir, "configs", "scenes")
    if os.path.isdir(preferred_dir):
        for name in sorted(os.listdir(preferred_dir)):
            if name.endswith(".scene_instance.json"):
                candidates.append(os.path.join(preferred_dir, name))
    if not candidates:
        for root, _, files in os.walk(pack_dir):
            for name in sorted(files):
                if name.endswith(".scene_instance.json"):
                    candidates.append(os.path.join(root, name))
    if not candidates:
        for fallback in ("scene.json", "scene_instance.json"):
            p = os.path.join(pack_dir, fallback)
            if os.path.isfile(p):
                candidates.append(p)
    if not candidates:
        raise ScenePackError(
            "No scene entry file found. The archive must contain a "
            "`*.scene_instance.json` (Habitat-style), preferably at "
            "`configs/scenes/`."
        )
    return candidates[0]


def _resolve(base: str, rel: str) -> str:
    rel = rel.replace("\\", "/")
    return os.path.normpath(os.path.join(base, rel))


def check_pack_assets(pack_dir: str, entry_path: str) -> None:
    """Verify that every asset referenced by the entry scene exists.

    Raises ScenePackError listing the missing files; returns the list of
    object templates that are missing required configs otherwise-collected
    warnings (unused for now).
    """
    with open(entry_path, "r") as f:
        scene = json.load(f)

    configs_dir = os.path.join(pack_dir, "configs", "objects")
    missing = []

    stage = scene.get("stage_instance") or {}
    stage_template = stage.get("template_name")
    if stage_template:
        stage_path = _resolve(pack_dir, f"{stage_template}.glb")
        if not os.path.isfile(stage_path):
            missing.append(stage_path)

    for obj in scene.get("object_instances", []) or []:
        template = (obj.get("template_name") or "").split("/")[-1]
        cfg_path = os.path.join(configs_dir, f"{template}.object_config.json")
        if not os.path.isfile(cfg_path):
            missing.append(cfg_path)
            continue
        with open(cfg_path, "r") as f:
            cfg = json.load(f)
        if not cfg.get("render_asset"):
            raise ScenePackError(
                f"Object config for '{template}' has no 'render_asset': "
                f"{cfg_path}"
            )
        for key in ("render_asset", "collision_asset"):
            asset = cfg.get(key)
            if not asset:
                continue
            asset_path = _resolve(configs_dir, asset)
            if not os.path.isfile(asset_path):
                missing.append(asset_path)

    for art in scene.get("articulated_object_instances", []) or []:
        template = (art.get("template_name") or "").split("/")[-1]
        base = posixpath.basename(template)
        urdf_path = os.path.join(pack_dir, "urdf", base, f"{base}.urdf")
        if not os.path.isfile(urdf_path):
            missing.append(urdf_path)

    if missing:
        shown = "\n".join(
            f"  - {os.path.relpath(m, pack_dir)}" for m in missing[:12]
        )
        more = (
            f"\n  ... and {len(missing) - 12} more" if len(missing) > 12 else ""
        )
        raise ScenePackError(
            "Missing assets referenced by the scene ("
            f"{len(missing)} file(s) not found in the pack):\n{shown}{more}"
        )


def scene_id_from_entry(entry_path: str) -> str:
    name = os.path.basename(entry_path)
    for suffix in (".scene_instance.json", ".json"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name
