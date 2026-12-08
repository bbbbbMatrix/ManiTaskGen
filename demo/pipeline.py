"""
Generation pipeline for the ManiTaskGen Gradio demo.

Reuses the repository's existing implementations end to end:

- Scene parsing:   ``src/preprocessing/maniskill_parser.ReplicaSceneParser``
- Scene graph:     ``src/core/gen_scene_graph.gen_multi_layer_graph_with_free_space``
- Process tasks:   ``src/core/process_based_task_generation.TaskGeneration``
- Outcome tasks:   ``src/core/outcome_based_task_generation.OutcomeBasedTaskGenerator``

No VLM is called anywhere in this module: object renaming is skipped (empty
rename dict) and outcome candidates are exported directly with
``voting_status: "not_run"``.

The built-in example's scene graph is cached at startup; every generation call
re-runs the original generators. Uploaded scenes are parsed in their own fresh
temp directory (no caching), so results always reflect the uploaded scene.
"""

import json
import os
import re
import sys
import threading
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
os.environ.setdefault("MPLBACKEND", "Agg")

from src.utils.config_manager import init_config, get_config  # noqa: E402
from src.preprocessing import RawSceneParserFactory  # noqa: E402
from src.core import gen_scene_graph  # noqa: E402
from src.core.process_based_task_generation import TaskGeneration  # noqa: E402
from src.core.outcome_based_task_generation import (  # noqa: E402
    OutcomeBasedTaskGenerator,
)

from scene_pack import ScenePackError, scene_id_from_entry  # noqa: E402

BUILTIN_PACK_DIR = os.path.join(
    REPO_ROOT, "demo", "assets", "floorplan1_scene"
)
# Renamed AI2THOR iTHOR FloorPlan1_physics pack: every object template was
# renamed to '<category>_<id>' (see demo/assets/floorplan1_rename_dict.json,
# applied by scripts/rename_scene_zip.py in place of the VLM RenamingEngine),
# so outcome-based categories (text before the first '_') are object types.
BUILTIN_ENTRY = os.path.join(
    BUILTIN_PACK_DIR,
    "configs",
    "scenes",
    "iTHOR",
    "FloorPlan1_physics.scene_instance.json",
)
PATTERN_FILE = os.path.join(REPO_ROOT, "data", "templates", "manitask_ot200.txt")

# Serialise generation: the global ConfigManager is a process-wide singleton,
# and reusing one scene graph keeps memory usage predictable on free Spaces.
# RLock so that generate_from_pack can hold it across parse + graph + tasks
# (run_generation re-acquires it internally).
_GENERATION_LOCK = threading.RLock()

_builtin_cache = {}


class GenerationResult:
    def __init__(self):
        self.scene_id = None
        self.source = None  # "builtin" or "upload"
        self.process_tasks = []       # list of export dicts
        self.outcome_candidates = []  # list of export dicts
        self.timings = {}
        self.warnings = []
        self.jsonl_path = None
        self.stats = {}
        self.graph = None  # kept in memory for optional voting (not exported)
        self.voting_summary = None


def _init_global_config():
    """Initialise the global ConfigManager from the default config file."""
    init_config(os.path.join(REPO_ROOT, "config", "default_config.yml"))
    cfg = get_config()
    # VLM-free demo defaults
    cfg.use_renaming_engine = False
    cfg.process_based_task.use_level1_tasks = False


def _apply_pack_config(pack_dir: str):
    """Point the global config at an unpacked scene pack (paths absolute)."""
    cfg = get_config()
    saved = {
        "dataset_root_path": cfg.dataset_root_path,
        "object_config_path": cfg.object_config_path,
        "stage_path_prefix": cfg.stage_path_prefix,
        "urdf_path_prefix": cfg.urdf_path_prefix,
        "not_desired_objects": cfg.raw_scene.not_desired_objects,
        "desired_objects": cfg.raw_scene.desired_objects,
        "not_desired_articulations": cfg.raw_scene.not_desired_articulations,
        "desired_articulations": cfg.raw_scene.desired_articulations,
    }
    cfg.dataset_root_path = os.path.abspath(pack_dir)
    cfg.object_config_path = os.path.abspath(
        os.path.join(pack_dir, "configs", "objects")
    )
    cfg.stage_path_prefix = os.path.abspath(pack_dir)
    cfg.urdf_path_prefix = os.path.abspath(os.path.join(pack_dir, "urdf"))
    # Do not silently drop any objects for uploaded scenes.
    cfg.raw_scene.not_desired_objects = []
    cfg.raw_scene.desired_objects = []
    cfg.raw_scene.not_desired_articulations = []
    cfg.raw_scene.desired_articulations = []
    return saved


def _restore_pack_config(saved):
    cfg = get_config()
    for key, value in saved.items():
        if key.startswith(("not_desired", "desired")):
            setattr(cfg.raw_scene, key, value)
        else:
            setattr(cfg, key, value)


def _parse_pack(pack_dir: str, entry_path: str, work_dir: str) -> str:
    """Run the existing ReplicaSceneParser on a pack; return parsed JSON path."""
    os.makedirs(work_dir, exist_ok=True)
    parsed_path = os.path.join(work_dir, "scene_parsed.json")
    saved = _apply_pack_config(pack_dir)
    try:
        parser = RawSceneParserFactory.create_parser("replica")
        parser.parse_scene(entry_path, parsed_path)
    finally:
        _restore_pack_config(saved)
    return parsed_path


def build_scene_graph(pack_dir: str, entry_path: str, work_dir: str):
    """Parse a pack and build its scene graph (existing repo code)."""
    parsed_path = _parse_pack(pack_dir, entry_path, work_dir)
    with open(parsed_path, "r") as f:
        parsed = json.load(f)
    graph = gen_scene_graph.gen_multi_layer_graph_with_free_space(parsed)
    return graph, parsed_path


def _get_builtin_graph():
    """Build (once) and cache the built-in example's scene graph."""
    if "graph" not in _builtin_cache:
        graph, parsed_path = build_scene_graph(
            BUILTIN_PACK_DIR,
            BUILTIN_ENTRY,
            work_dir=os.path.join(REPO_ROOT, "output", "demo_builtin"),
        )
        _builtin_cache["graph"] = graph
        _builtin_cache["parsed_path"] = parsed_path
    return _builtin_cache["graph"]


# ---------------------------------------------------------------------------
# Task generation + export
# ---------------------------------------------------------------------------

def _process_task_records(task_gen) -> list:
    records = []
    for chain in task_gen.tasks:
        if chain is None or not getattr(chain, "subtask_list", None):
            continue
        steps, goals, types, items, destinations = [], [], [], set(), set()
        for st in chain.subtask_list:
            try:
                steps.append(st.__repr_rough__())
            except Exception:
                steps.append(str(st))
            try:
                goals.append(st.goal_primitive_expression.to_pddl_goal())
            except Exception:
                goals.append(None)
            try:
                types.append(st.type.name)
            except Exception:
                types.append(None)
            item_name = getattr(getattr(st, "item", None), "name", None)
            dest_name = getattr(getattr(st, "destination", None), "name", None)
            if item_name:
                items.add(item_name)
            if dest_name:
                destinations.add(dest_name)
        records.append(
            {
                "task_category": "process_based",
                "instruction": ", THEN ".join(steps),
                "steps": steps,
                "goal": [g for g in goals if g],
                "task_types": types,
                "entities": {
                    "items": sorted(items),
                    "destinations": sorted(destinations),
                },
            }
        )
    return records


def _outcome_task_records(generator) -> list:
    pattern_index = {id(p): i for i, p in enumerate(generator.task_pattern_list)}
    records = []
    for task in generator.task_list:
        if task.task_description is None:
            continue
        if "[PLATFORM" in task.task_description or re_unreplaced(
            task.task_description
        ):
            # Unreplaced template slots should not be exported.
            continue
        platforms = [p.platform_name for p in task.platform_list or []]
        mlos = [
            m.multilayer_object_name for m in task.multi_layer_object_list or []
        ]
        records.append(
            {
                "task_category": "outcome_candidate",
                "instruction": task.task_description,
                "pattern_id": pattern_index.get(id(task.task_pattern)),
                "pattern_text": task.task_pattern.task_pattern,
                "bound_entities": {
                    "platforms": platforms,
                    "multilayer_objects": mlos,
                },
                "voting_status": "not_run",
            }
        )
    return records


def re_unreplaced(text: str) -> bool:
    """Detect unreplaced template slots like [SUB-PLATFORM-OBJECTS00]."""
    leftovers = re.findall(r"\[[A-Z0-9\-_]+\]", text)
    # "[ROOM]" is a literal part of some pattern texts, keep it.
    leftovers = [x for x in leftovers if x != "[ROOM]"]
    return bool(leftovers)


def export_jsonl(result) -> str:
    """(Re)write tasks.jsonl for the current result state and return its path."""
    scene_id = result.scene_id
    os.makedirs(os.path.dirname(os.path.abspath(result.jsonl_path)), exist_ok=True)
    with open(result.jsonl_path, "w", encoding="utf-8") as f:
        for i, rec in enumerate(result.process_tasks):
            rec = {"task_id": f"{scene_id}_process_{i:03d}", **rec}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        for i, rec in enumerate(result.outcome_candidates):
            rec = {"task_id": f"{scene_id}_outcome_{i:03d}", **rec}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return result.jsonl_path


def run_generation(
    source: str,
    graph,
    scene_id: str,
    work_dir: str,
    max_process_tasks: int = 20,
    process_task_length: int = 3,
    outcome_per_pattern: int = 3,
    process_seed: int = None,
    outcome_seed: int = None,
) -> GenerationResult:
    """Run both generators on ``graph`` and export results.

    Every call re-runs the original generators (the graph may be cached for
    the built-in example, but generation itself is always fresh).
    """
    import random

    result = GenerationResult()
    result.source = source
    result.scene_id = scene_id

    with _GENERATION_LOCK:
        if process_seed is not None:
            random.seed(process_seed)
        t0 = time.perf_counter()
        task_gen = TaskGeneration(graph)
        task_gen.generate_task(
            task_length=process_task_length, max_task_num=max_process_tasks
        )
        t1 = time.perf_counter()
        result.process_tasks = _process_task_records(task_gen)
        result.timings["process_based"] = round(t1 - t0, 2)

        if outcome_seed is not None:
            random.seed(outcome_seed)
        t2 = time.perf_counter()
        obt_gen = OutcomeBasedTaskGenerator(scene_graph=graph)
        if not os.path.isfile(PATTERN_FILE):
            raise ScenePackError(
                f"ManiTaskOT-200 pattern file not found: {PATTERN_FILE}"
            )
        obt_gen.load_task_patterns(PATTERN_FILE)
        obt_gen.generate_task_with_all_patterns(task_num=outcome_per_pattern)
        t3 = time.perf_counter()
        result.outcome_candidates = _outcome_task_records(obt_gen)
        result.timings["outcome_based"] = round(t3 - t2, 2)

    if not result.outcome_candidates:
        result.warnings.append(
            "No outcome-based templates could be bound to this scene. "
            "Outcome tasks need platforms with objects on them (categories "
            "are derived from object names before the first '_', e.g. "
            "'book_red_0' -> 'book'). Process-based tasks may still be "
            "available above."
        )

    result.graph = graph

    # ---- export tasks.jsonl ----
    os.makedirs(work_dir, exist_ok=True)
    result.jsonl_path = os.path.join(work_dir, "tasks.jsonl")
    export_jsonl(result)

    result.stats = {
        "scene_id": scene_id,
        "source": source,
        "process_count": len(result.process_tasks),
        "outcome_count": len(result.outcome_candidates),
        "timings_seconds": result.timings,
    }
    return result


def generate_from_pack(
    pack_dir: str,
    entry_path: str,
    work_dir: str,
    **options,
) -> GenerationResult:
    """Full pipeline for an uploaded pack: parse + graph + tasks (no cache)."""
    # Hold the lock across the whole upload pipeline: parsing mutates the
    # global ConfigManager (pack-specific paths), so it must not interleave
    # with another request.
    with _GENERATION_LOCK:
        graph, _ = build_scene_graph(pack_dir, entry_path, work_dir)
        scene_id = scene_id_from_entry(entry_path)
        return run_generation(
            source="upload",
            graph=graph,
            scene_id=scene_id,
            work_dir=work_dir,
            **options,
        )


def generate_builtin(**options) -> GenerationResult:
    """Generation from the built-in example (cached graph, fresh generation)."""
    graph = _get_builtin_graph()
    scene_id = scene_id_from_entry(BUILTIN_ENTRY)
    work_dir = os.path.join(
        REPO_ROOT, "output", "demo_runs", "builtin", str(int(time.time() * 1000))
    )
    return run_generation(
        source="builtin", graph=graph, scene_id=scene_id, work_dir=work_dir, **options
    )
