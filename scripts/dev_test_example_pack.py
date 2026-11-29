"""Dev test: parse the built-in example pack and build its scene graph."""

import os
import sys
import time
import pickle

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
os.environ.setdefault("MPLBACKEND", "Agg")

from src.utils.config_manager import init_config, get_config
from src.preprocessing import RawSceneParserFactory
from src.core import gen_scene_graph

PACK = os.path.join(REPO, "demo", "assets", "example_scene")
ENTRY = os.path.join(PACK, "configs", "scenes", "demo_studio.scene_instance.json")
WORK = "/tmp/manitaskgen_example_run"


def main():
    os.makedirs(WORK, exist_ok=True)
    init_config(os.path.join(REPO, "config", "default_config.yml"))
    cfg = get_config()
    cfg.dataset_root_path = PACK
    cfg.object_config_path = os.path.join(PACK, "configs", "objects")
    cfg.stage_path_prefix = PACK
    cfg.urdf_path_prefix = os.path.join(PACK, "urdf")
    cfg.raw_scene.not_desired_objects = []
    cfg.raw_scene.desired_objects = []
    cfg.raw_scene.not_desired_articulations = []
    cfg.raw_scene.desired_articulations = []

    parsed_path = os.path.join(WORK, "scene_parsed.json")
    parser = RawSceneParserFactory.create_parser("replica")
    parser.parse_scene(ENTRY, parsed_path)

    parsed = __import__("json").load(open(parsed_path))
    print("[test] background:", parsed["background_file_path"])
    print("[test] instances:", len(parsed["object_instances"]))

    t0 = time.perf_counter()
    graph = gen_scene_graph.gen_multi_layer_graph_with_free_space(parsed)
    print(f"[test] graph in {time.perf_counter() - t0:.1f}s")
    print(f"[test] nodes: {sorted(graph.nodes.keys())}")
    print(f"[test] platforms: {sorted(graph.platforms.keys())}")
    mlos = [n for n in graph.nodes.values() if n.is_multilayer_object()]
    print(f"[test] multilayer objects: {[n.name for n in mlos]}")
    with open(os.path.join(WORK, "scene_graph.pkl"), "wb") as f:
        pickle.dump(graph, f)


if __name__ == "__main__":
    main()
