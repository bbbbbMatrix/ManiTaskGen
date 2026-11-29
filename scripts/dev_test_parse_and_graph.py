"""Dev test: parse apt_0 scene instance -> scene_parsed.json, then build scene graph headless."""

import os
import sys
import json
import time
import pickle

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
os.environ.setdefault("MPLBACKEND", "Agg")

from src.utils.config_manager import ConfigManager
from src.preprocessing import RawSceneParserFactory
from src.core import gen_scene_graph


def main():
    config_manager = ConfigManager(
        config_file_path="config/default_config.yml", run_dir="/tmp/manitaskgen_demo_run"
    )
    cfg = config_manager.config
    input_json_path = cfg.input_json_path
    output_json_path = "/tmp/manitaskgen_demo_run/scene_parsed.json"

    t0 = time.perf_counter()
    parser = RawSceneParserFactory.create_parser("replica")
    parser.parse_scene(input_json_path, output_json_path)
    t1 = time.perf_counter()
    print(f"[test] parse: {t1 - t0:.1f}s -> {output_json_path}")

    json_data = gen_scene_graph.load_json_file(output_json_path)
    scene_graph = gen_scene_graph.gen_multi_layer_graph_with_free_space(json_data)
    t2 = time.perf_counter()
    print(f"[test] scene graph built in {t2 - t1:.1f}s")
    print(f"[test] #nodes={len(scene_graph.nodes)} #platforms={len(scene_graph.platforms)}")
    with open("/tmp/manitaskgen_demo_run/scene_graph.pkl", "wb") as f:
        pickle.dump(scene_graph, f)
    print("[test] saved /tmp/manitaskgen_demo_run/scene_graph.pkl")


if __name__ == "__main__":
    main()
