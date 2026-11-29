"""Dev test: build scene graph headless (no SAPIEN scene, no VLM) from entities JSON."""

import os
import sys
import time
import pickle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
os.environ.setdefault("MPLBACKEND", "Agg")

from src.core import gen_scene_graph

def main(entity_json_path: str, out_pkl: str):
    t0 = time.perf_counter()
    json_data = gen_scene_graph.load_json_file(entity_json_path)
    scene_graph = gen_scene_graph.gen_multi_layer_graph_with_free_space(json_data)
    t1 = time.perf_counter()
    print(f"[test] scene graph built in {t1 - t0:.1f}s")
    print(f"[test] #nodes={len(scene_graph.nodes)} #platforms={len(scene_graph.platforms)}")
    with open(out_pkl, "wb") as f:
        pickle.dump(scene_graph, f)
    print(f"[test] saved to {out_pkl}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
