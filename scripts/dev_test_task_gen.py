"""Dev test: run process-based and outcome-based generation on the cached scene graph (no VLM, no render)."""

import os
import sys
import time
import pickle

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
os.environ.setdefault("MPLBACKEND", "Agg")

from src.core import process_based_task_generation
from src.core.outcome_based_task_generation import OutcomeBasedTaskGenerator


def main():
    with open("/tmp/manitaskgen_demo_run/scene_graph.pkl", "rb") as f:
        scene_graph = pickle.load(f)
    print(f"[test] graph: #nodes={len(scene_graph.nodes)} #platforms={len(scene_graph.platforms)}")

    # --- process-based ---
    t0 = time.perf_counter()
    gen = process_based_task_generation.TaskGeneration(scene_graph)
    gen.generate_task()
    t1 = time.perf_counter()
    print(f"[test] process tasks: {len(gen.tasks)} in {t1 - t0:.1f}s")
    for i, task in enumerate(gen.tasks[:3]):
        print(f"  [process {i}] {task.__repr_rough__()[:200]}")

    # --- outcome-based ---
    t2 = time.perf_counter()
    obt_gen = OutcomeBasedTaskGenerator(scene_graph=scene_graph)
    obt_gen.load_task_patterns("data/templates/manitask_ot200.txt")
    print(f"[test] outcome patterns loaded: {len(obt_gen.task_pattern_list)}")
    obt_gen.generate_task_with_all_patterns()
    t3 = time.perf_counter()
    valid = [t for t in obt_gen.task_list if t.task_description]
    none_cnt = len(obt_gen.task_list) - len(valid)
    print(f"[test] outcome candidates: {len(valid)} valid ({none_cnt} with None description) in {t3 - t2:.1f}s")
    for t in valid[:3]:
        print(f"  [outcome] {t.task_description[:160]}")


if __name__ == "__main__":
    main()
