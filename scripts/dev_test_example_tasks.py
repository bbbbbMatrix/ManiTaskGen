"""Dev test: run process + outcome generation on the example-pack scene graph."""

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
    with open("/tmp/manitaskgen_example_run/scene_graph.pkl", "rb") as f:
        graph = pickle.load(f)

    t0 = time.perf_counter()
    gen = process_based_task_generation.TaskGeneration(graph)
    gen.generate_task(task_length=3, max_task_num=10)
    t1 = time.perf_counter()
    print(f"[test] process tasks: {len(gen.tasks)} in {t1 - t0:.1f}s")
    for i, task in enumerate(gen.tasks[:5]):
        goals = []
        for st in task.subtask_list:
            try:
                goals.append(st.goal_primitive_expression.to_pddl_goal())
            except Exception:
                goals.append("?")
        print(f"  [p{i}] {task.__repr_rough__()}")
        print(f"       goals: {goals}")

    t2 = time.perf_counter()
    obt = OutcomeBasedTaskGenerator(scene_graph=graph)
    obt.load_task_patterns("data/templates/manitask_ot200.txt")
    obt.generate_task_with_all_patterns(task_num=3)
    t3 = time.perf_counter()
    valid = [t for t in obt.task_list if t.task_description]
    print(f"[test] outcome candidates: {len(valid)} in {t3 - t2:.1f}s")
    pattern_ids = set()
    for t in valid:
        for pid, p in enumerate(obt.task_pattern_list):
            if p is t.task_pattern:
                pattern_ids.add(pid)
                break
    print(f"[test] distinct patterns bound: {len(pattern_ids)}")
    for t in valid[:8]:
        print(f"  [o] {t.task_description}")


if __name__ == "__main__":
    main()
