import threading
import time

import pytest

from task_queue import Task, TaskQueue


# ---------------------------------------------------------------------------
# Diamond DAG — true parallelism
# ---------------------------------------------------------------------------

def test_diamond_dag_b_and_c_run_in_parallel():
    """B and C both depend only on A; D depends on both. B and C must overlap."""
    timings: dict[str, tuple[float, float]] = {}
    lock = threading.Lock()

    def task_a():
        return "a_result"

    def task_b(a):
        start = time.monotonic()
        time.sleep(0.15)
        end = time.monotonic()
        with lock:
            timings["b"] = (start, end)
        return "b_result"

    def task_c(a):
        start = time.monotonic()
        time.sleep(0.15)
        end = time.monotonic()
        with lock:
            timings["c"] = (start, end)
        return "c_result"

    def task_d(b, c):
        return f"{b}+{c}"

    tasks = [
        Task("a", task_a),
        Task("b", task_b, depends_on=["a"]),
        Task("c", task_c, depends_on=["a"]),
        Task("d", task_d, depends_on=["b", "c"]),
    ]

    results = TaskQueue().submit(tasks)

    assert results["a"] == "a_result"
    assert results["b"] == "b_result"
    assert results["c"] == "c_result"
    assert results["d"] == "b_result+c_result"

    b_start, b_end = timings["b"]
    c_start, c_end = timings["c"]

    # intervals [b_start, b_end] and [c_start, c_end] must overlap
    assert b_start < c_end and c_start < b_end, (
        f"B and C did not run in parallel: B={timings['b']}, C={timings['c']}"
    )


# ---------------------------------------------------------------------------
# Retry then succeed — downstream still gets both inputs
# ---------------------------------------------------------------------------

def test_retry_then_succeed_downstream_receives_both_inputs():
    """B fails on the first attempt and succeeds on the second. D must receive
    both b and c as keyword arguments with their correct values."""
    b_call_count = [0]

    def task_a():
        return "a"

    def task_b(a):
        b_call_count[0] += 1
        if b_call_count[0] == 1:
            raise RuntimeError("transient failure")
        return "b_ok"

    def task_c(a):
        return "c_ok"

    def task_d(b, c):
        return {"got_b": b, "got_c": c}

    tasks = [
        Task("a", task_a),
        Task("b", task_b, depends_on=["a"], max_retries=2),
        Task("c", task_c, depends_on=["a"]),
        Task("d", task_d, depends_on=["b", "c"]),
    ]

    q = TaskQueue()
    results = q.submit(tasks)

    assert results["b"] == "b_ok"
    assert results["c"] == "c_ok"
    assert results["d"] == {"got_b": "b_ok", "got_c": "c_ok"}
    assert b_call_count[0] == 2  # failed once, succeeded on retry

    log_by_id = {e["task_id"]: e for e in q.get_log()}
    assert log_by_id["b"]["status"] == "success"
    assert log_by_id["b"]["attempts"] == 2
