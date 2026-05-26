from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Task:
    id: str
    fn: Callable[..., Any]
    depends_on: list[str] = field(default_factory=list)
    max_retries: int = 2


def _detect_cycles(tasks: list[Task]) -> None:
    """Raise ValueError if the dependency graph contains a cycle."""
    graph: dict[str, list[str]] = {t.id: t.depends_on for t in tasks}

    # DFS node states: 0 = unvisited, 1 = in current path, 2 = done
    state: dict[str, int] = {t.id: 0 for t in tasks}

    def dfs(node: str) -> None:
        state[node] = 1
        for dep in graph.get(node, []):
            if dep not in state:
                raise ValueError(f"Task '{node}' depends on unknown task '{dep}'")
            if state[dep] == 1:
                raise ValueError(f"Cycle detected: '{dep}' is part of a circular dependency")
            if state[dep] == 0:
                dfs(dep)
        state[node] = 2

    for task_id in list(state):
        if state[task_id] == 0:
            dfs(task_id)


class TaskQueue:
    def __init__(self, timeout_seconds: float = 300):
        self.timeout_seconds = timeout_seconds
        self._log: list[dict] = []

    def submit(self, tasks: list[Task]) -> dict[str, Any]:
        """Execute tasks respecting dependency order. Returns {task_id: result}."""
        _detect_cycles(tasks)

        task_map = {t.id: t for t in tasks}

        # successors[id] → task IDs that directly depend on id
        successors: dict[str, list[str]] = {t.id: [] for t in tasks}
        # how many unsatisfied deps each task still has
        pending_deps: dict[str, int] = {}
        for t in tasks:
            pending_deps[t.id] = len(t.depends_on)
            for dep in t.depends_on:
                successors[dep].append(t.id)

        results: dict[str, Any] = {}
        failed_or_skipped: set[str] = set()
        log_entries: list[dict] = []
        lock = threading.Lock()

        # fires when every task reaches a terminal state
        all_done = threading.Event()
        terminal_count = [0]

        def _mark_terminal() -> None:
            with lock:
                terminal_count[0] += 1
                if terminal_count[0] == len(tasks):
                    all_done.set()

        def _skip_downstream(task_id: str) -> None:
            """Recursively mark all unresolved dependents as skipped. Caller must hold lock."""
            for succ_id in successors[task_id]:
                if succ_id in results or succ_id in failed_or_skipped:
                    continue
                failed_or_skipped.add(succ_id)
                log_entries.append({
                    "task_id": succ_id,
                    "status": "skipped",
                    "start_time": None,
                    "end_time": None,
                    "attempts": 0,
                    "error": f"dependency '{task_id}' failed or was skipped",
                })
                terminal_count[0] += 1
                if terminal_count[0] == len(tasks):
                    all_done.set()
                _skip_downstream(succ_id)

        def _run(task_id: str) -> None:
            task = task_map[task_id]

            # snapshot dep results before entering retry loop
            with lock:
                dep_results = {dep: results[dep] for dep in task.depends_on}

            start_time = time.time()
            last_error: BaseException | None = None

            for attempt in range(task.max_retries + 1):
                try:
                    result = task.fn(**dep_results)
                    end_time = time.time()
                    with lock:
                        results[task_id] = result
                        log_entries.append({
                            "task_id": task_id,
                            "status": "success",
                            "start_time": start_time,
                            "end_time": end_time,
                            "attempts": attempt + 1,
                            "error": None,
                        })
                        # after success, unlock any successors whose last dep just finished
                        for succ_id in successors[task_id]:
                            pending_deps[succ_id] -= 1
                            if pending_deps[succ_id] == 0 and succ_id not in failed_or_skipped:
                                executor.submit(_run, succ_id)
                    _mark_terminal()
                    return
                except Exception as exc:
                    last_error = exc

            # all retries exhausted → fail and skip downstream
            end_time = time.time()
            with lock:
                failed_or_skipped.add(task_id)
                log_entries.append({
                    "task_id": task_id,
                    "status": "failed",
                    "start_time": start_time,
                    "end_time": end_time,
                    "attempts": task.max_retries + 1,
                    "error": str(last_error),
                })
                _skip_downstream(task_id)
            _mark_terminal()

        deadline = time.monotonic() + self.timeout_seconds
        executor = ThreadPoolExecutor()

        # seed with tasks that have no dependencies — use depends_on (immutable),
        # not pending_deps (mutable), to avoid a race where a worker decrements
        # pending_deps to 0 while the seeding loop is still iterating
        for t in tasks:
            if not t.depends_on:
                executor.submit(_run, t.id)

        all_done.wait(timeout=max(0.0, deadline - time.monotonic()))

        # timeout: mark anything still unresolved
        executor.shutdown(wait=False, cancel_futures=True)
        with lock:
            for t in tasks:
                if t.id not in results and t.id not in failed_or_skipped:
                    log_entries.append({
                        "task_id": t.id,
                        "status": "timeout",
                        "start_time": None,
                        "end_time": None,
                        "attempts": 0,
                        "error": "global timeout exceeded",
                    })

        self._log = log_entries
        return dict(results)

    def get_log(self) -> list[dict]:
        return list(self._log)
