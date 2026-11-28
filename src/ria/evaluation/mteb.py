"""MTEB v2 / MMTEB integration wrapper."""

from __future__ import annotations

from typing import Any


def run_mteb_evaluation(
    model_wrapper: Any,
    tasks: list[str] | None = None,
    output_folder: str = "artifacts/mteb_results",
) -> dict[str, Any]:
    """Run official mteb evaluation if `mteb` is installed."""
    try:
        import mteb
    except ImportError as exc:
        raise ImportError(
            "mteb package is required for MTEB evaluation. Install with `pip install mteb`."
        ) from exc

    task_list = tasks or ["SciFact", "NFCorpus"]
    selected_tasks = mteb.get_tasks(tasks=task_list)
    evaluation = mteb.MTEB(tasks=selected_tasks)
    results = evaluation.run(model_wrapper, output_folder=output_folder)
    return {"tasks": task_list, "results": [str(r) for r in results]}
