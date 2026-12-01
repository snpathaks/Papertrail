from typing import Any, TypedDict


class PaperTrailState(TypedDict, total=False):
    query: str
    expanded_queries: list[str]
    attempts: int
    papers: list[dict]
    selected: list[dict]
    extracted: list[dict]
    comparison: dict
    gaps: list[dict]
    review: str
    verification: dict
    issues: list[dict]
    progress_callback: Any
