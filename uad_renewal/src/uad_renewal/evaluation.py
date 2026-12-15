"""Metrics for labeled examples. Discovery sees only the trace."""
from collections import Counter
from dataclasses import dataclass

from . import Criteria, discover, strongest


@dataclass(frozen=True)
class Scores:
    targets: int
    matched: int
    extra: int
    unique: int
    ranked_correct: int
    ranked_extra: int
    candidates: int
    tested: int


def evaluate(example, *, criteria=Criteria()):
    """Count exact paths, unique replies and optional full-sample ranking separately."""
    result = discover(*example.trace, criteria=criteria)
    found = {hit.path for hit in result.hits}
    ranked = strongest(example.trace.values, result.hits)
    expected = set(example.targets)
    matched = found & expected
    degree = Counter(path.reply for path in found)
    return Scores(targets=len(expected), matched=len(matched), extra=len(found-expected),
                  unique=sum(degree[path.reply] == 1 for path in matched),
                  ranked_correct=len(ranked & expected), ranked_extra=len(ranked-expected),
                  candidates=result.candidates, tested=result.tested)
