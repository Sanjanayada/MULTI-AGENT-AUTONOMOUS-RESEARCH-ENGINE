from typing import Annotated, List, TypedDict
import operator

class AgentState(TypedDict):
    query: str
    context: Annotated[List[str], operator.add]
    report: str
    critique: str
    confidence_score: float
    iterations: int
    status: str