import operator
from typing import Annotated, Any, TypedDict


class Step(TypedDict, total=False):
    agent: str
    summary: str
    output: dict
    latency_ms: int
    tokens: int


class PipelineState(TypedDict, total=False):
    query: str
    condition: str                 # A | B | C | D
    use_verifier: bool

    intent: str                    # comparative | safety | general | analysis
    mentions: list[dict]           # normalised entity mentions
    treatment_ids: list[int]
    condition_ids: list[int]
    comparator_drug_ids: list[int]
    urgent: list[str]              # emergency red flags detected in the question
    guidance_ids: list[str]        # MedlinePlus clinical_guidance evidence for the condition(s)

    ayurveda_hits: list[dict]
    modern_hits: list[dict]
    graph_context: list[dict]
    bundle: list[dict]             # merged, reranked evidence (schema dicts)
    safety: dict                   # flagged safety evidence ids + interaction warnings
    analysis: dict                 # Data Analysis Agent output (Prakriti intent)

    draft: dict                    # synthesis output {summary, claims}
    attempt: int
    verdicts: list[dict]
    failing: list[dict]
    history: list[dict]            # earlier attempts (claims + verdicts) for the trace

    prompt_tokens: Annotated[int, operator.add]
    completion_tokens: Annotated[int, operator.add]
    trace: Annotated[list[Step], operator.add]
    report: dict[str, Any]
