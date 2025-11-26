from typing import Dict, Any, Optional, List
from pydantic import BaseModel
from enum import Enum


class EvaluationMethod(str, Enum):
    EXACT_MATCH = "exact_match"
    LLM_JUDGE = "llm_judge"
    EMBEDDING_SIMILARITY = "embedding_similarity"


class EvaluationResult(BaseModel):
    study_id: str
    variable: str
    ground_truth_value: Optional[str] = None
    llm_extraction_value: Optional[str] = None
    evaluation_method: EvaluationMethod
    match_result: Optional[bool] = None
    similarity_score: Optional[float] = None
    notes: Optional[str] = None


class ConfusionMatrix(BaseModel):
    correct: int = 0
    incorrect: int = 0
    missing: int = 0
    hallucination: int = 0


class VariableMetrics(BaseModel):
    variable: str
    total_cases: int
    accuracy: float
    accuracy_count: int
    hallucination: float
    hallucination_count: int
    missingness: float
    missingness_count: int
    extraction_accuracy: float
    extraction_accuracy_count: int
    f1_score: float
    confusion_matrix: ConfusionMatrix


class OverallMetrics(BaseModel):
    total_cases: int
    micro_accuracy: float
    macro_accuracy: float
    micro_hallucination: float
    macro_hallucination: float
    micro_missingness: float
    macro_missingness: float
    micro_extraction_accuracy: float
    macro_extraction_accuracy: float
    micro_f1: float
    macro_f1: float
    overall_confusion_matrix: ConfusionMatrix


class EvaluationReport(BaseModel):
    evaluation_method: EvaluationMethod
    timestamp: str
    variable_metrics: List[VariableMetrics]
    overall_metrics: OverallMetrics
    raw_evaluations: List[EvaluationResult]