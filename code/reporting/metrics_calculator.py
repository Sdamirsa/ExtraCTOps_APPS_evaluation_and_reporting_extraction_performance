import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict
from ..utils.data_models import (
    EvaluationResult, VariableMetrics, OverallMetrics, 
    ConfusionMatrix, EvaluationReport, EvaluationMethod
)
from datetime import datetime


class MetricsCalculator:
    def __init__(self):
        pass
    
    def calculate_metrics(self, evaluations: List[EvaluationResult]) -> EvaluationReport:
        """Calculate comprehensive metrics from evaluation results."""
        if not evaluations:
            raise ValueError("No evaluation results provided")
        
        # Group evaluations by variable
        variable_groups = defaultdict(list)
        for eval_result in evaluations:
            variable_groups[eval_result.variable].append(eval_result)
        
        # Calculate variable-level metrics
        variable_metrics = []
        for variable, eval_list in variable_groups.items():
            metrics = self._calculate_variable_metrics(variable, eval_list)
            variable_metrics.append(metrics)
        
        # Calculate overall metrics
        overall_metrics = self._calculate_overall_metrics(evaluations, variable_metrics)
        
        # Create evaluation report
        report = EvaluationReport(
            evaluation_method=evaluations[0].evaluation_method,
            timestamp=datetime.now().isoformat(),
            variable_metrics=variable_metrics,
            overall_metrics=overall_metrics,
            raw_evaluations=evaluations
        )
        
        return report
    
    def _calculate_variable_metrics(self, variable: str, evaluations: List[EvaluationResult]) -> VariableMetrics:
        """Calculate metrics for a single variable."""
        total_cases = len(evaluations)
        
        # Initialize counters
        correct = 0
        incorrect = 0
        missing = 0
        hallucination = 0
        
        # Count each case type
        for eval_result in evaluations:
            gt_value = eval_result.ground_truth_value
            llm_value = eval_result.llm_extraction_value
            match_result = eval_result.match_result
            
            if gt_value is None and llm_value is None:
                missing += 1
            elif gt_value is None and llm_value is not None:
                hallucination += 1
            elif gt_value is not None and llm_value is None:
                missing += 1
            elif match_result is True:
                correct += 1
            elif match_result is False:
                incorrect += 1
            else:
                missing += 1
        
        # Create confusion matrix
        confusion_matrix = ConfusionMatrix(
            correct=correct,
            incorrect=incorrect,
            missing=missing,
            hallucination=hallucination
        )
        
        # Calculate metrics
        accuracy = correct / total_cases if total_cases > 0 else 0.0
        hallucination_rate = hallucination / total_cases if total_cases > 0 else 0.0
        missingness_rate = missing / total_cases if total_cases > 0 else 0.0
        
        # Extraction accuracy (correct / (correct + incorrect))
        extraction_cases = correct + incorrect
        extraction_accuracy = correct / extraction_cases if extraction_cases > 0 else 0.0
        
        # F1 Score calculation using confusion matrix
        f1_score = self._calculate_f1_score(confusion_matrix)
        
        return VariableMetrics(
            variable=variable,
            total_cases=total_cases,
            accuracy=accuracy,
            accuracy_count=correct,
            hallucination=hallucination_rate,
            hallucination_count=hallucination,
            missingness=missingness_rate,
            missingness_count=missing,
            extraction_accuracy=extraction_accuracy,
            extraction_accuracy_count=extraction_cases,
            f1_score=f1_score,
            confusion_matrix=confusion_matrix
        )
    
    def _calculate_overall_metrics(self, evaluations: List[EvaluationResult], variable_metrics: List[VariableMetrics]) -> OverallMetrics:
        """Calculate overall metrics across all variables."""
        total_cases = len(evaluations)
        
        # Aggregate confusion matrix
        overall_confusion = ConfusionMatrix()
        for var_metrics in variable_metrics:
            overall_confusion.correct += var_metrics.confusion_matrix.correct
            overall_confusion.incorrect += var_metrics.confusion_matrix.incorrect
            overall_confusion.missing += var_metrics.confusion_matrix.missing
            overall_confusion.hallucination += var_metrics.confusion_matrix.hallucination
        
        # Micro metrics (aggregate across all variables)
        micro_accuracy = overall_confusion.correct / total_cases if total_cases > 0 else 0.0
        micro_hallucination = overall_confusion.hallucination / total_cases if total_cases > 0 else 0.0
        micro_missingness = overall_confusion.missing / total_cases if total_cases > 0 else 0.0
        
        extraction_cases = overall_confusion.correct + overall_confusion.incorrect
        micro_extraction_accuracy = overall_confusion.correct / extraction_cases if extraction_cases > 0 else 0.0
        micro_f1 = self._calculate_f1_score(overall_confusion)
        
        # Macro metrics (average across variables)
        macro_accuracy = np.mean([vm.accuracy for vm in variable_metrics])
        macro_hallucination = np.mean([vm.hallucination for vm in variable_metrics])
        macro_missingness = np.mean([vm.missingness for vm in variable_metrics])
        macro_extraction_accuracy = np.mean([vm.extraction_accuracy for vm in variable_metrics])
        macro_f1 = np.mean([vm.f1_score for vm in variable_metrics])
        
        return OverallMetrics(
            total_cases=total_cases,
            micro_accuracy=micro_accuracy,
            macro_accuracy=macro_accuracy,
            micro_hallucination=micro_hallucination,
            macro_hallucination=macro_hallucination,
            micro_missingness=micro_missingness,
            macro_missingness=macro_missingness,
            micro_extraction_accuracy=micro_extraction_accuracy,
            macro_extraction_accuracy=macro_extraction_accuracy,
            micro_f1=micro_f1,
            macro_f1=macro_f1,
            overall_confusion_matrix=overall_confusion
        )
    
    def _calculate_f1_score(self, confusion_matrix: ConfusionMatrix) -> float:
        """Calculate F1 score from confusion matrix."""
        tp = confusion_matrix.correct
        fp = confusion_matrix.incorrect + confusion_matrix.hallucination
        fn = confusion_matrix.missing
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return f1
    
    def create_summary_dataframe(self, report: EvaluationReport) -> pd.DataFrame:
        """Create a summary DataFrame for the report."""
        rows = []
        
        # Variable-level metrics
        for var_metrics in report.variable_metrics:
            cm = var_metrics.confusion_matrix
            row = {
                'Variable': var_metrics.variable,
                'Type': 'Variable',
                'Total_Cases': var_metrics.total_cases,
                'Accuracy': f"{var_metrics.accuracy_count}/{var_metrics.total_cases} ({var_metrics.accuracy:.2%})",
                'Hallucination': f"{var_metrics.hallucination_count}/{var_metrics.total_cases} ({var_metrics.hallucination:.2%})",
                'Missingness': f"{var_metrics.missingness_count}/{var_metrics.total_cases} ({var_metrics.missingness:.2%})",
                'Extraction_Accuracy': f"{var_metrics.extraction_accuracy_count}/{var_metrics.total_cases} ({var_metrics.extraction_accuracy:.2%})",
                'F1_Score': f"{var_metrics.f1_score:.3f}",
                'Confusion_Matrix': f"Correct: {cm.correct}, Incorrect: {cm.incorrect}, Missing: {cm.missing}, Hallucination: {cm.hallucination}"
            }
            rows.append(row)
        
        # Overall metrics
        overall = report.overall_metrics
        cm_overall = overall.overall_confusion_matrix
        
        # Micro metrics
        micro_row = {
            'Variable': 'OVERALL_MICRO',
            'Type': 'Micro',
            'Total_Cases': overall.total_cases,
            'Accuracy': f"{cm_overall.correct}/{overall.total_cases} ({overall.micro_accuracy:.2%})",
            'Hallucination': f"{cm_overall.hallucination}/{overall.total_cases} ({overall.micro_hallucination:.2%})",
            'Missingness': f"{cm_overall.missing}/{overall.total_cases} ({overall.micro_missingness:.2%})",
            'Extraction_Accuracy': f"{cm_overall.correct + cm_overall.incorrect}/{overall.total_cases} ({overall.micro_extraction_accuracy:.2%})",
            'F1_Score': f"{overall.micro_f1:.3f}",
            'Confusion_Matrix': f"Correct: {cm_overall.correct}, Incorrect: {cm_overall.incorrect}, Missing: {cm_overall.missing}, Hallucination: {cm_overall.hallucination}"
        }
        rows.append(micro_row)
        
        # Macro metrics
        macro_row = {
            'Variable': 'OVERALL_MACRO',
            'Type': 'Macro',
            'Total_Cases': overall.total_cases,
            'Accuracy': f"N/A ({overall.macro_accuracy:.2%})",
            'Hallucination': f"N/A ({overall.macro_hallucination:.2%})",
            'Missingness': f"N/A ({overall.macro_missingness:.2%})",
            'Extraction_Accuracy': f"N/A ({overall.macro_extraction_accuracy:.2%})",
            'F1_Score': f"{overall.macro_f1:.3f}",
            'Confusion_Matrix': "Average across variables"
        }
        rows.append(macro_row)
        
        return pd.DataFrame(rows)