import pandas as pd
from typing import List, Dict, Any, Optional
from ..utils.data_models import EvaluationResult, EvaluationMethod


class ExactMatchEvaluator:
    def __init__(self):
        self.method = EvaluationMethod.EXACT_MATCH
    
    def evaluate(
        self, 
        llm_data: pd.DataFrame, 
        ground_truth_data: pd.DataFrame, 
        study_id_column: str,
        variable_columns: List[str]
    ) -> List[EvaluationResult]:
        """
        Evaluate LLM extractions against ground truth using exact string matching.
        
        Args:
            llm_data: DataFrame with LLM extractions
            ground_truth_data: DataFrame with ground truth values
            study_id_column: Column name for study ID matching
            variable_columns: List of variable columns to evaluate
            
        Returns:
            List of EvaluationResult objects
        """
        results = []
        
        # Merge data on study_id
        merged_data = pd.merge(
            llm_data, 
            ground_truth_data, 
            on=study_id_column, 
            how='outer', 
            suffixes=('_llm', '_gt')
        )
        
        for _, row in merged_data.iterrows():
            study_id = row[study_id_column]
            
            for variable in variable_columns:
                llm_col = f"{variable}_llm" if f"{variable}_llm" in merged_data.columns else variable
                gt_col = f"{variable}_gt" if f"{variable}_gt" in merged_data.columns else variable
                
                llm_value = self._clean_value(row.get(llm_col))
                gt_value = self._clean_value(row.get(gt_col))
                
                match_result = self._evaluate_match(llm_value, gt_value)
                
                results.append(EvaluationResult(
                    study_id=study_id,
                    variable=variable,
                    ground_truth_value=gt_value,
                    llm_extraction_value=llm_value,
                    evaluation_method=self.method,
                    match_result=match_result,
                    similarity_score=1.0 if match_result else 0.0 if match_result is not None else None,
                    notes=self._get_evaluation_note(llm_value, gt_value, match_result)
                ))
        
        return results
    
    def _clean_value(self, value: Any) -> Optional[str]:
        """Clean and normalize values for comparison."""
        if pd.isna(value) or value is None:
            return None
        
        # Convert to string and strip whitespace
        cleaned = str(value).strip()
        
        # Return None for empty strings
        if cleaned == "" or cleaned.lower() in ["nan", "none", "null"]:
            return None
            
        return cleaned
    
    def _evaluate_match(self, llm_value: Optional[str], gt_value: Optional[str]) -> Optional[bool]:
        """
        Evaluate if LLM extraction matches ground truth.
        
        Returns:
            True: Exact match
            False: Values exist but don't match
            None: At least one value is missing
        """
        if llm_value is None and gt_value is None:
            return None  # Both missing
        elif llm_value is None or gt_value is None:
            return None  # One missing
        else:
            return llm_value.lower() == gt_value.lower()  # Case-insensitive comparison
    
    def _get_evaluation_note(self, llm_value: Optional[str], gt_value: Optional[str], match_result: Optional[bool]) -> str:
        """Generate descriptive note for the evaluation."""
        if llm_value is None and gt_value is None:
            return "Both values missing"
        elif llm_value is None:
            return "LLM extraction missing (missingness)"
        elif gt_value is None:
            return "Ground truth missing (potential hallucination)"
        elif match_result:
            return "Exact match"
        else:
            return "Values present but do not match"