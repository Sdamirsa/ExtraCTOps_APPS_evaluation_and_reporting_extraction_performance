import json
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any
from pathlib import Path
from .data_models import EvaluationResult, EvaluationReport


class DataHandler:
    def __init__(self, output_dir: str = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def save_evaluations(self, evaluations: List[EvaluationResult], method_name: str) -> str:
        """Save evaluation results to JSON file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"evaluations_{method_name}_{timestamp}.json"
        filepath = self.output_dir / filename
        
        # Convert to dict for JSON serialization
        data = [eval_result.dict() for eval_result in evaluations]
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
            
        return str(filepath)
    
    def load_evaluations(self, filepath: str) -> List[EvaluationResult]:
        """Load evaluation results from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
            
        return [EvaluationResult(**item) for item in data]
    
    def save_evaluation_report(self, report: EvaluationReport) -> str:
        """Save complete evaluation report to JSON file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"evaluation_report_{report.evaluation_method}_{timestamp}.json"
        filepath = self.output_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(report.dict(), f, indent=2, default=str)
            
        return str(filepath)
    
    def evaluations_to_csv(self, evaluations: List[EvaluationResult], filepath: str = None) -> str:
        """Convert evaluation results to CSV format."""
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = self.output_dir / f"evaluations_{timestamp}.csv"
        
        # Convert to DataFrame
        data = []
        for eval_result in evaluations:
            data.append({
                'study_id': eval_result.study_id,
                'variable': eval_result.variable,
                'ground_truth_value': eval_result.ground_truth_value,
                'llm_extraction_value': eval_result.llm_extraction_value,
                'evaluation_method': eval_result.evaluation_method,
                'match_result': eval_result.match_result,
                'similarity_score': eval_result.similarity_score,
                'notes': eval_result.notes
            })
        
        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)
        
        return str(filepath)
    
    def load_data_file(self, file_path: str, file_type: str = None) -> pd.DataFrame:
        """Load data file (CSV, JSON, or Excel)."""
        file_path = Path(file_path)
        
        if file_type is None:
            file_type = file_path.suffix.lower()
        
        if file_type in ['.csv']:
            return pd.read_csv(file_path)
        elif file_type in ['.json']:
            return pd.read_json(file_path)
        elif file_type in ['.xlsx', '.xls']:
            return pd.read_excel(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
    
    def get_available_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of available columns from DataFrame."""
        return df.columns.tolist()
    
    def validate_data_compatibility(self, llm_df: pd.DataFrame, gt_df: pd.DataFrame, study_id_col: str) -> Dict[str, Any]:
        """Validate that the two datasets are compatible for evaluation."""
        validation_result = {
            "compatible": True,
            "issues": [],
            "warnings": []
        }
        
        # Check if study_id column exists in both datasets
        if study_id_col not in llm_df.columns:
            validation_result["compatible"] = False
            validation_result["issues"].append(f"Study ID column '{study_id_col}' not found in LLM data")
            
        if study_id_col not in gt_df.columns:
            validation_result["compatible"] = False
            validation_result["issues"].append(f"Study ID column '{study_id_col}' not found in ground truth data")
        
        if validation_result["compatible"]:
            # Check for overlapping study IDs
            llm_ids = set(llm_df[study_id_col].dropna())
            gt_ids = set(gt_df[study_id_col].dropna())
            
            overlap = llm_ids.intersection(gt_ids)
            llm_only = llm_ids - gt_ids
            gt_only = gt_ids - llm_ids
            
            if len(overlap) == 0:
                validation_result["compatible"] = False
                validation_result["issues"].append("No overlapping study IDs found between datasets")
            else:
                validation_result["warnings"].append(f"Found {len(overlap)} overlapping study IDs")
                
            if len(llm_only) > 0:
                validation_result["warnings"].append(f"{len(llm_only)} study IDs only in LLM data")
                
            if len(gt_only) > 0:
                validation_result["warnings"].append(f"{len(gt_only)} study IDs only in ground truth data")
        
        return validation_result