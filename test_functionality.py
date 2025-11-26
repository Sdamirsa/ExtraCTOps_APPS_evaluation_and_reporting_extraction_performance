#!/usr/bin/env python3
"""
Test script for ExtraCTOps evaluation functionality.
"""

import sys
from pathlib import Path
import pandas as pd

# Add code directory to path
sys.path.append(str(Path(__file__).parent / "code"))

from code.evaluation.exact_match import ExactMatchEvaluator
from code.reporting.metrics_calculator import MetricsCalculator
from code.reporting.excel_reporter import ExcelReporter
from code.utils.data_handler import DataHandler


def test_basic_functionality():
    """Test basic functionality with sample data."""
    print("🧪 Testing ExtraCTOps functionality...")
    
    # Load sample data
    llm_data_path = "data/sample_data/llm_output/sample_llm_extractions.csv"
    gt_data_path = "data/sample_data/ground_truth/sample_ground_truth.csv"
    
    try:
        llm_data = pd.read_csv(llm_data_path)
        gt_data = pd.read_csv(gt_data_path)
        print(f"✅ Loaded LLM data: {llm_data.shape}")
        print(f"✅ Loaded GT data: {gt_data.shape}")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return False
    
    # Initialize components
    data_handler = DataHandler()
    evaluator = ExactMatchEvaluator()
    calculator = MetricsCalculator()
    reporter = ExcelReporter()
    
    # Validate data compatibility
    print("\n🔍 Validating data compatibility...")
    validation = data_handler.validate_data_compatibility(llm_data, gt_data, "study_ref")
    print(f"Compatible: {validation['compatible']}")
    if validation['issues']:
        for issue in validation['issues']:
            print(f"  Issue: {issue}")
    if validation['warnings']:
        for warning in validation['warnings']:
            print(f"  Warning: {warning}")
    
    # Run evaluation
    print("\n⚡ Running exact match evaluation...")
    try:
        evaluations = evaluator.evaluate(
            llm_data=llm_data,
            ground_truth_data=gt_data,
            study_id_column="study_ref",
            variable_columns=["pda_present", "pda_size", "vsd_ventricular_communication_present", "vsd_type", "AV_regurgitation_severity", "LVEF_numeric", "LV_systolic_function"]
        )
        print(f"✅ Generated {len(evaluations)} evaluation results")
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        return False
    
    # Calculate metrics
    print("\n📊 Calculating metrics...")
    try:
        report = calculator.calculate_metrics(evaluations)
        print(f"✅ Calculated metrics for {len(report.variable_metrics)} variables")
        
        # Print summary
        overall = report.overall_metrics
        print(f"  Micro Accuracy: {overall.micro_accuracy:.2%}")
        print(f"  Micro F1: {overall.micro_f1:.3f}")
        print(f"  Hallucination Rate: {overall.micro_hallucination:.2%}")
        print(f"  Missingness Rate: {overall.micro_missingness:.2%}")
    except Exception as e:
        print(f"❌ Metrics calculation failed: {e}")
        return False
    
    # Generate Excel report
    print("\n📈 Generating Excel report...")
    try:
        excel_path = reporter.generate_excel_report(report)
        print(f"✅ Excel report saved to: {excel_path}")
    except Exception as e:
        print(f"❌ Excel generation failed: {e}")
        return False
    
    # Save evaluation data
    print("\n💾 Saving evaluation data...")
    try:
        json_path = data_handler.save_evaluations(evaluations, "exact_match")
        csv_path = data_handler.evaluations_to_csv(evaluations)
        print(f"✅ JSON saved to: {json_path}")
        print(f"✅ CSV saved to: {csv_path}")
    except Exception as e:
        print(f"❌ Data saving failed: {e}")
        return False
    
    print("\n🎉 All functionality tests passed!")
    return True


if __name__ == "__main__":
    success = test_basic_functionality()
    exit_code = 0 if success else 1
    sys.exit(exit_code)