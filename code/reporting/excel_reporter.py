import pandas as pd
from pathlib import Path
from datetime import datetime
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils.dataframe import dataframe_to_rows
from ..utils.data_models import EvaluationReport
from .metrics_calculator import MetricsCalculator


class ExcelReporter:
    def __init__(self, output_dir: str = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.calculator = MetricsCalculator()
        
    def generate_excel_report(self, report: EvaluationReport, filename: str = None) -> str:
        """Generate comprehensive Excel report from evaluation results."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"evaluation_report_{report.evaluation_method}_{timestamp}.xlsx"
        
        filepath = self.output_dir / filename
        
        # Create workbook
        wb = Workbook()
        
        # Remove default sheet
        wb.remove(wb.active)
        
        # Create summary sheet
        self._create_summary_sheet(wb, report)
        
        # Create detailed metrics sheet
        self._create_detailed_metrics_sheet(wb, report)
        
        # Create confusion matrices sheet
        self._create_confusion_matrices_sheet(wb, report)
        
        # Create raw data sheet
        self._create_raw_data_sheet(wb, report)
        
        # Save workbook
        wb.save(filepath)
        
        return str(filepath)
    
    def _create_summary_sheet(self, wb: Workbook, report: EvaluationReport):
        """Create summary overview sheet."""
        ws = wb.create_sheet("Summary", 0)
        
        # Title
        ws['A1'] = "ExtraCTOps Evaluation Report - Summary"
        ws['A1'].font = Font(bold=True, size=16)
        
        # Metadata
        ws['A3'] = "Evaluation Method:"
        ws['B3'] = report.evaluation_method
        ws['A4'] = "Timestamp:"
        ws['B4'] = report.timestamp
        ws['A5'] = "Total Cases:"
        ws['B5'] = report.overall_metrics.total_cases
        
        # Overall Performance Summary
        ws['A7'] = "OVERALL PERFORMANCE"
        ws['A7'].font = Font(bold=True, size=14)
        
        # Micro metrics
        ws['A9'] = "Micro Metrics (Aggregated):"
        ws['A9'].font = Font(bold=True)
        
        micro_data = [
            ["Metric", "Count/Total", "Percentage"],
            ["Accuracy", f"{report.overall_metrics.overall_confusion_matrix.correct}/{report.overall_metrics.total_cases}", f"{report.overall_metrics.micro_accuracy:.2%}"],
            ["Hallucination", f"{report.overall_metrics.overall_confusion_matrix.hallucination}/{report.overall_metrics.total_cases}", f"{report.overall_metrics.micro_hallucination:.2%}"],
            ["Missingness", f"{report.overall_metrics.overall_confusion_matrix.missing}/{report.overall_metrics.total_cases}", f"{report.overall_metrics.micro_missingness:.2%}"],
            ["Extraction Accuracy", f"{report.overall_metrics.overall_confusion_matrix.correct + report.overall_metrics.overall_confusion_matrix.incorrect}/{report.overall_metrics.total_cases}", f"{report.overall_metrics.micro_extraction_accuracy:.2%}"],
            ["F1 Score", "-", f"{report.overall_metrics.micro_f1:.3f}"]
        ]
        
        for i, row in enumerate(micro_data):
            for j, value in enumerate(row):
                cell = ws.cell(row=10+i, column=1+j, value=value)
                if i == 0:  # Header
                    cell.font = Font(bold=True)
                    cell.fill = PatternFill(start_color="E0E0E0", end_color="E0E0E0", fill_type="solid")
        
        # Macro metrics
        ws['A17'] = "Macro Metrics (Average across variables):"
        ws['A17'].font = Font(bold=True)
        
        macro_data = [
            ["Metric", "Average"],
            ["Accuracy", f"{report.overall_metrics.macro_accuracy:.2%}"],
            ["Hallucination", f"{report.overall_metrics.macro_hallucination:.2%}"],
            ["Missingness", f"{report.overall_metrics.macro_missingness:.2%}"],
            ["Extraction Accuracy", f"{report.overall_metrics.macro_extraction_accuracy:.2%}"],
            ["F1 Score", f"{report.overall_metrics.macro_f1:.3f}"]
        ]
        
        for i, row in enumerate(macro_data):
            for j, value in enumerate(row):
                cell = ws.cell(row=18+i, column=1+j, value=value)
                if i == 0:  # Header
                    cell.font = Font(bold=True)
                    cell.fill = PatternFill(start_color="E0E0E0", end_color="E0E0E0", fill_type="solid")
    
    def _create_detailed_metrics_sheet(self, wb: Workbook, report: EvaluationReport):
        """Create detailed metrics sheet with variable-level breakdown."""
        ws = wb.create_sheet("Detailed Metrics")
        
        # Create summary DataFrame
        df = self.calculator.create_summary_dataframe(report)
        
        # Add header
        ws['A1'] = "Detailed Variable Metrics"
        ws['A1'].font = Font(bold=True, size=14)
        
        # Add DataFrame to sheet
        for r in dataframe_to_rows(df, index=False, header=True):
            ws.append(r)
        
        # Format header row
        for cell in ws[3]:  # Assuming data starts at row 3
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="D0D0D0", end_color="D0D0D0", fill_type="solid")
            cell.alignment = Alignment(horizontal="center")
        
        # Auto-adjust column widths
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            ws.column_dimensions[column_letter].width = adjusted_width
    
    def _create_confusion_matrices_sheet(self, wb: Workbook, report: EvaluationReport):
        """Create confusion matrices sheet."""
        ws = wb.create_sheet("Confusion Matrices")
        
        ws['A1'] = "Confusion Matrices"
        ws['A1'].font = Font(bold=True, size=14)
        
        current_row = 3
        
        # Variable-level confusion matrices
        for var_metrics in report.variable_metrics:
            ws[f'A{current_row}'] = f"Variable: {var_metrics.variable}"
            ws[f'A{current_row}'].font = Font(bold=True)
            
            current_row += 1
            
            # Confusion matrix
            cm = var_metrics.confusion_matrix
            matrix_data = [
                ["", "Predicted", "", ""],
                ["Actual", "Correct", "Incorrect", "Hallucination"],
                ["Present", cm.correct, cm.incorrect, 0],
                ["Missing", cm.missing, 0, cm.hallucination]
            ]
            
            for i, row in enumerate(matrix_data):
                for j, value in enumerate(row):
                    cell = ws.cell(row=current_row+i, column=1+j, value=value)
                    if i <= 1 or j == 0:  # Headers
                        cell.font = Font(bold=True)
                        cell.fill = PatternFill(start_color="E0E0E0", end_color="E0E0E0", fill_type="solid")
            
            current_row += 6
        
        # Overall confusion matrix
        ws[f'A{current_row}'] = "Overall Confusion Matrix"
        ws[f'A{current_row}'].font = Font(bold=True, size=12)
        
        current_row += 2
        
        cm = report.overall_metrics.overall_confusion_matrix
        overall_matrix = [
            ["", "Predicted", "", ""],
            ["Actual", "Correct", "Incorrect", "Hallucination"],
            ["Present", cm.correct, cm.incorrect, 0],
            ["Missing", cm.missing, 0, cm.hallucination]
        ]
        
        for i, row in enumerate(overall_matrix):
            for j, value in enumerate(row):
                cell = ws.cell(row=current_row+i, column=1+j, value=value)
                if i <= 1 or j == 0:  # Headers
                    cell.font = Font(bold=True)
                    cell.fill = PatternFill(start_color="D0D0D0", end_color="D0D0D0", fill_type="solid")
    
    def _create_raw_data_sheet(self, wb: Workbook, report: EvaluationReport):
        """Create raw evaluation data sheet."""
        ws = wb.create_sheet("Raw Data")
        
        # Convert raw evaluations to DataFrame
        data = []
        for eval_result in report.raw_evaluations:
            data.append({
                'Study_ID': eval_result.study_id,
                'Variable': eval_result.variable,
                'Ground_Truth_Value': eval_result.ground_truth_value,
                'LLM_Extraction_Value': eval_result.llm_extraction_value,
                'Evaluation_Method': eval_result.evaluation_method,
                'Match_Result': eval_result.match_result,
                'Similarity_Score': eval_result.similarity_score,
                'Notes': eval_result.notes
            })
        
        df = pd.DataFrame(data)
        
        # Add DataFrame to sheet
        ws['A1'] = "Raw Evaluation Data"
        ws['A1'].font = Font(bold=True, size=14)
        
        for r in dataframe_to_rows(df, index=False, header=True):
            ws.append(r)
        
        # Format header row
        for cell in ws[3]:  # Assuming data starts at row 3
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="D0D0D0", end_color="D0D0D0", fill_type="solid")
        
        # Auto-adjust column widths
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            ws.column_dimensions[column_letter].width = adjusted_width