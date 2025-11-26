import streamlit as st
import pandas as pd
import os
from pathlib import Path
import sys

# Add code directory to path for imports
sys.path.append(str(Path(__file__).parent / "code"))

from code.evaluation.exact_match import ExactMatchEvaluator
from code.reporting.metrics_calculator import MetricsCalculator
from code.reporting.excel_reporter import ExcelReporter
from code.utils.data_handler import DataHandler
from code.utils.data_models import EvaluationMethod


class ExtraCTOpsApp:
    def __init__(self):
        self.data_handler = DataHandler()
        self.exact_match_evaluator = ExactMatchEvaluator()
        self.metrics_calculator = MetricsCalculator()
        self.excel_reporter = ExcelReporter()
        
    def initialize_session_state(self):
        """Initialize session state variables."""
        if 'llm_data' not in st.session_state:
            st.session_state.llm_data = None
        if 'gt_data' not in st.session_state:
            st.session_state.gt_data = None
        if 'study_id_column' not in st.session_state:
            st.session_state.study_id_column = ""
        if 'selected_variables' not in st.session_state:
            st.session_state.selected_variables = []
        if 'evaluation_method' not in st.session_state:
            st.session_state.evaluation_method = EvaluationMethod.EXACT_MATCH
        if 'evaluation_results' not in st.session_state:
            st.session_state.evaluation_results = None
        if 'evaluation_report' not in st.session_state:
            st.session_state.evaluation_report = None
        if 'data_validation' not in st.session_state:
            st.session_state.data_validation = None
    
    def render_header(self):
        """Render application header."""
        st.set_page_config(
            page_title="ExtraCTOps Evaluation & Reporting",
            page_icon="📊",
            layout="wide"
        )
        
        st.title("📊 ExtraCTOps Evaluation & Reporting")
        st.markdown("""
        This application evaluates LLM-based clinical text extractions against ground truth data 
        and generates comprehensive performance reports.
        """)
        
        # Progress indicator
        steps = ["Data Upload", "Configuration", "Evaluation", "Report Generation"]
        current_step = 0
        
        if st.session_state.llm_data is not None and st.session_state.gt_data is not None:
            current_step = 1
        if st.session_state.study_id_column and st.session_state.selected_variables:
            current_step = 2
        if st.session_state.evaluation_results is not None:
            current_step = 3
        if st.session_state.evaluation_report is not None:
            current_step = 4
            
        cols = st.columns(len(steps))
        for i, (col, step) in enumerate(zip(cols, steps)):
            if i <= current_step:
                col.markdown(f"✅ **{step}**")
            else:
                col.markdown(f"⭕ {step}")
    
    def render_data_upload_section(self):
        """Render data upload section."""
        st.header("1. Data Upload")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("LLM Extraction Data")
            llm_file = st.file_uploader(
                "Upload LLM extraction results",
                type=['csv', 'xlsx', 'json'],
                key="llm_upload",
                help="Upload CSV, Excel, or JSON file containing LLM extractions"
            )
            
            if llm_file is not None:
                try:
                    if llm_file.name.endswith('.csv'):
                        st.session_state.llm_data = pd.read_csv(llm_file)
                    elif llm_file.name.endswith(('.xlsx', '.xls')):
                        st.session_state.llm_data = pd.read_excel(llm_file)
                    elif llm_file.name.endswith('.json'):
                        st.session_state.llm_data = pd.read_json(llm_file)
                    
                    st.success(f"✅ LLM data loaded: {st.session_state.llm_data.shape[0]} rows, {st.session_state.llm_data.shape[1]} columns")
                    
                    with st.expander("Preview LLM Data"):
                        st.dataframe(st.session_state.llm_data.head(), use_container_width=True)
                        
                except Exception as e:
                    st.error(f"Error loading LLM data: {str(e)}")
        
        with col2:
            st.subheader("Ground Truth Data")
            gt_file = st.file_uploader(
                "Upload ground truth data",
                type=['csv', 'xlsx', 'json'],
                key="gt_upload",
                help="Upload CSV, Excel, or JSON file containing ground truth values"
            )
            
            if gt_file is not None:
                try:
                    if gt_file.name.endswith('.csv'):
                        st.session_state.gt_data = pd.read_csv(gt_file)
                    elif gt_file.name.endswith(('.xlsx', '.xls')):
                        st.session_state.gt_data = pd.read_excel(gt_file)
                    elif gt_file.name.endswith('.json'):
                        st.session_state.gt_data = pd.read_json(gt_file)
                    
                    st.success(f"✅ Ground truth data loaded: {st.session_state.gt_data.shape[0]} rows, {st.session_state.gt_data.shape[1]} columns")
                    
                    with st.expander("Preview Ground Truth Data"):
                        st.dataframe(st.session_state.gt_data.head(), use_container_width=True)
                        
                except Exception as e:
                    st.error(f"Error loading ground truth data: {str(e)}")
    
    def render_configuration_section(self):
        """Render configuration section."""
        if st.session_state.llm_data is None or st.session_state.gt_data is None:
            st.header("2. Configuration")
            st.info("Please upload both LLM and ground truth data files first.")
            return
            
        st.header("2. Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Study ID Mapping")
            
            # Get available columns from both datasets
            llm_columns = st.session_state.llm_data.columns.tolist()
            gt_columns = st.session_state.gt_data.columns.tolist()
            common_columns = list(set(llm_columns) & set(gt_columns))
            
            if not common_columns:
                st.error("No common columns found between datasets. Please ensure both datasets have a common study ID column.")
                return
            
            study_id_column = st.selectbox(
                "Select Study ID Column",
                options=common_columns,
                key="study_id_selector",
                help="Column used to match records between LLM and ground truth data"
            )
            
            if study_id_column:
                st.session_state.study_id_column = study_id_column
                
                # Validate data compatibility
                validation = self.data_handler.validate_data_compatibility(
                    st.session_state.llm_data, 
                    st.session_state.gt_data, 
                    study_id_column
                )
                st.session_state.data_validation = validation
                
                if validation["compatible"]:
                    st.success("✅ Data validation passed")
                    if validation["warnings"]:
                        for warning in validation["warnings"]:
                            st.warning(f"⚠️ {warning}")
                else:
                    st.error("❌ Data validation failed:")
                    for issue in validation["issues"]:
                        st.error(f"• {issue}")
        
        with col2:
            st.subheader("Variable Selection")
            
            if st.session_state.study_id_column:
                # Get potential variable columns (excluding study ID)
                potential_vars = [col for col in llm_columns if col != st.session_state.study_id_column]
                
                selected_variables = st.multiselect(
                    "Select Variables to Evaluate",
                    options=potential_vars,
                    key="variable_selector",
                    help="Choose the variables/columns you want to evaluate"
                )
                
                if selected_variables:
                    st.session_state.selected_variables = selected_variables
                    st.success(f"✅ {len(selected_variables)} variables selected")
                    
                    with st.expander("Selected Variables Preview"):
                        preview_cols = [st.session_state.study_id_column] + selected_variables
                        available_cols = [col for col in preview_cols if col in st.session_state.llm_data.columns]
                        st.write("LLM Data Sample:")
                        st.dataframe(st.session_state.llm_data[available_cols].head(3))
                        
                        available_cols = [col for col in preview_cols if col in st.session_state.gt_data.columns]
                        st.write("Ground Truth Data Sample:")
                        st.dataframe(st.session_state.gt_data[available_cols].head(3))
    
    def render_evaluation_section(self):
        """Render evaluation section."""
        if not st.session_state.study_id_column or not st.session_state.selected_variables:
            st.header("3. Evaluation")
            st.info("Please complete the configuration step first.")
            return
            
        if not st.session_state.data_validation or not st.session_state.data_validation["compatible"]:
            st.header("3. Evaluation")
            st.error("Please resolve data validation issues before proceeding.")
            return
        
        st.header("3. Evaluation")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Evaluation Method")
            
            evaluation_method = st.selectbox(
                "Select Evaluation Method",
                options=[
                    EvaluationMethod.EXACT_MATCH,
                    EvaluationMethod.LLM_JUDGE,
                    EvaluationMethod.EMBEDDING_SIMILARITY
                ],
                index=0,
                format_func=lambda x: {
                    EvaluationMethod.EXACT_MATCH: "Exact String Match",
                    EvaluationMethod.LLM_JUDGE: "LLM as Judge (Coming Soon)",
                    EvaluationMethod.EMBEDDING_SIMILARITY: "Embedding Similarity (Coming Soon)"
                }[x],
                key="evaluation_method_selector"
            )
            
            st.session_state.evaluation_method = evaluation_method
            
            # Evaluation button
            if evaluation_method == EvaluationMethod.EXACT_MATCH:
                if st.button("🚀 Start Evaluation", type="primary", use_container_width=True):
                    self.run_evaluation()
            else:
                st.info("This evaluation method is not yet implemented. Currently only Exact String Match is available.")
        
        with col2:
            st.subheader("Evaluation Configuration")
            
            if st.session_state.evaluation_method == EvaluationMethod.EXACT_MATCH:
                st.markdown("""
                **Exact String Match Evaluation:**
                - Performs case-insensitive string comparison
                - Handles missing values appropriately
                - Categorizes results as: correct, incorrect, missing, or hallucination
                """)
            
            # Show evaluation summary if available
            if st.session_state.evaluation_results:
                st.subheader("Evaluation Summary")
                total_evaluations = len(st.session_state.evaluation_results)
                variables_count = len(st.session_state.selected_variables)
                
                st.metric("Total Evaluations", total_evaluations)
                st.metric("Variables Evaluated", variables_count)
                st.metric("Unique Study IDs", len(set([r.study_id for r in st.session_state.evaluation_results])))
    
    def run_evaluation(self):
        """Run the evaluation process."""
        try:
            with st.spinner("Running evaluation..."):
                # Run exact match evaluation
                evaluations = self.exact_match_evaluator.evaluate(
                    llm_data=st.session_state.llm_data,
                    ground_truth_data=st.session_state.gt_data,
                    study_id_column=st.session_state.study_id_column,
                    variable_columns=st.session_state.selected_variables
                )
                
                st.session_state.evaluation_results = evaluations
                
                # Save evaluation results
                save_path = self.data_handler.save_evaluations(
                    evaluations, 
                    st.session_state.evaluation_method
                )
                
                st.success(f"✅ Evaluation completed! Results saved to: {save_path}")
                
                # Show quick stats
                total = len(evaluations)
                correct = sum(1 for e in evaluations if e.match_result is True)
                incorrect = sum(1 for e in evaluations if e.match_result is False)
                missing = sum(1 for e in evaluations if e.match_result is None)
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total", total)
                col2.metric("Correct", correct)
                col3.metric("Incorrect", incorrect)
                col4.metric("Missing", missing)
                
        except Exception as e:
            st.error(f"Evaluation failed: {str(e)}")
    
    def render_report_section(self):
        """Render report generation section."""
        if st.session_state.evaluation_results is None:
            st.header("4. Report Generation")
            st.info("Please complete the evaluation step first.")
            return
        
        st.header("4. Report Generation")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Generate Report")
            
            if st.button("📊 Generate Excel Report", type="primary", use_container_width=True):
                self.generate_report()
        
        with col2:
            if st.session_state.evaluation_report:
                st.subheader("Report Overview")
                
                overall = st.session_state.evaluation_report.overall_metrics
                
                # Quick metrics display
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Micro Accuracy", f"{overall.micro_accuracy:.2%}")
                    st.metric("Micro F1 Score", f"{overall.micro_f1:.3f}")
                
                with col_b:
                    st.metric("Macro Accuracy", f"{overall.macro_accuracy:.2%}")
                    st.metric("Macro F1 Score", f"{overall.macro_f1:.3f}")
                
                with col_c:
                    st.metric("Hallucination Rate", f"{overall.micro_hallucination:.2%}")
                    st.metric("Missingness Rate", f"{overall.micro_missingness:.2%}")
                
                # Show variable-level metrics
                st.subheader("Variable-Level Metrics")
                metrics_df = self.metrics_calculator.create_summary_dataframe(st.session_state.evaluation_report)
                st.dataframe(metrics_df, use_container_width=True)
    
    def generate_report(self):
        """Generate comprehensive evaluation report."""
        try:
            with st.spinner("Generating report..."):
                # Calculate metrics
                report = self.metrics_calculator.calculate_metrics(st.session_state.evaluation_results)
                st.session_state.evaluation_report = report
                
                # Generate Excel report
                excel_path = self.excel_reporter.generate_excel_report(report)
                
                st.success(f"✅ Excel report generated: {excel_path}")
                
                # Provide download link
                with open(excel_path, "rb") as file:
                    st.download_button(
                        label="📥 Download Excel Report",
                        data=file.read(),
                        file_name=os.path.basename(excel_path),
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True
                    )
                
        except Exception as e:
            st.error(f"Report generation failed: {str(e)}")
    
    def render_sidebar(self):
        """Render sidebar with additional information."""
        with st.sidebar:
            st.header("📖 Documentation")
            
            st.markdown("""
            ### How to Use:
            
            1. **Upload Data**: Upload your LLM extractions and ground truth data files
            2. **Configure**: Select study ID column and variables to evaluate
            3. **Evaluate**: Choose evaluation method and run evaluation
            4. **Report**: Generate comprehensive Excel report
            
            ### Supported Formats:
            - CSV files (.csv)
            - Excel files (.xlsx, .xls)
            - JSON files (.json)
            
            ### Evaluation Methods:
            - **Exact Match**: Case-insensitive string comparison
            - **LLM Judge**: Coming soon
            - **Embedding Similarity**: Coming soon
            
            ### Metrics Reported:
            - Accuracy
            - Hallucination Rate
            - Missingness Rate
            - Extraction Accuracy
            - F1 Score
            - Confusion Matrix
            """)
            
            if st.session_state.evaluation_results:
                st.header("🔍 Session Info")
                st.write(f"**Variables:** {len(st.session_state.selected_variables)}")
                st.write(f"**Evaluations:** {len(st.session_state.evaluation_results)}")
                st.write(f"**Method:** {st.session_state.evaluation_method}")
    
    def run(self):
        """Main application runner."""
        self.initialize_session_state()
        self.render_header()
        self.render_sidebar()
        
        # Main content sections
        self.render_data_upload_section()
        st.divider()
        self.render_configuration_section()
        st.divider()
        self.render_evaluation_section()
        st.divider()
        self.render_report_section()


# Run the application
if __name__ == "__main__":
    app = ExtraCTOpsApp()
    app.run()