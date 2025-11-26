# ExtraCTOps Evaluation & Reporting System

A comprehensive Streamlit application for evaluating LLM-based clinical text extractions against ground truth data and generating detailed performance reports.

## Overview

ExtraCTOps is designed to help researchers and practitioners evaluate the performance of Large Language Model (LLM) extractions from clinical text. The system compares LLM outputs against ground truth data and provides comprehensive metrics including accuracy, hallucination rates, missingness, and F1 scores.

## Features

### Evaluation Methods
- ✅ **Exact String Match**: Case-insensitive string comparison with proper handling of missing values
- 🚧 **LLM as Judge**: Coming soon - semantic evaluation using LLMs
- 🚧 **Embedding Similarity**: Coming soon - semantic similarity using embeddings

### Comprehensive Metrics
- **Accuracy**: Exact matches between LLM extraction and ground truth
- **Hallucination Rate**: Cases where LLM extracted values but ground truth is empty
- **Missingness Rate**: Cases where ground truth exists but LLM failed to extract
- **Extraction Accuracy**: Accuracy when both LLM and ground truth have values
- **F1 Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed breakdown of correct, incorrect, missing, and hallucination cases

### Reporting Features
- **Variable-level Analysis**: Detailed metrics for each extracted variable
- **Overall Performance**: Both micro (aggregated) and macro (averaged) metrics
- **Excel Reports**: Comprehensive multi-sheet Excel reports with:
  - Summary overview
  - Detailed variable metrics
  - Confusion matrices
  - Raw evaluation data

### User-Friendly Interface
- **Streamlit Web App**: Clean, intuitive interface
- **Session State Management**: Maintains state across interactions
- **Progress Tracking**: Visual progress indicators
- **Data Validation**: Automatic validation of input data compatibility
- **File Support**: CSV, Excel (.xlsx, .xls), and JSON formats

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ExtraCTOps_APPS_evaluation_and_reporting_extraction_performance
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Streamlit App

```bash
streamlit run app.py
```

### Using the Application

1. **Upload Data**:
   - Upload your LLM extraction results file
   - Upload your ground truth data file
   - Supported formats: CSV, Excel, JSON

2. **Configure Evaluation**:
   - Select the Study ID column for matching records
   - Choose variables/columns to evaluate
   - Review data validation results

3. **Run Evaluation**:
   - Select evaluation method (currently Exact Match)
   - Click "Start Evaluation" to begin analysis

4. **Generate Report**:
   - Click "Generate Excel Report" to create comprehensive report
   - Download the Excel file with detailed metrics

### Data Format Requirements

Both LLM extraction and ground truth files should have:
- A common Study ID column for matching records
- Variable columns containing the extracted/true values
- Consistent column naming (or at least overlapping variable names)

Example format (Echo Report Extractions):
```csv
study_ref,surgical_history_prior_surgical_interventions,pda_present,pda_size,vsd_ventricular_communication_present,vsd_type,AV_regurgitation_severity,LVEF_numeric,LV_systolic_function,...
ECHO_001,None,No,,No,,Trivial,65,Normal,...
ECHO_002,Patent ductus arteriosus ligation,Yes,Small,Yes,Perimembranous,Mild,60,Normal,...
...
```

### Testing the System

Run the test script to verify functionality:
```bash
python test_functionality.py
```

This will test the system using sample data and generate example outputs.

## Project Structure

```
├── app.py                              # Main Streamlit application
├── requirements.txt                    # Python dependencies
├── test_functionality.py               # Test script
├── data/
│   └── sample_data/                    # Sample data files
│       ├── llm_output/                 # Sample LLM extractions
│       └── ground_truth/               # Sample ground truth data
├── code/
│   ├── evaluation/                     # Evaluation methods
│   │   ├── exact_match.py             # Exact string matching
│   │   ├── llm_judge.py               # LLM as judge (future)
│   │   └── embedding_similarity.py    # Embedding similarity (future)
│   ├── reporting/                      # Reporting and metrics
│   │   ├── metrics_calculator.py      # Metrics calculation
│   │   └── excel_reporter.py          # Excel report generation
│   └── utils/                          # Utilities
│       ├── data_models.py             # Pydantic data models
│       └── data_handler.py            # Data I/O operations
└── results/                           # Generated reports and evaluations
```

## Metrics Explained

### Accuracy
Percentage of cases where LLM extraction exactly matches ground truth.

### Hallucination
Cases where the LLM extracted a value but the ground truth is empty/missing, indicating the LLM may have "hallucinated" information.

### Missingness
Cases where the ground truth contains a value but the LLM failed to extract it.

### Extraction Accuracy
Accuracy calculated only for cases where both LLM and ground truth have values (excludes missing cases).

### F1 Score
Harmonic mean of precision and recall, calculated using:
- True Positive (TP): Correct extractions
- False Positive (FP): Incorrect extractions + Hallucinations
- False Negative (FN): Missing extractions

### Confusion Matrix
3x3 matrix showing:
- **Correct**: LLM extraction matches ground truth
- **Incorrect**: Both have values but don't match
- **Missing**: Ground truth exists but LLM extraction is missing
- **Hallucination**: LLM has value but ground truth is missing

## Future Enhancements

- **LLM as Judge**: Implement semantic evaluation using LLMs to assess similarity beyond exact matching
- **Embedding Similarity**: Use sentence embeddings to calculate semantic similarity scores
- **Custom Thresholds**: Allow users to set custom similarity thresholds
- **Batch Processing**: Support for large-scale evaluations
- **API Integration**: REST API for programmatic access
- **Advanced Visualizations**: Interactive charts and graphs

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

[Add your license information here]

## Support

For questions, issues, or feature requests, please [open an issue](link-to-issues) on GitHub.
