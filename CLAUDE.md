# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Python analysis suite for evaluating LLM coding capabilities using the CodeBench++ benchmark. It compares three models: Hunyuan 2.0, GPT-5.1, and Gemini-3-Pro-Preview across 12 evaluation metrics.

## Running the Analysis

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full analysis pipeline
python -m hunyuan_analysis.main

# Or from the hunyuan_analysis directory
cd hunyuan_analysis && python main.py
```

The analysis generates outputs in `output/`:
- `hunyuan_analysis_report.md` - Comprehensive markdown report
- `figures/` - 16 visualization PNGs
- `tables/` - 34 CSV data exports

## Architecture

### Data Flow
```
Excel Data → DataLoader → Statistical/Domain Analyzers → Visualizer → ReportGenerator
```

### Module Responsibilities

| Module | Purpose |
|--------|---------|
| `config.py` | Constants: file paths, model IDs, metric lists, statistical thresholds |
| `data_loader.py` | Excel parsing, model filtering, data preprocessing/normalization |
| `statistical_analysis.py` | Descriptive stats, confidence intervals, normality tests, pairwise model comparisons (Welch's t-test, Mann-Whitney U, Cohen's d) |
| `domain_analysis.py` | Breakdowns by language/taxonomy/prompt-type/turn-type; `MultiModelDomainAnalyzer` for cross-model comparisons |
| `example_extractor.py` | Extracts concrete code examples: failures by type, reasoning gaps, hallucinations, pass/fail pairs |
| `visualization.py` | matplotlib/seaborn charts: distributions, boxplots, heatmaps, forest plots |
| `report_generator.py` | Assembles markdown report with tables, figures, and code examples |
| `main.py` | Orchestrates the pipeline: load → analyze → visualize → report |

### Key Data Structures

The analysis uses DataFrames filtered by model from the "All Tasks" sheet. Each model has 500 entries with these key columns:
- **Metrics (1-5 scale):** Accuracy, Efficiency, Code Quality, Presentation, Instruction Following, Exception Handling, Logical Soundness of Reasoning, Completeness of Reasoning Trace, Alignment Between CoT and Final Output, Overall Rating
- **Categorical:** Pass/Fail, Hallucinations (Yes/No), Failure Taxonomy L1/L2
- **Breakdown columns:** language, prompt_taxonomy_l1, Prompt Type, Turn

### Multi-Model Comparison

`StatisticalAnalyzer` accepts all three model DataFrames and provides:
- `compute_unified_descriptive_stats()` - Side-by-side stats
- `compute_unified_confidence_intervals()` - CIs for all models
- `compute_all_pairwise_comparisons()` - Statistical tests between model pairs

`MultiModelDomainAnalyzer` provides cross-model domain breakdowns and pass-rate heatmap data.

## Data Source

The input Excel file is referenced in `config.py` as `DATA_FILE`. It contains:
- "All Tasks" sheet: 1500 entries (500 per model)
- Detail sheets (MTU/MTS/STU/STS Hunyuan-2): Include full prompts, reasoning traces, and responses
