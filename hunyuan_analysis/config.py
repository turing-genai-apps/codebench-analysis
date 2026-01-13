"""Configuration constants for Hunyuan 2.0 analysis"""

import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, "[External] Tencent Model Evals Codebench ++ Dec_16_2025 - new format.xlsx")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")

# Model identifiers
HUNYUAN_MODEL = "hunyuan-2.0-thinking-rd"
GPT_MODEL = "gpt-5.1"
GEMINI_MODEL = "gemini-3-pro-preview"

# Sheet names
ALL_TASKS_SHEET = "All Tasks"
HUNYUAN_DETAIL_SHEETS = ["MTU Hunyuan-2", "MTS Hunyuan-2", "STU Hunyuan-2", "STS Hunyuan-2"]

# Numeric metrics (scored 1-5)
NUMERIC_METRICS = [
    "Accuracy",
    "Efficiency",
    "Code Quality",
    "Presentation",
    "Instruction Following",
    "Exception Handling",
    "Logical Soundness of Reasoning",
    "Completeness of Reasoning Trace",
    "Alignment Between CoT and Final Output",
    "Overall Rating",
]

# Multi-turn only metrics
MULTI_TURN_METRICS = ["Reasoning Consistency"]

# All numeric metrics including multi-turn
ALL_NUMERIC_METRICS = NUMERIC_METRICS + MULTI_TURN_METRICS

# Categorical metrics
CATEGORICAL_METRICS = ["Hallucinations", "Pass/Fail"]

# Breakdown columns
BREAKDOWN_COLUMNS = [
    "prompt_taxonomy_l1",
    "language",
    "Prompt Type",
    "Turn",
    "Failure Taxonomy L1",
    "Failure Taxonomy L2",
]

# Statistical constants
CONFIDENCE_LEVEL = 0.95
ALPHA = 0.05

# Visualization settings
FIGURE_DPI = 150
FIGURE_SIZE = (12, 8)
COLOR_PALETTE = "Set2"

# Model display names for charts
MODEL_DISPLAY_NAMES = {
    HUNYUAN_MODEL: "Hunyuan 2.0",
    GPT_MODEL: "GPT-5.1",
    GEMINI_MODEL: "Gemini-3-Pro",
}
