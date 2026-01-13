"""Data loading and preprocessing for Hunyuan 2.0 analysis"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from .config import (
    DATA_FILE, ALL_TASKS_SHEET, HUNYUAN_DETAIL_SHEETS,
    HUNYUAN_MODEL, GPT_MODEL, GEMINI_MODEL,
    NUMERIC_METRICS, MULTI_TURN_METRICS, CATEGORICAL_METRICS
)


class DataLoader:
    """Load and preprocess evaluation data from Excel file"""

    def __init__(self, file_path: str = DATA_FILE):
        self.file_path = file_path
        self._all_tasks_df: Optional[pd.DataFrame] = None
        self._hunyuan_df: Optional[pd.DataFrame] = None
        self._gpt_df: Optional[pd.DataFrame] = None
        self._gemini_df: Optional[pd.DataFrame] = None
        self._detailed_hunyuan_df: Optional[pd.DataFrame] = None

    def load_all_tasks(self) -> pd.DataFrame:
        """Load the All Tasks sheet with all model data"""
        if self._all_tasks_df is None:
            self._all_tasks_df = pd.read_excel(
                self.file_path,
                sheet_name=ALL_TASKS_SHEET
            )
            self._all_tasks_df = self._preprocess(self._all_tasks_df)
        return self._all_tasks_df

    def filter_model(self, model_name: str) -> pd.DataFrame:
        """Filter data for a specific model"""
        all_tasks = self.load_all_tasks()
        return all_tasks[all_tasks['model'] == model_name].copy()

    def get_hunyuan_data(self) -> pd.DataFrame:
        """Get Hunyuan 2.0 data"""
        if self._hunyuan_df is None:
            self._hunyuan_df = self.filter_model(HUNYUAN_MODEL)
        return self._hunyuan_df

    def get_gpt_data(self) -> pd.DataFrame:
        """Get GPT-5.1 data"""
        if self._gpt_df is None:
            self._gpt_df = self.filter_model(GPT_MODEL)
        return self._gpt_df

    def get_gemini_data(self) -> pd.DataFrame:
        """Get Gemini-3-Pro data"""
        if self._gemini_df is None:
            self._gemini_df = self.filter_model(GEMINI_MODEL)
        return self._gemini_df

    def load_detailed_hunyuan(self) -> pd.DataFrame:
        """Load and concatenate all Hunyuan detailed sheets with prompt/reasoning/response"""
        if self._detailed_hunyuan_df is None:
            dfs = []
            for sheet_name in HUNYUAN_DETAIL_SHEETS:
                try:
                    df = pd.read_excel(self.file_path, sheet_name=sheet_name)
                    # Add source sheet for reference
                    df['source_sheet'] = sheet_name
                    dfs.append(df)
                except Exception as e:
                    print(f"Warning: Could not load sheet {sheet_name}: {e}")

            if dfs:
                self._detailed_hunyuan_df = pd.concat(dfs, ignore_index=True)
                self._detailed_hunyuan_df = self._preprocess(self._detailed_hunyuan_df)
            else:
                self._detailed_hunyuan_df = pd.DataFrame()

        return self._detailed_hunyuan_df

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess dataframe: normalize values, handle missing data"""
        df = df.copy()

        # Normalize Prompt Type (fix casing inconsistency)
        if 'Prompt Type' in df.columns:
            df['Prompt Type'] = df['Prompt Type'].str.strip().str.title()
            # Map any variations
            prompt_type_map = {
                'Structured': 'Structured',
                'Unstructured': 'Unstructured',
            }
            df['Prompt Type'] = df['Prompt Type'].map(
                lambda x: prompt_type_map.get(x, x) if pd.notna(x) else x
            )

        # Normalize Turn column
        if 'Turn' in df.columns:
            df['Turn'] = df['Turn'].str.strip().str.title()

        # Normalize Pass/Fail
        if 'Pass/Fail' in df.columns:
            df['Pass/Fail'] = df['Pass/Fail'].str.strip().str.title()

        # Convert numeric metrics to float
        for metric in NUMERIC_METRICS + MULTI_TURN_METRICS:
            if metric in df.columns:
                df[metric] = pd.to_numeric(df[metric], errors='coerce')

        # Convert Hallucinations to boolean-like
        if 'Hallucinations' in df.columns:
            df['Hallucinations'] = df['Hallucinations'].str.strip().str.title()

        return df

    def get_metric_columns(self) -> List[str]:
        """Return list of numeric metric column names present in data"""
        df = self.load_all_tasks()
        return [m for m in NUMERIC_METRICS + MULTI_TURN_METRICS if m in df.columns]

    def get_rationale_columns(self) -> List[str]:
        """Return list of rationale column names present in data"""
        df = self.load_all_tasks()
        return [c for c in df.columns if c.startswith('Rationale for')]

    def get_available_sheets(self) -> List[str]:
        """Get list of all sheet names in the Excel file"""
        xlsx = pd.ExcelFile(self.file_path)
        return xlsx.sheet_names

    def get_summary_stats(self) -> Dict:
        """Get quick summary statistics for the loaded data"""
        hunyuan = self.get_hunyuan_data()
        gpt = self.get_gpt_data()
        gemini = self.get_gemini_data()

        return {
            'hunyuan_count': len(hunyuan),
            'gpt_count': len(gpt),
            'gemini_count': len(gemini),
            'hunyuan_pass_rate': (hunyuan['Pass/Fail'] == 'Pass').mean() if 'Pass/Fail' in hunyuan.columns else None,
            'gpt_pass_rate': (gpt['Pass/Fail'] == 'Pass').mean() if 'Pass/Fail' in gpt.columns else None,
            'gemini_pass_rate': (gemini['Pass/Fail'] == 'Pass').mean() if 'Pass/Fail' in gemini.columns else None,
            'languages': hunyuan['language'].unique().tolist() if 'language' in hunyuan.columns else [],
            'prompt_types': hunyuan['Prompt Type'].unique().tolist() if 'Prompt Type' in hunyuan.columns else [],
            'turn_types': hunyuan['Turn'].unique().tolist() if 'Turn' in hunyuan.columns else [],
        }
