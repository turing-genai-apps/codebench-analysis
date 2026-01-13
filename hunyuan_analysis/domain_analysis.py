"""Domain breakdown analysis module for Hunyuan 2.0 evaluation"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from scipy import stats
from .config import NUMERIC_METRICS, ALPHA


class DomainAnalyzer:
    """Analyze evaluation results by domain categories"""

    def __init__(self, hunyuan_df: pd.DataFrame):
        self.df = hunyuan_df

    def _compute_group_stats(self, group: pd.DataFrame, metrics: List[str]) -> Dict:
        """Compute statistics for a group"""
        result = {
            'count': len(group),
            'pass_count': (group['Pass/Fail'] == 'Pass').sum() if 'Pass/Fail' in group.columns else 0,
            'fail_count': (group['Pass/Fail'] == 'Fail').sum() if 'Pass/Fail' in group.columns else 0,
        }
        result['pass_rate'] = result['pass_count'] / result['count'] if result['count'] > 0 else 0

        for metric in metrics:
            if metric in group.columns:
                data = group[metric].dropna()
                if len(data) > 0:
                    result[f'{metric}_mean'] = data.mean()
                    result[f'{metric}_std'] = data.std()
                else:
                    result[f'{metric}_mean'] = np.nan
                    result[f'{metric}_std'] = np.nan

        return result

    # === By Taxonomy ===

    def analyze_by_taxonomy_l1(self, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """Detailed metrics breakdown by prompt_taxonomy_l1"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        if 'prompt_taxonomy_l1' not in self.df.columns:
            return pd.DataFrame()

        results = []
        for category in self.df['prompt_taxonomy_l1'].dropna().unique():
            group = self.df[self.df['prompt_taxonomy_l1'] == category]
            stats = self._compute_group_stats(group, metrics)
            stats['category'] = category
            results.append(stats)

        df_result = pd.DataFrame(results)
        if not df_result.empty:
            # Reorder columns
            cols = ['category', 'count', 'pass_count', 'fail_count', 'pass_rate']
            metric_cols = [c for c in df_result.columns if c not in cols]
            df_result = df_result[cols + sorted(metric_cols)]

        return df_result.sort_values('count', ascending=False)

    def analyze_by_taxonomy_l2(self, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """Metrics breakdown by prompt_taxonomy_l2"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        if 'prompt_taxonomy_l2' not in self.df.columns:
            return pd.DataFrame()

        results = []
        for category in self.df['prompt_taxonomy_l2'].dropna().unique():
            group = self.df[self.df['prompt_taxonomy_l2'] == category]
            stats = self._compute_group_stats(group, metrics)
            stats['category'] = category
            # Also get L1 category
            stats['taxonomy_l1'] = group['prompt_taxonomy_l1'].mode().iloc[0] if len(group) > 0 else ''
            results.append(stats)

        df_result = pd.DataFrame(results)
        return df_result.sort_values('count', ascending=False)

    # === By Language ===

    def analyze_by_language(self, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """Metrics breakdown by programming language"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        if 'language' not in self.df.columns:
            return pd.DataFrame()

        results = []
        for lang in self.df['language'].dropna().unique():
            group = self.df[self.df['language'] == lang]
            stats = self._compute_group_stats(group, metrics)
            stats['language'] = lang
            results.append(stats)

        df_result = pd.DataFrame(results)
        if not df_result.empty:
            cols = ['language', 'count', 'pass_count', 'fail_count', 'pass_rate']
            metric_cols = [c for c in df_result.columns if c not in cols]
            df_result = df_result[cols + sorted(metric_cols)]

        return df_result.sort_values('pass_rate', ascending=False)

    def language_failure_patterns(self) -> pd.DataFrame:
        """Failure taxonomy distribution by language"""
        if 'language' not in self.df.columns or 'Failure Taxonomy L1' not in self.df.columns:
            return pd.DataFrame()

        # Filter to failed cases only
        failed = self.df[self.df['Pass/Fail'] == 'Fail']

        # Create cross-tabulation
        cross_tab = pd.crosstab(
            failed['language'],
            failed['Failure Taxonomy L1'],
            margins=True
        )

        return cross_tab

    # === By Prompt/Turn Type ===

    def analyze_by_prompt_type(self, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """Compare Structured vs Unstructured prompts"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        if 'Prompt Type' not in self.df.columns:
            return pd.DataFrame()

        results = []
        for prompt_type in self.df['Prompt Type'].dropna().unique():
            group = self.df[self.df['Prompt Type'] == prompt_type]
            stats = self._compute_group_stats(group, metrics)
            stats['prompt_type'] = prompt_type
            results.append(stats)

        df_result = pd.DataFrame(results)
        return df_result

    def analyze_by_turn_type(self, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """Compare Single-turn vs Multi-turn"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        if 'Turn' not in self.df.columns:
            return pd.DataFrame()

        results = []
        for turn_type in self.df['Turn'].dropna().unique():
            group = self.df[self.df['Turn'] == turn_type]
            stats = self._compute_group_stats(group, metrics)
            stats['turn_type'] = turn_type
            results.append(stats)

        df_result = pd.DataFrame(results)
        return df_result

    # === Cross-tabulation ===

    def cross_tabulate(self, row_col: str, col_col: str,
                       value_col: str = "Accuracy", aggfunc: str = "mean") -> pd.DataFrame:
        """Create cross-tabulation pivot table"""
        if row_col not in self.df.columns or col_col not in self.df.columns:
            return pd.DataFrame()

        if value_col not in self.df.columns:
            # If value_col doesn't exist, use count
            return pd.crosstab(self.df[row_col], self.df[col_col])

        pivot = pd.pivot_table(
            self.df,
            values=value_col,
            index=row_col,
            columns=col_col,
            aggfunc=aggfunc
        )

        return pivot

    def cross_tabulate_pass_rate(self, row_col: str, col_col: str) -> pd.DataFrame:
        """Create cross-tabulation of pass rates"""
        if row_col not in self.df.columns or col_col not in self.df.columns:
            return pd.DataFrame()

        # Convert Pass/Fail to numeric
        df_temp = self.df.copy()
        df_temp['pass_numeric'] = (df_temp['Pass/Fail'] == 'Pass').astype(int)

        pivot = pd.pivot_table(
            df_temp,
            values='pass_numeric',
            index=row_col,
            columns=col_col,
            aggfunc='mean'
        )

        return pivot

    def failure_taxonomy_analysis(self) -> pd.DataFrame:
        """Detailed failure taxonomy breakdown"""
        if 'Failure Taxonomy L1' not in self.df.columns:
            return pd.DataFrame()

        # Filter to failed cases only
        failed = self.df[self.df['Pass/Fail'] == 'Fail']

        results = []
        for l1_category in failed['Failure Taxonomy L1'].dropna().unique():
            l1_group = failed[failed['Failure Taxonomy L1'] == l1_category]
            l1_count = len(l1_group)

            # Get L2 breakdown
            if 'Failure Taxonomy L2' in failed.columns:
                l2_counts = l1_group['Failure Taxonomy L2'].value_counts()
                for l2_cat, l2_count in l2_counts.items():
                    results.append({
                        'failure_taxonomy_l1': l1_category,
                        'failure_taxonomy_l2': l2_cat,
                        'count': l2_count,
                        'pct_of_l1': l2_count / l1_count * 100,
                        'pct_of_total': l2_count / len(failed) * 100
                    })
            else:
                results.append({
                    'failure_taxonomy_l1': l1_category,
                    'failure_taxonomy_l2': 'N/A',
                    'count': l1_count,
                    'pct_of_l1': 100,
                    'pct_of_total': l1_count / len(failed) * 100
                })

        df_result = pd.DataFrame(results)
        return df_result.sort_values(['failure_taxonomy_l1', 'count'], ascending=[True, False])

    def failure_taxonomy_summary(self) -> pd.DataFrame:
        """Summary of failure taxonomy L1 only"""
        if 'Failure Taxonomy L1' not in self.df.columns:
            return pd.DataFrame()

        failed = self.df[self.df['Pass/Fail'] == 'Fail']
        total_failures = len(failed)

        l1_counts = failed['Failure Taxonomy L1'].value_counts()
        results = []
        for category, count in l1_counts.items():
            results.append({
                'failure_type': category,
                'count': count,
                'percentage': count / total_failures * 100
            })

        return pd.DataFrame(results).sort_values('count', ascending=False)

    # === Statistical Tests by Category ===

    def anova_by_category(self, category_col: str, metric: str) -> Dict:
        """One-way ANOVA to test metric differences across categories"""
        if category_col not in self.df.columns or metric not in self.df.columns:
            return {}

        groups = []
        group_names = []
        for category in self.df[category_col].dropna().unique():
            group_data = self.df[self.df[category_col] == category][metric].dropna()
            if len(group_data) > 0:
                groups.append(group_data)
                group_names.append(category)

        if len(groups) < 2:
            return {}

        f_stat, p_value = stats.f_oneway(*groups)

        return {
            'test': 'One-way ANOVA',
            'f_statistic': f_stat,
            'p_value': p_value,
            'significant': p_value < ALPHA,
            'groups': group_names,
            'group_sizes': [len(g) for g in groups],
            'group_means': [g.mean() for g in groups]
        }

    def kruskal_by_category(self, category_col: str, metric: str) -> Dict:
        """Kruskal-Wallis test (non-parametric alternative to ANOVA)"""
        if category_col not in self.df.columns or metric not in self.df.columns:
            return {}

        groups = []
        group_names = []
        for category in self.df[category_col].dropna().unique():
            group_data = self.df[self.df[category_col] == category][metric].dropna()
            if len(group_data) > 0:
                groups.append(group_data)
                group_names.append(category)

        if len(groups) < 2:
            return {}

        h_stat, p_value = stats.kruskal(*groups)

        return {
            'test': 'Kruskal-Wallis H',
            'h_statistic': h_stat,
            'p_value': p_value,
            'significant': p_value < ALPHA,
            'groups': group_names,
            'group_sizes': [len(g) for g in groups],
            'group_medians': [g.median() for g in groups]
        }

    def compute_all_domain_analysis(self, metrics: Optional[List[str]] = None) -> Dict:
        """Compute all domain analyses and return as dictionary"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        return {
            'by_taxonomy_l1': self.analyze_by_taxonomy_l1(metrics),
            'by_taxonomy_l2': self.analyze_by_taxonomy_l2(metrics),
            'by_language': self.analyze_by_language(metrics),
            'by_prompt_type': self.analyze_by_prompt_type(metrics),
            'by_turn_type': self.analyze_by_turn_type(metrics),
            'failure_taxonomy': self.failure_taxonomy_analysis(),
            'failure_summary': self.failure_taxonomy_summary(),
            'language_failure_patterns': self.language_failure_patterns(),
            'language_accuracy_matrix': self.cross_tabulate('language', 'prompt_taxonomy_l1', 'Accuracy'),
            'language_pass_rate_matrix': self.cross_tabulate_pass_rate('language', 'prompt_taxonomy_l1'),
        }


class MultiModelDomainAnalyzer:
    """Analyze evaluation results across multiple models for comparison"""

    def __init__(self, hunyuan_df: pd.DataFrame, gpt_df: pd.DataFrame, gemini_df: pd.DataFrame):
        self.models = {
            'hunyuan': hunyuan_df,
            'gpt': gpt_df,
            'gemini': gemini_df
        }
        self.model_names = ['hunyuan', 'gpt', 'gemini']

    def _compute_group_stats(self, group: pd.DataFrame, metrics: List[str]) -> Dict:
        """Compute statistics for a group"""
        result = {
            'count': len(group),
            'pass_count': (group['Pass/Fail'] == 'Pass').sum() if 'Pass/Fail' in group.columns else 0,
            'fail_count': (group['Pass/Fail'] == 'Fail').sum() if 'Pass/Fail' in group.columns else 0,
        }
        result['pass_rate'] = result['pass_count'] / result['count'] if result['count'] > 0 else 0

        for metric in metrics:
            if metric in group.columns:
                data = group[metric].dropna()
                if len(data) > 0:
                    result[f'{metric}_mean'] = data.mean()
                else:
                    result[f'{metric}_mean'] = np.nan

        return result

    def analyze_by_language_all_models(self, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """Compare language performance across all 3 models"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        # Get all unique languages
        all_languages = set()
        for df in self.models.values():
            if 'language' in df.columns:
                all_languages.update(df['language'].dropna().unique())

        results = []
        for lang in sorted(all_languages):
            row = {'language': lang}

            for model_name, df in self.models.items():
                if 'language' in df.columns:
                    group = df[df['language'] == lang]
                    if len(group) > 0:
                        stats = self._compute_group_stats(group, metrics)
                        row[f'{model_name}_count'] = stats['count']
                        row[f'{model_name}_pass_rate'] = stats['pass_rate']
                        for metric in metrics:
                            key = f'{metric}_mean'
                            if key in stats:
                                row[f'{model_name}_{metric}_mean'] = stats[key]

            results.append(row)

        return pd.DataFrame(results)

    def analyze_by_taxonomy_l1_all_models(self, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """Compare taxonomy L1 performance across all 3 models"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        # Get all unique categories
        all_categories = set()
        for df in self.models.values():
            if 'prompt_taxonomy_l1' in df.columns:
                all_categories.update(df['prompt_taxonomy_l1'].dropna().unique())

        results = []
        for category in sorted(all_categories):
            row = {'category': category}

            for model_name, df in self.models.items():
                if 'prompt_taxonomy_l1' in df.columns:
                    group = df[df['prompt_taxonomy_l1'] == category]
                    if len(group) > 0:
                        stats = self._compute_group_stats(group, metrics)
                        row[f'{model_name}_count'] = stats['count']
                        row[f'{model_name}_pass_rate'] = stats['pass_rate']
                        for metric in metrics:
                            key = f'{metric}_mean'
                            if key in stats:
                                row[f'{model_name}_{metric}_mean'] = stats[key]

            results.append(row)

        return pd.DataFrame(results)

    def analyze_by_prompt_type_all_models(self, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """Compare prompt type performance across all 3 models"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        all_types = set()
        for df in self.models.values():
            if 'Prompt Type' in df.columns:
                all_types.update(df['Prompt Type'].dropna().unique())

        results = []
        for ptype in sorted(all_types):
            row = {'prompt_type': ptype}

            for model_name, df in self.models.items():
                if 'Prompt Type' in df.columns:
                    group = df[df['Prompt Type'] == ptype]
                    if len(group) > 0:
                        stats = self._compute_group_stats(group, metrics)
                        row[f'{model_name}_count'] = stats['count']
                        row[f'{model_name}_pass_rate'] = stats['pass_rate']
                        for metric in metrics:
                            key = f'{metric}_mean'
                            if key in stats:
                                row[f'{model_name}_{metric}_mean'] = stats[key]

            results.append(row)

        return pd.DataFrame(results)

    def analyze_by_turn_type_all_models(self, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """Compare turn type performance across all 3 models"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        all_types = set()
        for df in self.models.values():
            if 'Turn' in df.columns:
                all_types.update(df['Turn'].dropna().unique())

        results = []
        for ttype in sorted(all_types):
            row = {'turn_type': ttype}

            for model_name, df in self.models.items():
                if 'Turn' in df.columns:
                    group = df[df['Turn'] == ttype]
                    if len(group) > 0:
                        stats = self._compute_group_stats(group, metrics)
                        row[f'{model_name}_count'] = stats['count']
                        row[f'{model_name}_pass_rate'] = stats['pass_rate']
                        for metric in metrics:
                            key = f'{metric}_mean'
                            if key in stats:
                                row[f'{model_name}_{metric}_mean'] = stats[key]

            results.append(row)

        return pd.DataFrame(results)

    def failure_summary_all_models(self) -> pd.DataFrame:
        """Compare failure taxonomy distribution across all 3 models"""
        all_failure_types = set()
        for df in self.models.values():
            if 'Failure Taxonomy L1' in df.columns:
                failed = df[df['Pass/Fail'] == 'Fail']
                all_failure_types.update(failed['Failure Taxonomy L1'].dropna().unique())

        results = []
        for failure_type in sorted(all_failure_types):
            row = {'failure_type': failure_type}

            for model_name, df in self.models.items():
                if 'Failure Taxonomy L1' in df.columns:
                    failed = df[df['Pass/Fail'] == 'Fail']
                    total_failures = len(failed)
                    type_count = (failed['Failure Taxonomy L1'] == failure_type).sum()
                    row[f'{model_name}_count'] = type_count
                    row[f'{model_name}_percentage'] = (type_count / total_failures * 100) if total_failures > 0 else 0

            results.append(row)

        return pd.DataFrame(results).sort_values('hunyuan_count', ascending=False)

    def create_pass_rate_heatmap_data(self, breakdown_col: str) -> pd.DataFrame:
        """Create pass rate matrix for heatmap: models x categories"""
        all_categories = set()
        for df in self.models.values():
            if breakdown_col in df.columns:
                all_categories.update(df[breakdown_col].dropna().unique())

        results = []
        for category in sorted(all_categories):
            row = {'category': category}
            for model_name, df in self.models.items():
                if breakdown_col in df.columns:
                    group = df[df[breakdown_col] == category]
                    if len(group) > 0:
                        pass_rate = (group['Pass/Fail'] == 'Pass').mean()
                        row[model_name] = pass_rate
                    else:
                        row[model_name] = np.nan
            results.append(row)

        df_result = pd.DataFrame(results)
        if not df_result.empty:
            df_result = df_result.set_index('category')
        return df_result

    def create_metric_heatmap_data(self, breakdown_col: str, metric: str) -> pd.DataFrame:
        """Create metric matrix for heatmap: models x categories"""
        all_categories = set()
        for df in self.models.values():
            if breakdown_col in df.columns:
                all_categories.update(df[breakdown_col].dropna().unique())

        results = []
        for category in sorted(all_categories):
            row = {'category': category}
            for model_name, df in self.models.items():
                if breakdown_col in df.columns and metric in df.columns:
                    group = df[df[breakdown_col] == category]
                    if len(group) > 0:
                        row[model_name] = group[metric].mean()
                    else:
                        row[model_name] = np.nan
            results.append(row)

        df_result = pd.DataFrame(results)
        if not df_result.empty:
            df_result = df_result.set_index('category')
        return df_result

    def compute_all_multimodel_analysis(self, metrics: Optional[List[str]] = None) -> Dict:
        """Compute all multi-model domain analyses"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        return {
            'by_language_all_models': self.analyze_by_language_all_models(metrics),
            'by_taxonomy_l1_all_models': self.analyze_by_taxonomy_l1_all_models(metrics),
            'by_prompt_type_all_models': self.analyze_by_prompt_type_all_models(metrics),
            'by_turn_type_all_models': self.analyze_by_turn_type_all_models(metrics),
            'failure_summary_all_models': self.failure_summary_all_models(),
            'pass_rate_by_language': self.create_pass_rate_heatmap_data('language'),
            'pass_rate_by_taxonomy': self.create_pass_rate_heatmap_data('prompt_taxonomy_l1'),
            'accuracy_by_language': self.create_metric_heatmap_data('language', 'Accuracy'),
            'accuracy_by_taxonomy': self.create_metric_heatmap_data('prompt_taxonomy_l1', 'Accuracy'),
        }
