"""Statistical analysis module for Hunyuan 2.0 evaluation"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from scipy import stats
from .config import NUMERIC_METRICS, CONFIDENCE_LEVEL, ALPHA


class StatisticalAnalyzer:
    """Perform statistical analysis on evaluation data"""

    def __init__(self, hunyuan_df: pd.DataFrame, gpt_df: pd.DataFrame, gemini_df: pd.DataFrame):
        self.hunyuan = hunyuan_df
        self.gpt = gpt_df
        self.gemini = gemini_df

    # === Descriptive Statistics ===

    def compute_descriptive_stats(self, df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
        """Compute descriptive statistics for each metric"""
        results = []

        for metric in metrics:
            if metric not in df.columns:
                continue

            data = df[metric].dropna()
            if len(data) == 0:
                continue

            results.append({
                'metric': metric,
                'n': len(data),
                'mean': data.mean(),
                'std': data.std(ddof=1),
                'min': data.min(),
                'max': data.max(),
                'median': data.median(),
                'q1': data.quantile(0.25),
                'q3': data.quantile(0.75),
                'iqr': data.quantile(0.75) - data.quantile(0.25),
            })

        return pd.DataFrame(results)

    def compute_confidence_intervals(self, df: pd.DataFrame, metrics: List[str],
                                      confidence: float = CONFIDENCE_LEVEL) -> pd.DataFrame:
        """Calculate confidence intervals using t-distribution"""
        results = []

        for metric in metrics:
            if metric not in df.columns:
                continue

            data = df[metric].dropna()
            n = len(data)
            if n < 2:
                continue

            mean = data.mean()
            std = data.std(ddof=1)
            se = std / np.sqrt(n)

            # t-critical value for two-tailed test
            t_crit = stats.t.ppf((1 + confidence) / 2, df=n - 1)

            ci_lower = mean - t_crit * se
            ci_upper = mean + t_crit * se

            results.append({
                'metric': metric,
                'n': n,
                'mean': mean,
                'std': std,
                'se': se,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'margin_of_error': t_crit * se,
                'confidence_level': confidence
            })

        return pd.DataFrame(results)

    # === Distribution Analysis ===

    def test_normality(self, df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
        """Run Shapiro-Wilk and D'Agostino-Pearson normality tests"""
        results = []

        for metric in metrics:
            if metric not in df.columns:
                continue

            data = df[metric].dropna()
            n = len(data)
            if n < 3:
                continue

            # Shapiro-Wilk (best for n < 5000)
            if n <= 5000:
                shapiro_stat, shapiro_p = stats.shapiro(data)
            else:
                # For large samples, use a random subset
                sample = data.sample(n=5000, random_state=42)
                shapiro_stat, shapiro_p = stats.shapiro(sample)

            # D'Agostino-Pearson (requires n >= 20)
            if n >= 20:
                dagostino_stat, dagostino_p = stats.normaltest(data)
            else:
                dagostino_stat, dagostino_p = np.nan, np.nan

            results.append({
                'metric': metric,
                'n': n,
                'shapiro_statistic': shapiro_stat,
                'shapiro_p_value': shapiro_p,
                'dagostino_statistic': dagostino_stat,
                'dagostino_p_value': dagostino_p,
                'is_normal_shapiro': shapiro_p > ALPHA,
                'is_normal_dagostino': dagostino_p > ALPHA if not np.isnan(dagostino_p) else np.nan,
                'skewness': stats.skew(data),
                'kurtosis': stats.kurtosis(data)
            })

        return pd.DataFrame(results)

    def compute_skewness_kurtosis(self, df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
        """Calculate skewness and kurtosis for each metric"""
        results = []

        for metric in metrics:
            if metric not in df.columns:
                continue

            data = df[metric].dropna()
            if len(data) < 3:
                continue

            results.append({
                'metric': metric,
                'n': len(data),
                'skewness': stats.skew(data),
                'kurtosis': stats.kurtosis(data),
                'skewness_se': np.sqrt(6 * len(data) * (len(data) - 1) /
                                       ((len(data) - 2) * (len(data) + 1) * (len(data) + 3))),
                'kurtosis_se': 2 * np.sqrt(6 * len(data) * (len(data) - 1) /
                                           ((len(data) - 2) * (len(data) + 1) * (len(data) + 3))) *
                               np.sqrt((len(data) ** 2 - 1) / ((len(data) - 3) * (len(data) + 5)))
            })

        return pd.DataFrame(results)

    # === Comparative Analysis ===

    def compute_effect_size_cohens_d(self, group1: np.ndarray, group2: np.ndarray) -> float:
        """Calculate Cohen's d effect size"""
        n1, n2 = len(group1), len(group2)
        var1, var2 = group1.var(ddof=1), group2.var(ddof=1)

        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

        if pooled_std == 0:
            return 0.0

        return (group1.mean() - group2.mean()) / pooled_std

    def interpret_cohens_d(self, d: float) -> str:
        """Interpret Cohen's d effect size"""
        abs_d = abs(d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"

    def compare_models_ttest(self, metric: str) -> Dict:
        """Independent samples t-test (Welch's) between models with effect size"""
        results = {}

        hunyuan_data = self.hunyuan[metric].dropna().values
        gpt_data = self.gpt[metric].dropna().values
        gemini_data = self.gemini[metric].dropna().values

        # Hunyuan vs GPT
        if len(hunyuan_data) > 1 and len(gpt_data) > 1:
            t_stat, p_value = stats.ttest_ind(hunyuan_data, gpt_data, equal_var=False)
            cohens_d = self.compute_effect_size_cohens_d(hunyuan_data, gpt_data)
            results['hunyuan_vs_gpt'] = {
                't_statistic': t_stat,
                'p_value': p_value,
                'cohens_d': cohens_d,
                'effect_interpretation': self.interpret_cohens_d(cohens_d),
                'significant': p_value < ALPHA,
                'hunyuan_mean': hunyuan_data.mean(),
                'gpt_mean': gpt_data.mean(),
                'mean_diff': hunyuan_data.mean() - gpt_data.mean()
            }

        # Hunyuan vs Gemini
        if len(hunyuan_data) > 1 and len(gemini_data) > 1:
            t_stat, p_value = stats.ttest_ind(hunyuan_data, gemini_data, equal_var=False)
            cohens_d = self.compute_effect_size_cohens_d(hunyuan_data, gemini_data)
            results['hunyuan_vs_gemini'] = {
                't_statistic': t_stat,
                'p_value': p_value,
                'cohens_d': cohens_d,
                'effect_interpretation': self.interpret_cohens_d(cohens_d),
                'significant': p_value < ALPHA,
                'hunyuan_mean': hunyuan_data.mean(),
                'gemini_mean': gemini_data.mean(),
                'mean_diff': hunyuan_data.mean() - gemini_data.mean()
            }

        return results

    def compare_models_mannwhitney(self, metric: str) -> Dict:
        """Mann-Whitney U test (non-parametric alternative)"""
        results = {}

        hunyuan_data = self.hunyuan[metric].dropna().values
        gpt_data = self.gpt[metric].dropna().values
        gemini_data = self.gemini[metric].dropna().values

        # Hunyuan vs GPT
        if len(hunyuan_data) > 0 and len(gpt_data) > 0:
            u_stat, p_value = stats.mannwhitneyu(hunyuan_data, gpt_data, alternative='two-sided')
            # Calculate rank-biserial correlation as effect size
            n1, n2 = len(hunyuan_data), len(gpt_data)
            r = 1 - (2 * u_stat) / (n1 * n2)
            results['hunyuan_vs_gpt'] = {
                'u_statistic': u_stat,
                'p_value': p_value,
                'rank_biserial_r': r,
                'significant': p_value < ALPHA
            }

        # Hunyuan vs Gemini
        if len(hunyuan_data) > 0 and len(gemini_data) > 0:
            u_stat, p_value = stats.mannwhitneyu(hunyuan_data, gemini_data, alternative='two-sided')
            n1, n2 = len(hunyuan_data), len(gemini_data)
            r = 1 - (2 * u_stat) / (n1 * n2)
            results['hunyuan_vs_gemini'] = {
                'u_statistic': u_stat,
                'p_value': p_value,
                'rank_biserial_r': r,
                'significant': p_value < ALPHA
            }

        return results

    def compare_all_metrics(self, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """Run statistical tests for all metrics across all model pairs"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        results = []

        for metric in metrics:
            if metric not in self.hunyuan.columns:
                continue

            hunyuan_data = self.hunyuan[metric].dropna()
            gpt_data = self.gpt[metric].dropna()
            gemini_data = self.gemini[metric].dropna()

            row = {
                'metric': metric,
                'hunyuan_n': len(hunyuan_data),
                'hunyuan_mean': hunyuan_data.mean(),
                'hunyuan_std': hunyuan_data.std(),
                'gpt_mean': gpt_data.mean() if len(gpt_data) > 0 else np.nan,
                'gemini_mean': gemini_data.mean() if len(gemini_data) > 0 else np.nan,
            }

            # T-test comparisons
            ttest_results = self.compare_models_ttest(metric)

            if 'hunyuan_vs_gpt' in ttest_results:
                row['vs_gpt_p_value'] = ttest_results['hunyuan_vs_gpt']['p_value']
                row['vs_gpt_cohens_d'] = ttest_results['hunyuan_vs_gpt']['cohens_d']
                row['vs_gpt_significant'] = ttest_results['hunyuan_vs_gpt']['significant']
                row['vs_gpt_effect'] = ttest_results['hunyuan_vs_gpt']['effect_interpretation']

            if 'hunyuan_vs_gemini' in ttest_results:
                row['vs_gemini_p_value'] = ttest_results['hunyuan_vs_gemini']['p_value']
                row['vs_gemini_cohens_d'] = ttest_results['hunyuan_vs_gemini']['cohens_d']
                row['vs_gemini_significant'] = ttest_results['hunyuan_vs_gemini']['significant']
                row['vs_gemini_effect'] = ttest_results['hunyuan_vs_gemini']['effect_interpretation']

            results.append(row)

        return pd.DataFrame(results)

    # === Correlation Analysis ===

    def compute_correlation_matrix(self, df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
        """Pearson correlation matrix between metrics"""
        available_metrics = [m for m in metrics if m in df.columns]
        return df[available_metrics].corr(method='pearson')

    def compute_correlation_with_pvalues(self, df: pd.DataFrame,
                                          metrics: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Compute Pearson correlation matrix with significance p-values"""
        available_metrics = [m for m in metrics if m in df.columns]
        n_metrics = len(available_metrics)

        corr_matrix = pd.DataFrame(np.zeros((n_metrics, n_metrics)),
                                   index=available_metrics, columns=available_metrics)
        pvalue_matrix = pd.DataFrame(np.ones((n_metrics, n_metrics)),
                                     index=available_metrics, columns=available_metrics)

        for i, m1 in enumerate(available_metrics):
            for j, m2 in enumerate(available_metrics):
                if i == j:
                    corr_matrix.loc[m1, m2] = 1.0
                    pvalue_matrix.loc[m1, m2] = 0.0
                    continue

                data1 = df[m1].dropna()
                data2 = df[m2].dropna()
                # Align indices
                common_idx = data1.index.intersection(data2.index)

                if len(common_idx) > 2:
                    r, p = stats.pearsonr(data1[common_idx], data2[common_idx])
                    corr_matrix.loc[m1, m2] = r
                    pvalue_matrix.loc[m1, m2] = p

        return corr_matrix, pvalue_matrix

    # === Pass/Fail Analysis ===

    def pass_fail_chi_square(self) -> Dict:
        """Chi-square test for pass/fail rates across models"""
        # Create contingency table
        contingency_data = []

        for model_name, df in [('Hunyuan', self.hunyuan), ('GPT', self.gpt), ('Gemini', self.gemini)]:
            if 'Pass/Fail' not in df.columns:
                continue
            pass_count = (df['Pass/Fail'] == 'Pass').sum()
            fail_count = (df['Pass/Fail'] == 'Fail').sum()
            contingency_data.append([pass_count, fail_count])

        if len(contingency_data) < 2:
            return {}

        contingency_table = np.array(contingency_data)
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)

        return {
            'chi2_statistic': chi2,
            'p_value': p_value,
            'degrees_of_freedom': dof,
            'expected_frequencies': expected,
            'contingency_table': contingency_table,
            'significant': p_value < ALPHA
        }

    def pass_fail_proportions(self) -> pd.DataFrame:
        """Pass rate with confidence intervals per model"""
        results = []

        for model_name, df in [('Hunyuan 2.0', self.hunyuan),
                               ('GPT-5.1', self.gpt),
                               ('Gemini-3-Pro', self.gemini)]:
            if 'Pass/Fail' not in df.columns:
                continue

            n = len(df)
            pass_count = (df['Pass/Fail'] == 'Pass').sum()
            fail_count = (df['Pass/Fail'] == 'Fail').sum()
            pass_rate = pass_count / n if n > 0 else 0

            # Wilson score interval for proportions
            z = stats.norm.ppf(1 - ALPHA / 2)
            denominator = 1 + z ** 2 / n
            center = (pass_rate + z ** 2 / (2 * n)) / denominator
            spread = z * np.sqrt((pass_rate * (1 - pass_rate) + z ** 2 / (4 * n)) / n) / denominator

            results.append({
                'model': model_name,
                'n': n,
                'pass_count': pass_count,
                'fail_count': fail_count,
                'pass_rate': pass_rate,
                'ci_lower': max(0, center - spread),
                'ci_upper': min(1, center + spread)
            })

        return pd.DataFrame(results)

    def compute_unified_descriptive_stats(self, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """Compute unified descriptive statistics for all 3 models side-by-side"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        results = []
        for metric in metrics:
            row = {'metric': metric}

            for model_name, df in [('hunyuan', self.hunyuan), ('gpt', self.gpt), ('gemini', self.gemini)]:
                if metric in df.columns:
                    data = df[metric].dropna()
                    if len(data) > 0:
                        row[f'{model_name}_n'] = len(data)
                        row[f'{model_name}_mean'] = data.mean()
                        row[f'{model_name}_std'] = data.std(ddof=1)
                        row[f'{model_name}_median'] = data.median()
                    else:
                        row[f'{model_name}_n'] = 0
                        row[f'{model_name}_mean'] = np.nan
                        row[f'{model_name}_std'] = np.nan
                        row[f'{model_name}_median'] = np.nan

            results.append(row)

        return pd.DataFrame(results)

    def compute_unified_confidence_intervals(self, metrics: Optional[List[str]] = None,
                                              confidence: float = CONFIDENCE_LEVEL) -> pd.DataFrame:
        """Compute confidence intervals for all 3 models side-by-side"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        results = []
        for metric in metrics:
            row = {'metric': metric}

            for model_name, df in [('hunyuan', self.hunyuan), ('gpt', self.gpt), ('gemini', self.gemini)]:
                if metric in df.columns:
                    data = df[metric].dropna()
                    n = len(data)
                    if n >= 2:
                        mean = data.mean()
                        std = data.std(ddof=1)
                        se = std / np.sqrt(n)
                        t_crit = stats.t.ppf((1 + confidence) / 2, df=n - 1)
                        row[f'{model_name}_mean'] = mean
                        row[f'{model_name}_ci_lower'] = mean - t_crit * se
                        row[f'{model_name}_ci_upper'] = mean + t_crit * se
                    else:
                        row[f'{model_name}_mean'] = np.nan
                        row[f'{model_name}_ci_lower'] = np.nan
                        row[f'{model_name}_ci_upper'] = np.nan

            results.append(row)

        return pd.DataFrame(results)

    def compute_all_pairwise_comparisons(self, metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """Compute all pairwise statistical comparisons between models"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        results = []
        model_pairs = [
            ('hunyuan', 'gpt', self.hunyuan, self.gpt),
            ('hunyuan', 'gemini', self.hunyuan, self.gemini),
            ('gpt', 'gemini', self.gpt, self.gemini),
        ]

        for metric in metrics:
            for model1_name, model2_name, df1, df2 in model_pairs:
                if metric not in df1.columns or metric not in df2.columns:
                    continue

                data1 = df1[metric].dropna().values
                data2 = df2[metric].dropna().values

                if len(data1) > 1 and len(data2) > 1:
                    t_stat, p_value = stats.ttest_ind(data1, data2, equal_var=False)
                    cohens_d = self.compute_effect_size_cohens_d(data1, data2)

                    results.append({
                        'metric': metric,
                        'model_1': model1_name,
                        'model_2': model2_name,
                        'model_1_mean': data1.mean(),
                        'model_2_mean': data2.mean(),
                        'mean_diff': data1.mean() - data2.mean(),
                        't_statistic': t_stat,
                        'p_value': p_value,
                        'cohens_d': cohens_d,
                        'effect_size': self.interpret_cohens_d(cohens_d),
                        'significant': p_value < ALPHA
                    })

        return pd.DataFrame(results)

    def compute_all_statistics(self, metrics: Optional[List[str]] = None) -> Dict:
        """Compute all statistics and return as dictionary"""
        if metrics is None:
            metrics = NUMERIC_METRICS

        return {
            'descriptive_hunyuan': self.compute_descriptive_stats(self.hunyuan, metrics),
            'descriptive_gpt': self.compute_descriptive_stats(self.gpt, metrics),
            'descriptive_gemini': self.compute_descriptive_stats(self.gemini, metrics),
            'unified_descriptive': self.compute_unified_descriptive_stats(metrics),
            'confidence_intervals_hunyuan': self.compute_confidence_intervals(self.hunyuan, metrics),
            'confidence_intervals_gpt': self.compute_confidence_intervals(self.gpt, metrics),
            'confidence_intervals_gemini': self.compute_confidence_intervals(self.gemini, metrics),
            'unified_confidence_intervals': self.compute_unified_confidence_intervals(metrics),
            'normality_tests': self.test_normality(self.hunyuan, metrics),
            'model_comparison': self.compare_all_metrics(metrics),
            'pairwise_comparisons': self.compute_all_pairwise_comparisons(metrics),
            'correlation_matrix_hunyuan': self.compute_correlation_matrix(self.hunyuan, metrics),
            'correlation_matrix_gpt': self.compute_correlation_matrix(self.gpt, metrics),
            'correlation_matrix_gemini': self.compute_correlation_matrix(self.gemini, metrics),
            'pass_fail_proportions': self.pass_fail_proportions(),
            'pass_fail_chi_square': self.pass_fail_chi_square()
        }
