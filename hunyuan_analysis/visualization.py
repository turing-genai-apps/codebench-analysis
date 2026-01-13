"""Visualization module for Hunyuan 2.0 evaluation"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional
import os
from .config import FIGURES_DIR, FIGURE_DPI, FIGURE_SIZE, COLOR_PALETTE, MODEL_DISPLAY_NAMES


class Visualizer:
    """Generate visualizations for evaluation analysis"""

    def __init__(self, output_dir: str = FIGURES_DIR):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.figure_counter = 0

        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette(COLOR_PALETTE)

    def _save_figure(self, fig, filename: str):
        """Save figure and close"""
        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        self.figure_counter += 1
        return filepath

    # === Distribution Plots ===

    def plot_metric_distributions(self, df: pd.DataFrame, metrics: List[str],
                                   filename: str = "metric_distributions.png") -> str:
        """Histograms with KDE for all metrics"""
        n_metrics = len(metrics)
        n_cols = 3
        n_rows = (n_metrics + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = axes.flatten() if n_metrics > 1 else [axes]

        for i, metric in enumerate(metrics):
            if metric not in df.columns:
                continue

            ax = axes[i]
            data = df[metric].dropna()

            sns.histplot(data, kde=True, ax=ax, color=sns.color_palette()[0])
            ax.axvline(data.mean(), color='red', linestyle='--', label=f'Mean: {data.mean():.2f}')
            ax.axvline(data.median(), color='green', linestyle=':', label=f'Median: {data.median():.2f}')

            ax.set_title(metric, fontsize=10)
            ax.set_xlabel('Score')
            ax.set_ylabel('Count')
            ax.legend(fontsize=8)

        # Hide unused axes
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        fig.suptitle('Hunyuan 2.0 Metric Distributions', fontsize=14, y=1.02)
        plt.tight_layout()

        return self._save_figure(fig, filename)

    def plot_metric_boxplots(self, dfs: Dict[str, pd.DataFrame], metrics: List[str],
                              filename: str = "metric_boxplots.png") -> str:
        """Box plots comparing metrics across models"""
        # Prepare data in long format
        data_long = []
        for model_id, df in dfs.items():
            model_name = MODEL_DISPLAY_NAMES.get(model_id, model_id)
            for metric in metrics:
                if metric in df.columns:
                    for val in df[metric].dropna():
                        data_long.append({
                            'Model': model_name,
                            'Metric': metric,
                            'Score': val
                        })

        df_long = pd.DataFrame(data_long)

        # Create subplots for each metric
        n_metrics = len(metrics)
        n_cols = 3
        n_rows = (n_metrics + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = axes.flatten() if n_metrics > 1 else [axes]

        for i, metric in enumerate(metrics):
            ax = axes[i]
            metric_data = df_long[df_long['Metric'] == metric]

            if len(metric_data) > 0:
                sns.boxplot(x='Model', y='Score', data=metric_data, ax=ax)
                ax.set_title(metric, fontsize=10)
                ax.set_xlabel('')
                ax.tick_params(axis='x', rotation=15)

        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        fig.suptitle('Model Comparison: Metric Distributions', fontsize=14, y=1.02)
        plt.tight_layout()

        return self._save_figure(fig, filename)

    def plot_violin_comparison(self, dfs: Dict[str, pd.DataFrame], metric: str,
                                filename: str = None) -> str:
        """Violin plot for a single metric across models"""
        if filename is None:
            filename = f"violin_{metric.lower().replace(' ', '_')}.png"

        data_long = []
        for model_id, df in dfs.items():
            model_name = MODEL_DISPLAY_NAMES.get(model_id, model_id)
            if metric in df.columns:
                for val in df[metric].dropna():
                    data_long.append({'Model': model_name, 'Score': val})

        df_long = pd.DataFrame(data_long)

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.violinplot(x='Model', y='Score', data=df_long, ax=ax, inner='box')
        ax.set_title(f'{metric} Distribution by Model')
        ax.set_xlabel('')
        ax.set_ylabel('Score')

        return self._save_figure(fig, filename)

    # === Correlation Plots ===

    def plot_correlation_heatmap(self, corr_matrix: pd.DataFrame,
                                  pvalue_matrix: pd.DataFrame = None,
                                  filename: str = "correlation_heatmap.png") -> str:
        """Heatmap of metric correlations with significance markers"""
        fig, ax = plt.subplots(figsize=(12, 10))

        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        # Create annotation matrix with significance markers
        annot = corr_matrix.round(2).astype(str)
        if pvalue_matrix is not None:
            for i in range(len(corr_matrix)):
                for j in range(len(corr_matrix.columns)):
                    if pvalue_matrix.iloc[i, j] < 0.001:
                        annot.iloc[i, j] += '***'
                    elif pvalue_matrix.iloc[i, j] < 0.01:
                        annot.iloc[i, j] += '**'
                    elif pvalue_matrix.iloc[i, j] < 0.05:
                        annot.iloc[i, j] += '*'

        sns.heatmap(corr_matrix, mask=mask, annot=annot, fmt='',
                   cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                   square=True, ax=ax, cbar_kws={'shrink': 0.8})

        ax.set_title('Metric Correlation Matrix\n(* p<0.05, ** p<0.01, *** p<0.001)')

        # Rotate labels for readability
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    # === Category Breakdown Plots ===

    def plot_domain_breakdown(self, breakdown_df: pd.DataFrame, category_col: str,
                               metrics: List[str] = None,
                               filename: str = "domain_breakdown.png") -> str:
        """Grouped bar chart for metrics by domain"""
        if metrics is None:
            metrics = ['Accuracy_mean', 'Code Quality_mean', 'Instruction Following_mean', 'Overall Rating_mean']
            metrics = [m for m in metrics if m in breakdown_df.columns]

        if len(metrics) == 0:
            # Try alternate column names
            metrics = [c for c in breakdown_df.columns if '_mean' in c][:4]

        fig, ax = plt.subplots(figsize=(14, 8))

        x = np.arange(len(breakdown_df))
        width = 0.8 / len(metrics)

        for i, metric in enumerate(metrics):
            if metric in breakdown_df.columns:
                offset = (i - len(metrics) / 2 + 0.5) * width
                label = metric.replace('_mean', '').replace('_', ' ')
                ax.bar(x + offset, breakdown_df[metric], width, label=label)

        ax.set_xlabel('Category')
        ax.set_ylabel('Mean Score')
        ax.set_title('Performance by Domain Category')
        ax.set_xticks(x)
        ax.set_xticklabels(breakdown_df[category_col], rotation=45, ha='right')
        ax.legend(loc='upper right')
        ax.set_ylim(1, 5)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_language_comparison(self, language_df: pd.DataFrame,
                                  filename: str = "language_comparison.png") -> str:
        """Multi-panel comparison of languages across metrics"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Left: Pass rate bar chart
        ax1 = axes[0]
        colors = sns.color_palette(COLOR_PALETTE, len(language_df))
        bars = ax1.bar(language_df['language'], language_df['pass_rate'] * 100, color=colors)
        ax1.set_xlabel('Language')
        ax1.set_ylabel('Pass Rate (%)')
        ax1.set_title('Pass Rate by Language')
        ax1.tick_params(axis='x', rotation=45)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax1.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

        # Right: Radar chart for metrics (simplified as bar chart)
        ax2 = axes[1]
        metrics_to_show = ['Accuracy_mean', 'Code Quality_mean', 'Efficiency_mean', 'Instruction Following_mean']
        metrics_to_show = [m for m in metrics_to_show if m in language_df.columns]

        if metrics_to_show:
            x = np.arange(len(language_df))
            width = 0.8 / len(metrics_to_show)

            for i, metric in enumerate(metrics_to_show):
                offset = (i - len(metrics_to_show) / 2 + 0.5) * width
                label = metric.replace('_mean', '')
                ax2.bar(x + offset, language_df[metric], width, label=label)

            ax2.set_xlabel('Language')
            ax2.set_ylabel('Mean Score')
            ax2.set_title('Metric Scores by Language')
            ax2.set_xticks(x)
            ax2.set_xticklabels(language_df['language'], rotation=45, ha='right')
            ax2.legend(loc='upper right', fontsize=8)
            ax2.set_ylim(1, 5)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_failure_taxonomy(self, failure_df: pd.DataFrame,
                               filename: str = "failure_taxonomy.png") -> str:
        """Horizontal bar chart of failure taxonomy"""
        fig, ax = plt.subplots(figsize=(12, 8))

        # If detailed breakdown exists, aggregate by L1
        if 'failure_taxonomy_l1' in failure_df.columns:
            summary = failure_df.groupby('failure_taxonomy_l1')['count'].sum().sort_values(ascending=True)
        elif 'failure_type' in failure_df.columns:
            summary = failure_df.set_index('failure_type')['count'].sort_values(ascending=True)
        else:
            return ""

        colors = sns.color_palette(COLOR_PALETTE, len(summary))
        bars = ax.barh(summary.index, summary.values, color=colors)

        ax.set_xlabel('Count')
        ax.set_ylabel('Failure Type')
        ax.set_title('Failure Taxonomy Distribution (Hunyuan 2.0)')

        # Add value labels
        for bar in bars:
            width = bar.get_width()
            ax.annotate(f'{int(width)} ({width/summary.sum()*100:.1f}%)',
                       xy=(width, bar.get_y() + bar.get_height() / 2),
                       xytext=(3, 0), textcoords="offset points",
                       ha='left', va='center', fontsize=9)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    # === Pass/Fail Analysis ===

    def plot_pass_rates(self, pass_rates: pd.DataFrame,
                        filename: str = "pass_rates.png") -> str:
        """Bar chart with confidence intervals for pass rates"""
        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.arange(len(pass_rates))
        colors = sns.color_palette(COLOR_PALETTE, len(pass_rates))

        bars = ax.bar(x, pass_rates['pass_rate'] * 100, color=colors)

        # Add error bars for confidence intervals
        yerr_lower = (pass_rates['pass_rate'] - pass_rates['ci_lower']) * 100
        yerr_upper = (pass_rates['ci_upper'] - pass_rates['pass_rate']) * 100
        ax.errorbar(x, pass_rates['pass_rate'] * 100,
                   yerr=[yerr_lower, yerr_upper],
                   fmt='none', color='black', capsize=5)

        ax.set_xlabel('Model')
        ax.set_ylabel('Pass Rate (%)')
        ax.set_title('Model Pass Rates with 95% Confidence Intervals')
        ax.set_xticks(x)
        ax.set_xticklabels(pass_rates['model'])
        ax.set_ylim(0, 100)

        # Add value labels
        for bar, rate in zip(bars, pass_rates['pass_rate']):
            height = bar.get_height()
            ax.annotate(f'{rate*100:.1f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=10, fontweight='bold')

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_pass_fail_by_category(self, df: pd.DataFrame, category_col: str,
                                    filename: str = None) -> str:
        """Stacked bar showing pass/fail distribution by category"""
        if filename is None:
            filename = f"pass_fail_by_{category_col.lower().replace(' ', '_')}.png"

        if category_col not in df.columns or 'Pass/Fail' not in df.columns:
            return ""

        # Create contingency table
        cross_tab = pd.crosstab(df[category_col], df['Pass/Fail'])

        fig, ax = plt.subplots(figsize=(12, 6))

        cross_tab.plot(kind='bar', stacked=True, ax=ax, color=['#e74c3c', '#2ecc71'])

        ax.set_xlabel(category_col)
        ax.set_ylabel('Count')
        ax.set_title(f'Pass/Fail Distribution by {category_col}')
        ax.legend(title='Result')
        plt.xticks(rotation=45, ha='right')

        plt.tight_layout()
        return self._save_figure(fig, filename)

    # === Statistical Visualization ===

    def plot_confidence_intervals(self, ci_df: pd.DataFrame,
                                   filename: str = "confidence_intervals.png") -> str:
        """Forest plot of confidence intervals"""
        fig, ax = plt.subplots(figsize=(10, 8))

        y_pos = np.arange(len(ci_df))

        # Plot points and error bars
        ax.errorbar(ci_df['mean'], y_pos,
                   xerr=[ci_df['mean'] - ci_df['ci_lower'],
                         ci_df['ci_upper'] - ci_df['mean']],
                   fmt='o', color='steelblue', capsize=4, markersize=8)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(ci_df['metric'])
        ax.set_xlabel('Score')
        ax.set_title('Hunyuan 2.0 Metrics with 95% Confidence Intervals')
        ax.axvline(x=3, color='gray', linestyle='--', alpha=0.5, label='Midpoint (3)')
        ax.set_xlim(1, 5)
        ax.legend()

        # Add mean values as text
        for i, row in ci_df.iterrows():
            ax.annotate(f'{row["mean"]:.2f}',
                       xy=(row['ci_upper'] + 0.1, i),
                       va='center', fontsize=9)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_effect_sizes(self, comparison_df: pd.DataFrame,
                          filename: str = "effect_sizes.png") -> str:
        """Bar chart of Cohen's d effect sizes"""
        fig, ax = plt.subplots(figsize=(12, 6))

        metrics = comparison_df['metric'].tolist()
        x = np.arange(len(metrics))
        width = 0.35

        # Plot effect sizes vs GPT and Gemini
        if 'vs_gpt_cohens_d' in comparison_df.columns:
            ax.bar(x - width/2, comparison_df['vs_gpt_cohens_d'], width,
                  label='vs GPT-5.1', color='steelblue')
        if 'vs_gemini_cohens_d' in comparison_df.columns:
            ax.bar(x + width/2, comparison_df['vs_gemini_cohens_d'], width,
                  label='vs Gemini-3', color='coral')

        ax.set_xlabel('Metric')
        ax.set_ylabel("Cohen's d (Effect Size)")
        ax.set_title("Effect Sizes: Hunyuan 2.0 vs Other Models\n(negative = Hunyuan lower)")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=45, ha='right')
        ax.legend()
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

        # Add interpretation lines
        for threshold, label in [(0.2, 'small'), (0.5, 'medium'), (0.8, 'large')]:
            ax.axhline(y=-threshold, color='gray', linestyle=':', alpha=0.5)
            ax.axhline(y=threshold, color='gray', linestyle=':', alpha=0.5)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_prompt_type_comparison(self, prompt_df: pd.DataFrame,
                                     filename: str = "prompt_type_comparison.png") -> str:
        """Compare Structured vs Unstructured performance"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Left: Pass rate comparison
        ax1 = axes[0]
        colors = ['#3498db', '#e74c3c']
        bars = ax1.bar(prompt_df['prompt_type'], prompt_df['pass_rate'] * 100, color=colors)
        ax1.set_xlabel('Prompt Type')
        ax1.set_ylabel('Pass Rate (%)')
        ax1.set_title('Pass Rate by Prompt Type')

        for bar in bars:
            height = bar.get_height()
            ax1.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=11, fontweight='bold')

        # Right: Count comparison
        ax2 = axes[1]
        ax2.bar(prompt_df['prompt_type'], prompt_df['count'], color=colors)
        ax2.set_xlabel('Prompt Type')
        ax2.set_ylabel('Count')
        ax2.set_title('Sample Count by Prompt Type')

        plt.tight_layout()
        return self._save_figure(fig, filename)

    # === Multi-Model Comparison Plots ===

    def plot_multimodel_pass_rates_by_category(self, pass_rate_df: pd.DataFrame,
                                                category_name: str = "Category",
                                                filename: str = "multimodel_pass_rates.png") -> str:
        """Grouped bar chart of pass rates by category across all models"""
        if pass_rate_df.empty:
            return ""

        fig, ax = plt.subplots(figsize=(14, 7))

        categories = pass_rate_df.index.tolist()
        x = np.arange(len(categories))
        width = 0.25

        colors = {'hunyuan': '#e74c3c', 'gpt': '#3498db', 'gemini': '#2ecc71'}

        for i, model in enumerate(['hunyuan', 'gpt', 'gemini']):
            if model in pass_rate_df.columns:
                offset = (i - 1) * width
                values = pass_rate_df[model].fillna(0) * 100
                bars = ax.bar(x + offset, values, width, label=model.upper(), color=colors[model])

        ax.set_xlabel(category_name)
        ax.set_ylabel('Pass Rate (%)')
        ax.set_title(f'Pass Rate by {category_name} Across All Models')
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim(0, 100)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_multimodel_heatmap(self, heatmap_df: pd.DataFrame,
                                 title: str = "Model Comparison",
                                 value_label: str = "Value",
                                 filename: str = "multimodel_heatmap.png",
                                 fmt: str = ".1%",
                                 cmap: str = "RdYlGn") -> str:
        """Heatmap comparing models across categories"""
        if heatmap_df.empty:
            return ""

        fig, ax = plt.subplots(figsize=(10, max(6, len(heatmap_df) * 0.5)))

        # Rename columns for display
        display_df = heatmap_df.copy()
        display_df.columns = [c.upper() if c in ['hunyuan', 'gpt', 'gemini'] else c for c in display_df.columns]

        sns.heatmap(display_df, annot=True, fmt=fmt, cmap=cmap,
                   ax=ax, cbar_kws={'label': value_label},
                   vmin=0, vmax=1 if '%' in fmt else None)

        ax.set_title(title)
        ax.set_xlabel('Model')
        ax.set_ylabel('')

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_multimodel_metric_comparison(self, unified_df: pd.DataFrame,
                                           metric_suffix: str = '_mean',
                                           filename: str = "multimodel_metrics.png") -> str:
        """Grouped bar chart comparing all metrics across models"""
        if unified_df.empty:
            return ""

        fig, ax = plt.subplots(figsize=(16, 8))

        metrics = unified_df['metric'].tolist()
        x = np.arange(len(metrics))
        width = 0.25

        colors = {'hunyuan': '#e74c3c', 'gpt': '#3498db', 'gemini': '#2ecc71'}
        labels = {'hunyuan': 'Hunyuan 2.0', 'gpt': 'GPT-5.1', 'gemini': 'Gemini-3-Pro'}

        for i, model in enumerate(['hunyuan', 'gpt', 'gemini']):
            col_name = f'{model}{metric_suffix}'
            if col_name in unified_df.columns:
                offset = (i - 1) * width
                values = unified_df[col_name].fillna(0)
                ax.bar(x + offset, values, width, label=labels[model], color=colors[model])

        ax.set_xlabel('Metric')
        ax.set_ylabel('Mean Score')
        ax.set_title('Metric Comparison Across All Models')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim(1, 5)
        ax.axhline(y=3, color='gray', linestyle='--', alpha=0.5)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_multimodel_ci_comparison(self, unified_ci_df: pd.DataFrame,
                                       filename: str = "multimodel_confidence_intervals.png") -> str:
        """Forest plot comparing confidence intervals across all models"""
        if unified_ci_df.empty:
            return ""

        metrics = unified_ci_df['metric'].tolist()
        n_metrics = len(metrics)

        fig, ax = plt.subplots(figsize=(12, max(8, n_metrics * 0.8)))

        colors = {'hunyuan': '#e74c3c', 'gpt': '#3498db', 'gemini': '#2ecc71'}
        offsets = {'hunyuan': -0.2, 'gpt': 0, 'gemini': 0.2}
        labels = {'hunyuan': 'Hunyuan 2.0', 'gpt': 'GPT-5.1', 'gemini': 'Gemini-3-Pro'}

        y_pos = np.arange(n_metrics)

        for model in ['hunyuan', 'gpt', 'gemini']:
            mean_col = f'{model}_mean'
            ci_lower_col = f'{model}_ci_lower'
            ci_upper_col = f'{model}_ci_upper'

            if all(col in unified_ci_df.columns for col in [mean_col, ci_lower_col, ci_upper_col]):
                means = unified_ci_df[mean_col].values
                ci_lowers = unified_ci_df[ci_lower_col].values
                ci_uppers = unified_ci_df[ci_upper_col].values

                xerr = [means - ci_lowers, ci_uppers - means]

                ax.errorbar(means, y_pos + offsets[model], xerr=xerr,
                           fmt='o', color=colors[model], capsize=3,
                           markersize=6, label=labels[model])

        ax.set_yticks(y_pos)
        ax.set_yticklabels(metrics)
        ax.set_xlabel('Score')
        ax.set_title('Metric Comparison with 95% Confidence Intervals')
        ax.axvline(x=3, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlim(1, 5)
        ax.legend(loc='lower right')

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_multimodel_language_comparison(self, lang_df: pd.DataFrame,
                                             filename: str = "multimodel_language.png") -> str:
        """Compare language performance across all models"""
        if lang_df.empty:
            return ""

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        languages = lang_df['language'].tolist()
        x = np.arange(len(languages))
        width = 0.25

        colors = {'hunyuan': '#e74c3c', 'gpt': '#3498db', 'gemini': '#2ecc71'}
        labels = {'hunyuan': 'Hunyuan 2.0', 'gpt': 'GPT-5.1', 'gemini': 'Gemini-3-Pro'}

        # Left: Pass rate comparison
        ax1 = axes[0]
        for i, model in enumerate(['hunyuan', 'gpt', 'gemini']):
            col = f'{model}_pass_rate'
            if col in lang_df.columns:
                offset = (i - 1) * width
                values = lang_df[col].fillna(0) * 100
                ax1.bar(x + offset, values, width, label=labels[model], color=colors[model])

        ax1.set_xlabel('Language')
        ax1.set_ylabel('Pass Rate (%)')
        ax1.set_title('Pass Rate by Language')
        ax1.set_xticks(x)
        ax1.set_xticklabels(languages)
        ax1.legend()
        ax1.set_ylim(0, 100)

        # Right: Accuracy comparison
        ax2 = axes[1]
        for i, model in enumerate(['hunyuan', 'gpt', 'gemini']):
            col = f'{model}_Accuracy_mean'
            if col in lang_df.columns:
                offset = (i - 1) * width
                values = lang_df[col].fillna(0)
                ax2.bar(x + offset, values, width, label=labels[model], color=colors[model])

        ax2.set_xlabel('Language')
        ax2.set_ylabel('Mean Accuracy Score')
        ax2.set_title('Accuracy by Language')
        ax2.set_xticks(x)
        ax2.set_xticklabels(languages)
        ax2.legend()
        ax2.set_ylim(1, 5)

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def plot_multimodel_failure_comparison(self, failure_df: pd.DataFrame,
                                            filename: str = "multimodel_failures.png") -> str:
        """Compare failure taxonomy distribution across all models"""
        if failure_df.empty:
            return ""

        fig, ax = plt.subplots(figsize=(14, 8))

        failure_types = failure_df['failure_type'].tolist()
        x = np.arange(len(failure_types))
        width = 0.25

        colors = {'hunyuan': '#e74c3c', 'gpt': '#3498db', 'gemini': '#2ecc71'}
        labels = {'hunyuan': 'Hunyuan 2.0', 'gpt': 'GPT-5.1', 'gemini': 'Gemini-3-Pro'}

        for i, model in enumerate(['hunyuan', 'gpt', 'gemini']):
            col = f'{model}_percentage'
            if col in failure_df.columns:
                offset = (i - 1) * width
                values = failure_df[col].fillna(0)
                ax.bar(x + offset, values, width, label=labels[model], color=colors[model])

        ax.set_xlabel('Failure Type')
        ax.set_ylabel('Percentage of Failures (%)')
        ax.set_title('Failure Type Distribution Across All Models')
        ax.set_xticks(x)
        ax.set_xticklabels(failure_types, rotation=45, ha='right')
        ax.legend()

        plt.tight_layout()
        return self._save_figure(fig, filename)

    def generate_all_visualizations(self, data: Dict) -> Dict[str, str]:
        """Generate all visualizations from analysis data"""
        generated = {}

        if 'hunyuan_df' in data and 'metrics' in data:
            generated['metric_distributions'] = self.plot_metric_distributions(
                data['hunyuan_df'], data['metrics'])

        if 'model_dfs' in data and 'metrics' in data:
            generated['metric_boxplots'] = self.plot_metric_boxplots(
                data['model_dfs'], data['metrics'])

        if 'correlation_matrix' in data:
            pvalues = data.get('correlation_pvalues')
            generated['correlation_heatmap'] = self.plot_correlation_heatmap(
                data['correlation_matrix'], pvalues)

        if 'confidence_intervals' in data:
            generated['confidence_intervals'] = self.plot_confidence_intervals(
                data['confidence_intervals'])

        if 'pass_fail_proportions' in data:
            generated['pass_rates'] = self.plot_pass_rates(data['pass_fail_proportions'])

        if 'model_comparison' in data:
            generated['effect_sizes'] = self.plot_effect_sizes(data['model_comparison'])

        if 'by_taxonomy_l1' in data:
            generated['domain_breakdown'] = self.plot_domain_breakdown(
                data['by_taxonomy_l1'], 'category')

        if 'by_language' in data:
            generated['language_comparison'] = self.plot_language_comparison(data['by_language'])

        if 'failure_summary' in data:
            generated['failure_taxonomy'] = self.plot_failure_taxonomy(data['failure_summary'])

        if 'by_prompt_type' in data:
            generated['prompt_type_comparison'] = self.plot_prompt_type_comparison(
                data['by_prompt_type'])

        return generated
