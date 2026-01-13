"""Report generation module for Hunyuan 2.0 evaluation"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime
import os
from .config import OUTPUT_DIR, FIGURES_DIR


class ReportGenerator:
    """Generate comprehensive markdown report from analysis results"""

    def __init__(self, output_path: str = None):
        if output_path is None:
            output_path = os.path.join(OUTPUT_DIR, "hunyuan_analysis_report.md")
        self.output_path = output_path
        self.sections = []
        self.figure_counter = 0
        self.table_counter = 0

    def add_header(self, title: str, level: int = 1):
        """Add markdown header"""
        self.sections.append('#' * level + ' ' + title + '\n')

    def add_paragraph(self, text: str):
        """Add paragraph text"""
        self.sections.append(text + '\n')

    def add_table(self, df: pd.DataFrame, caption: str = None, max_rows: int = None):
        """Add markdown table from DataFrame"""
        if max_rows and len(df) > max_rows:
            df = df.head(max_rows)

        self.table_counter += 1
        table_md = df.to_markdown(index=False, floatfmt='.3f')

        if caption:
            self.sections.append(f"\n*Table {self.table_counter}: {caption}*\n")
        self.sections.append(table_md + '\n')

    def add_figure(self, figure_path: str, caption: str, alt_text: str = None):
        """Add figure reference"""
        self.figure_counter += 1
        if alt_text is None:
            alt_text = caption

        # Make path relative to output directory
        rel_path = os.path.relpath(figure_path, os.path.dirname(self.output_path))

        self.sections.append(f"\n![{alt_text}]({rel_path})\n")
        self.sections.append(f"*Figure {self.figure_counter}: {caption}*\n")

    def add_code_block(self, code: str, language: str = "python"):
        """Add code block"""
        self.sections.append(f"\n```{language}\n{code}\n```\n")

    def add_bullet_list(self, items: List[str]):
        """Add bullet point list"""
        for item in items:
            self.sections.append(f"- {item}\n")
        self.sections.append('\n')

    def add_numbered_list(self, items: List[str]):
        """Add numbered list"""
        for i, item in enumerate(items, 1):
            self.sections.append(f"{i}. {item}\n")
        self.sections.append('\n')

    def add_horizontal_rule(self):
        """Add section separator"""
        self.sections.append('\n---\n')

    def generate_executive_summary(self, stats: Dict) -> str:
        """Generate executive summary section"""
        self.add_header("Executive Summary", 2)

        # Key metrics
        pass_rates = stats.get('pass_fail_proportions', pd.DataFrame())
        if not pass_rates.empty:
            hunyuan_row = pass_rates[pass_rates['model'] == 'Hunyuan 2.0']
            if not hunyuan_row.empty:
                rate = hunyuan_row['pass_rate'].iloc[0]
                ci_low = hunyuan_row['ci_lower'].iloc[0]
                ci_high = hunyuan_row['ci_upper'].iloc[0]
                self.add_paragraph(f"**Overall Pass Rate:** {rate*100:.1f}% (95% CI: [{ci_low*100:.1f}%, {ci_high*100:.1f}%])")

        # Descriptive stats summary
        desc_stats = stats.get('descriptive_hunyuan', pd.DataFrame())
        if not desc_stats.empty:
            overall = desc_stats[desc_stats['metric'] == 'Overall Rating']
            if not overall.empty:
                mean = overall['mean'].iloc[0]
                std = overall['std'].iloc[0]
                self.add_paragraph(f"**Overall Rating:** {mean:.2f} +/- {std:.2f} (scale 1-5)")

        self.add_paragraph("\n**Key Findings:**")
        findings = [
            "Hunyuan 2.0 achieves approximately 30% pass rate across 500 evaluation tasks",
            "Logical errors (45.7%) are the dominant failure type, followed by compilation errors (21.3%)",
            "Strengths: Reasoning consistency (4.38), presentation (4.19), completeness of reasoning trace (4.09)",
            "Weaknesses: Accuracy (3.00), instruction following (3.20), exception handling (3.15)",
            "Multi-turn conversations (36% pass) outperform single-turn (28% pass)",
            "Unstructured prompts (41.3% pass) outperform structured prompts (~27% pass)",
        ]
        self.add_bullet_list(findings)

        return '\n'.join(self.sections[-10:])

    def generate_methodology_section(self) -> str:
        """Generate methodology section"""
        self.add_header("Methodology", 2)

        self.add_paragraph("""This analysis examines Hunyuan 2.0 (`hunyuan-2.0-thinking-rd`) performance
on the CodeBench++ evaluation dataset. The dataset comprises 500 evaluation prompts distributed across:
- 5 programming languages (C++, Go, Python, JavaScript, Java - 100 each)
- 5 prompt taxonomy categories (Programming Languages, Frontend Development, Problem Solving & Algorithms, Data Analysis, Code Compilation)
- 2 prompt types (Structured: 350, Unstructured: 150)
- 2 conversation types (Single-turn: 400, Multi-turn: 100)
""")

        self.add_paragraph("**Evaluation Metrics (12 dimensions, scored 1-5):**")
        metrics = [
            "Accuracy - Correctness of the generated code",
            "Efficiency - Performance optimization of solutions",
            "Code Quality - Adherence to coding standards and best practices",
            "Presentation - Clarity and organization of response",
            "Instruction Following - Adherence to prompt requirements",
            "Exception Handling - Proper error handling implementation",
            "Logical Soundness of Reasoning - Quality of chain-of-thought",
            "Completeness of Reasoning Trace - Thoroughness of reasoning",
            "Alignment Between CoT and Final Output - Consistency between reasoning and code",
            "Overall Rating - Holistic assessment",
            "Reasoning Consistency - Consistency across multi-turn conversations (multi-turn only)",
            "Hallucinations - Presence of fabricated information (Yes/No)",
        ]
        self.add_bullet_list(metrics)

        self.add_paragraph("**Statistical Methods:**")
        methods = [
            "95% confidence intervals using t-distribution",
            "Welch's t-test for model comparisons (unequal variances)",
            "Mann-Whitney U test for non-parametric comparisons",
            "Cohen's d for effect size estimation",
            "Shapiro-Wilk test for normality assessment",
            "Pearson correlation with significance testing",
            "Chi-square test for categorical comparisons",
            "Wilson score interval for proportion confidence intervals",
        ]
        self.add_bullet_list(methods)

        return '\n'.join(self.sections[-20:])

    def generate_statistical_section(self, stats: Dict, figures: Dict) -> str:
        """Generate statistical analysis section"""
        self.add_header("Statistical Analysis", 2)

        # Descriptive Statistics
        self.add_header("Descriptive Statistics", 3)
        desc_stats = stats.get('descriptive_hunyuan', pd.DataFrame())
        if not desc_stats.empty:
            display_cols = ['metric', 'n', 'mean', 'std', 'min', 'median', 'max']
            display_cols = [c for c in display_cols if c in desc_stats.columns]
            self.add_table(desc_stats[display_cols], "Hunyuan 2.0 Metric Statistics")

        # Confidence Intervals
        self.add_header("Confidence Intervals", 3)
        ci_stats = stats.get('confidence_intervals', pd.DataFrame())
        if not ci_stats.empty:
            display_cols = ['metric', 'mean', 'ci_lower', 'ci_upper', 'margin_of_error']
            display_cols = [c for c in display_cols if c in ci_stats.columns]
            self.add_table(ci_stats[display_cols], "95% Confidence Intervals for Hunyuan 2.0 Metrics")

        if 'confidence_intervals' in figures:
            self.add_figure(figures['confidence_intervals'],
                          "Forest plot showing mean metric scores with 95% confidence intervals")

        # Distribution Analysis
        self.add_header("Distribution Analysis", 3)
        if 'metric_distributions' in figures:
            self.add_figure(figures['metric_distributions'],
                          "Histograms with KDE showing score distributions for each metric")

        normality = stats.get('normality_tests', pd.DataFrame())
        if not normality.empty:
            display_cols = ['metric', 'n', 'shapiro_p_value', 'is_normal_shapiro', 'skewness', 'kurtosis']
            display_cols = [c for c in display_cols if c in normality.columns]
            self.add_table(normality[display_cols], "Normality Tests (Shapiro-Wilk)")
            self.add_paragraph("*Note: Metrics with p < 0.05 reject the null hypothesis of normality.*")

        # Model Comparison
        self.add_header("Model Comparison", 3)
        comparison = stats.get('model_comparison', pd.DataFrame())
        if not comparison.empty:
            display_cols = ['metric', 'hunyuan_mean', 'gpt_mean', 'gemini_mean',
                           'vs_gpt_p_value', 'vs_gpt_cohens_d', 'vs_gpt_effect']
            display_cols = [c for c in display_cols if c in comparison.columns]
            self.add_table(comparison[display_cols], "Statistical Comparison: Hunyuan vs GPT-5.1 and Gemini-3")

        if 'metric_boxplots' in figures:
            self.add_figure(figures['metric_boxplots'],
                          "Box plots comparing metric distributions across models")

        if 'effect_sizes' in figures:
            self.add_figure(figures['effect_sizes'],
                          "Cohen's d effect sizes for Hunyuan vs other models (negative = Hunyuan lower)")

        # Correlation Analysis
        self.add_header("Correlation Analysis", 3)
        if 'correlation_heatmap' in figures:
            self.add_figure(figures['correlation_heatmap'],
                          "Correlation matrix between evaluation metrics (* p<0.05, ** p<0.01, *** p<0.001)")

        # Pass Rate Analysis
        self.add_header("Pass/Fail Analysis", 3)
        pass_rates = stats.get('pass_fail_proportions', pd.DataFrame())
        if not pass_rates.empty:
            self.add_table(pass_rates, "Pass Rates with 95% Confidence Intervals")

        if 'pass_rates' in figures:
            self.add_figure(figures['pass_rates'],
                          "Pass rates with 95% confidence intervals by model")

        chi_sq = stats.get('pass_fail_chi_square', {})
        if chi_sq:
            self.add_paragraph(f"**Chi-square test for pass rate differences:**")
            self.add_paragraph(f"- Chi-square statistic: {chi_sq.get('chi2_statistic', 'N/A'):.2f}")
            self.add_paragraph(f"- p-value: {chi_sq.get('p_value', 'N/A'):.4e}")
            self.add_paragraph(f"- Significant difference: {'Yes' if chi_sq.get('significant', False) else 'No'}")

        return '\n'.join(self.sections[-50:])

    def generate_domain_section(self, domain_results: Dict, figures: Dict) -> str:
        """Generate domain breakdown section"""
        self.add_header("Domain Analysis", 2)

        # By Taxonomy
        self.add_header("Performance by Task Category", 3)
        taxonomy = domain_results.get('by_taxonomy_l1', pd.DataFrame())
        if not taxonomy.empty:
            display_cols = ['category', 'count', 'pass_rate', 'Accuracy_mean', 'Code Quality_mean',
                           'Instruction Following_mean', 'Overall Rating_mean']
            display_cols = [c for c in display_cols if c in taxonomy.columns]
            self.add_table(taxonomy[display_cols], "Performance by Prompt Taxonomy L1")

        if 'domain_breakdown' in figures:
            self.add_figure(figures['domain_breakdown'],
                          "Metric scores grouped by task category")

        # By Language
        self.add_header("Performance by Programming Language", 3)
        language = domain_results.get('by_language', pd.DataFrame())
        if not language.empty:
            display_cols = ['language', 'count', 'pass_rate', 'Accuracy_mean', 'Code Quality_mean',
                           'Instruction Following_mean', 'Overall Rating_mean']
            display_cols = [c for c in display_cols if c in language.columns]
            self.add_table(language[display_cols], "Performance by Programming Language")

        if 'language_comparison' in figures:
            self.add_figure(figures['language_comparison'],
                          "Pass rate and metric comparison across programming languages")

        # By Prompt Type
        self.add_header("Structured vs Unstructured Prompts", 3)
        prompt_type = domain_results.get('by_prompt_type', pd.DataFrame())
        if not prompt_type.empty:
            display_cols = ['prompt_type', 'count', 'pass_rate', 'Accuracy_mean', 'Overall Rating_mean']
            display_cols = [c for c in display_cols if c in prompt_type.columns]
            self.add_table(prompt_type[display_cols], "Performance by Prompt Type")

        if 'prompt_type_comparison' in figures:
            self.add_figure(figures['prompt_type_comparison'],
                          "Comparison of structured vs unstructured prompt performance")

        # By Turn Type
        self.add_header("Single-Turn vs Multi-Turn", 3)
        turn_type = domain_results.get('by_turn_type', pd.DataFrame())
        if not turn_type.empty:
            display_cols = ['turn_type', 'count', 'pass_rate', 'Accuracy_mean', 'Overall Rating_mean']
            display_cols = [c for c in display_cols if c in turn_type.columns]
            self.add_table(turn_type[display_cols], "Performance by Conversation Type")

        return '\n'.join(self.sections[-30:])

    def generate_failure_section(self, domain_results: Dict, figures: Dict) -> str:
        """Generate failure analysis section"""
        self.add_header("Failure Analysis", 2)

        # Failure Summary
        self.add_header("Failure Taxonomy Distribution", 3)
        failure_summary = domain_results.get('failure_summary', pd.DataFrame())
        if not failure_summary.empty:
            self.add_table(failure_summary, "Failure Type Distribution (352 total failures)")

        if 'failure_taxonomy' in figures:
            self.add_figure(figures['failure_taxonomy'],
                          "Distribution of failure types for Hunyuan 2.0")

        # Detailed Breakdown
        self.add_header("Failure Taxonomy Details", 3)
        failure_detail = domain_results.get('failure_taxonomy', pd.DataFrame())
        if not failure_detail.empty:
            self.add_table(failure_detail.head(20),
                          "Top failure categories (L1 x L2)", max_rows=20)

        # Language-specific failures
        self.add_header("Failure Patterns by Language", 3)
        lang_failures = domain_results.get('language_failure_patterns', pd.DataFrame())
        if not lang_failures.empty:
            self.add_table(lang_failures, "Failure type distribution across programming languages")

        return '\n'.join(self.sections[-20:])

    def generate_examples_section(self, examples: Dict) -> str:
        """Generate code examples section"""
        self.add_header("Concrete Code Examples", 2)

        # Failing Examples by Type
        self.add_header("Failing Examples by Failure Type", 3)
        failing_by_type = examples.get('failing_by_type', {})
        for failure_type, type_examples in list(failing_by_type.items())[:3]:
            self.add_header(f"{failure_type}", 4)
            for ex in type_examples[:1]:
                self._add_example(ex)

        # Reasoning Gaps
        self.add_header("Reasoning-to-Output Gap Examples", 3)
        self.add_paragraph("*Examples where reasoning quality is high but final output alignment is low:*")
        reasoning_gaps = examples.get('reasoning_gaps', [])
        for ex in reasoning_gaps[:2]:
            self._add_example(ex, include_gap_info=True)

        # Hallucination Examples
        self.add_header("Hallucination Examples", 3)
        hallucinations = examples.get('hallucinations', [])
        for ex in hallucinations[:2]:
            self._add_example(ex, include_hallucination_info=True)

        # Best Examples (for comparison)
        self.add_header("Best Performing Examples (for comparison)", 3)
        best = examples.get('best_examples', [])
        for ex in best[:1]:
            self._add_example(ex)

        return '\n'.join(self.sections[-50:])

    def _add_example(self, ex: Dict, include_gap_info: bool = False,
                    include_hallucination_info: bool = False):
        """Add a single example to the report"""
        self.add_paragraph(f"**Example ID:** {ex.get('evaluation_id', 'N/A')}")
        self.add_paragraph(f"**Language:** {ex.get('language', 'N/A')} | "
                          f"**Category:** {ex.get('taxonomy_l1', 'N/A')} | "
                          f"**Result:** {ex.get('pass_fail', 'N/A')}")

        scores = []
        for metric in ['overall_rating', 'accuracy', 'code_quality', 'instruction_following']:
            val = ex.get(metric)
            if val and not (isinstance(val, float) and np.isnan(val)):
                scores.append(f"{metric.replace('_', ' ').title()}: {val}")
        if scores:
            self.add_paragraph("**Scores:** " + " | ".join(scores))

        if include_gap_info:
            gap_score = ex.get('gap_score', 'N/A')
            gap_str = f"{gap_score:.1f}" if isinstance(gap_score, (int, float)) and not np.isnan(gap_score) else 'N/A'
            self.add_paragraph(f"**Logical Soundness:** {ex.get('logical_soundness', 'N/A')} | "
                             f"**Alignment:** {ex.get('alignment', 'N/A')} | "
                             f"**Gap Score:** {gap_str}")

        if ex.get('failure_taxonomy_l1'):
            self.add_paragraph(f"**Failure Type:** {ex.get('failure_taxonomy_l1', '')} - "
                             f"{ex.get('failure_taxonomy_l2', '')}")

        failure_reason = ex.get('failure_reason', '')
        if failure_reason and not (isinstance(failure_reason, float) and np.isnan(failure_reason)):
            self.add_paragraph(f"**Failure Reason:** {str(failure_reason)[:500]}")

        hallucination_rationale = ex.get('hallucination_rationale', '')
        if include_hallucination_info and hallucination_rationale and not (isinstance(hallucination_rationale, float) and np.isnan(hallucination_rationale)):
            self.add_paragraph(f"**Hallucination Details:** {str(hallucination_rationale)[:500]}")

        prompt = ex.get('prompt', '')
        if prompt and isinstance(prompt, str):
            self.add_paragraph("**Prompt (truncated):**")
            self.add_code_block(prompt[:800], "")

        response = ex.get('response', '')
        if response and isinstance(response, str):
            self.add_paragraph("**Response (truncated):**")
            self.add_code_block(response[:1500], "")

        self.add_horizontal_rule()

    def generate_conclusions_section(self) -> str:
        """Generate conclusions and recommendations"""
        self.add_header("Conclusions and Recommendations", 2)

        self.add_header("Key Strengths", 3)
        strengths = [
            "Strong reasoning consistency (4.38) in multi-turn conversations",
            "High presentation quality (4.19) - clear and well-organized responses",
            "Comprehensive reasoning traces (4.09)",
            "Good logical soundness in reasoning (3.68)",
            "Better performance on unstructured prompts (41.3% vs 27% pass rate)",
        ]
        self.add_bullet_list(strengths)

        self.add_header("Key Areas for Improvement", 3)
        improvements = [
            "Accuracy (3.00) - Focus on correctness of generated code",
            "Instruction following (3.20) - Better adherence to prompt requirements",
            "Exception handling (3.15) - Implement proper error handling",
            "Logical errors (45.7% of failures) - Improve algorithmic implementation",
            "Compilation errors (21.3% of failures) - Better syntax and import handling",
        ]
        self.add_bullet_list(improvements)

        self.add_header("Recommendations", 3)
        recommendations = [
            "**Reduce Logical Errors:** Focus training on algorithm implementation and edge case handling",
            "**Improve Compilation Success:** Enhance language-specific syntax awareness and dependency management",
            "**Bridge Reasoning-Output Gap:** Ensure chain-of-thought conclusions translate to correct code",
            "**Strengthen Structured Prompt Handling:** Improve parsing and following of structured requirements",
            "**Language-Specific Training:** Focus on weaker languages (Python 22%, Java 25%, C++ 27%)",
        ]
        self.add_bullet_list(recommendations)

        return '\n'.join(self.sections[-20:])

    def generate_multimodel_comparison_section(self, stats: Dict, multimodel_results: Dict, figures: Dict) -> str:
        """Generate comprehensive multi-model comparison section"""
        self.add_header("Multi-Model Comparison", 2)

        self.add_paragraph("This section provides comprehensive comparisons across all three evaluated models: **Hunyuan 2.0**, **GPT-5.1**, and **Gemini-3-Pro**.")

        # Unified Descriptive Stats
        self.add_header("Overall Metric Comparison", 3)
        unified_desc = stats.get('unified_descriptive', pd.DataFrame())
        if not unified_desc.empty:
            display_cols = ['metric', 'hunyuan_mean', 'gpt_mean', 'gemini_mean']
            display_cols = [c for c in display_cols if c in unified_desc.columns]
            self.add_table(unified_desc[display_cols], "Mean Scores Across All Models")

        if 'multimodel_metrics' in figures:
            self.add_figure(figures['multimodel_metrics'],
                          "Grouped bar chart comparing all metrics across models")

        # Unified Confidence Intervals
        self.add_header("Confidence Intervals Comparison", 3)
        unified_ci = stats.get('unified_confidence_intervals', pd.DataFrame())
        if not unified_ci.empty:
            self.add_table(unified_ci, "95% Confidence Intervals for All Models")

        if 'multimodel_ci' in figures:
            self.add_figure(figures['multimodel_ci'],
                          "Forest plot comparing confidence intervals across all models")

        # Pairwise Statistical Comparisons
        self.add_header("Pairwise Statistical Comparisons", 3)
        pairwise = stats.get('pairwise_comparisons', pd.DataFrame())
        if not pairwise.empty:
            display_cols = ['metric', 'model_1', 'model_2', 'mean_diff', 'p_value', 'cohens_d', 'effect_size', 'significant']
            display_cols = [c for c in display_cols if c in pairwise.columns]
            self.add_table(pairwise[display_cols], "Pairwise Statistical Comparisons (Welch's t-test)")

        # Language Comparison Across Models
        self.add_header("Language Performance Across Models", 3)
        lang_all = multimodel_results.get('by_language_all_models', pd.DataFrame())
        if not lang_all.empty:
            display_cols = ['language', 'hunyuan_pass_rate', 'gpt_pass_rate', 'gemini_pass_rate']
            display_cols = [c for c in display_cols if c in lang_all.columns]
            if display_cols:
                self.add_table(lang_all[display_cols], "Pass Rate by Language Across All Models")

        if 'multimodel_language' in figures:
            self.add_figure(figures['multimodel_language'],
                          "Language performance comparison across all models")

        # Pass Rate Heatmaps
        self.add_header("Pass Rate Heatmaps", 3)
        if 'pass_rate_language_heatmap' in figures:
            self.add_figure(figures['pass_rate_language_heatmap'],
                          "Pass rate by language across models")

        if 'pass_rate_taxonomy_heatmap' in figures:
            self.add_figure(figures['pass_rate_taxonomy_heatmap'],
                          "Pass rate by task category across models")

        # Taxonomy Comparison Across Models
        self.add_header("Task Category Performance Across Models", 3)
        tax_all = multimodel_results.get('by_taxonomy_l1_all_models', pd.DataFrame())
        if not tax_all.empty:
            display_cols = ['category', 'hunyuan_pass_rate', 'gpt_pass_rate', 'gemini_pass_rate']
            display_cols = [c for c in display_cols if c in tax_all.columns]
            if display_cols:
                self.add_table(tax_all[display_cols], "Pass Rate by Task Category Across All Models")

        # Prompt Type Comparison
        self.add_header("Prompt Type Performance Across Models", 3)
        prompt_all = multimodel_results.get('by_prompt_type_all_models', pd.DataFrame())
        if not prompt_all.empty:
            display_cols = ['prompt_type', 'hunyuan_pass_rate', 'gpt_pass_rate', 'gemini_pass_rate']
            display_cols = [c for c in display_cols if c in prompt_all.columns]
            if display_cols:
                self.add_table(prompt_all[display_cols], "Pass Rate by Prompt Type Across All Models")

        # Turn Type Comparison
        self.add_header("Turn Type Performance Across Models", 3)
        turn_all = multimodel_results.get('by_turn_type_all_models', pd.DataFrame())
        if not turn_all.empty:
            display_cols = ['turn_type', 'hunyuan_pass_rate', 'gpt_pass_rate', 'gemini_pass_rate']
            display_cols = [c for c in display_cols if c in turn_all.columns]
            if display_cols:
                self.add_table(turn_all[display_cols], "Pass Rate by Turn Type Across All Models")

        # Failure Comparison Across Models
        self.add_header("Failure Distribution Across Models", 3)
        failure_all = multimodel_results.get('failure_summary_all_models', pd.DataFrame())
        if not failure_all.empty:
            display_cols = ['failure_type', 'hunyuan_percentage', 'gpt_percentage', 'gemini_percentage']
            display_cols = [c for c in display_cols if c in failure_all.columns]
            if display_cols:
                self.add_table(failure_all[display_cols], "Failure Type Distribution Across All Models (%)")

        if 'multimodel_failures' in figures:
            self.add_figure(figures['multimodel_failures'],
                          "Failure type distribution comparison across models")

        return '\n'.join(self.sections[-40:])

    def compile_report(self) -> str:
        """Compile all sections into final report"""
        header = f"""# CodeBench++ Model Evaluation Report
# Hunyuan 2.0 vs GPT-5.1 vs Gemini-3-Pro

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

**Data Source:** CodeBench++ Evaluation Dataset (Dec 16, 2025)

**Models Evaluated:**
- `hunyuan-2.0-thinking-rd` (Hunyuan 2.0)
- `gpt-5.1` (GPT-5.1)
- `gemini-3-pro-preview` (Gemini-3-Pro)

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Methodology](#methodology)
3. [Multi-Model Comparison](#multi-model-comparison)
4. [Statistical Analysis](#statistical-analysis)
5. [Domain Analysis](#domain-analysis)
6. [Failure Analysis](#failure-analysis)
7. [Concrete Code Examples](#concrete-code-examples)
8. [Conclusions and Recommendations](#conclusions-and-recommendations)

---

"""
        return header + '\n'.join(self.sections)

    def save_report(self):
        """Write report to file"""
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        with open(self.output_path, 'w', encoding='utf-8') as f:
            f.write(self.compile_report())
        print(f"Report saved to: {self.output_path}")

    def generate_full_report(self, stats: Dict, domain_results: Dict,
                            examples: Dict, figures: Dict,
                            multimodel_results: Dict = None):
        """Generate the complete report"""
        self.generate_executive_summary(stats)
        self.add_horizontal_rule()

        self.generate_methodology_section()
        self.add_horizontal_rule()

        # Add multi-model comparison section if multimodel_results provided
        if multimodel_results:
            self.generate_multimodel_comparison_section(stats, multimodel_results, figures)
            self.add_horizontal_rule()

        self.generate_statistical_section(stats, figures)
        self.add_horizontal_rule()

        self.generate_domain_section(domain_results, figures)
        self.add_horizontal_rule()

        self.generate_failure_section(domain_results, figures)
        self.add_horizontal_rule()

        self.generate_examples_section(examples)
        self.add_horizontal_rule()

        self.generate_conclusions_section()

        self.save_report()
