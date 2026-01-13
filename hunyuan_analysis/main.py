#!/usr/bin/env python3
"""
Main orchestration script for Hunyuan 2.0 evaluation analysis.

This script performs comprehensive analysis of the Hunyuan 2.0 model evaluation
data, including statistical analysis, domain breakdowns, code example extraction,
visualization generation, and report compilation.

Usage:
    python -m hunyuan_analysis.main

    Or from the hunyuan_analysis directory:
    python main.py
"""

import os
import sys
import warnings
from datetime import datetime

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hunyuan_analysis.config import (
    DATA_FILE, OUTPUT_DIR, FIGURES_DIR, TABLES_DIR,
    NUMERIC_METRICS, HUNYUAN_MODEL, GPT_MODEL, GEMINI_MODEL
)
from hunyuan_analysis.data_loader import DataLoader
from hunyuan_analysis.statistical_analysis import StatisticalAnalyzer
from hunyuan_analysis.domain_analysis import DomainAnalyzer, MultiModelDomainAnalyzer
from hunyuan_analysis.example_extractor import ExampleExtractor
from hunyuan_analysis.visualization import Visualizer
from hunyuan_analysis.report_generator import ReportGenerator


def setup_directories():
    """Create output directories if they don't exist"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)
    print(f"Output directories created/verified:")
    print(f"  - {OUTPUT_DIR}")
    print(f"  - {FIGURES_DIR}")
    print(f"  - {TABLES_DIR}")


def load_data():
    """Load all data from Excel file"""
    print("\n" + "="*60)
    print("STEP 1: Loading Data")
    print("="*60)

    loader = DataLoader(DATA_FILE)

    print(f"Loading from: {DATA_FILE}")

    # Load main data
    all_tasks = loader.load_all_tasks()
    print(f"  Total entries loaded: {len(all_tasks)}")

    hunyuan_df = loader.get_hunyuan_data()
    gpt_df = loader.get_gpt_data()
    gemini_df = loader.get_gemini_data()

    print(f"  Hunyuan 2.0 entries: {len(hunyuan_df)}")
    print(f"  GPT-5.1 entries: {len(gpt_df)}")
    print(f"  Gemini-3-Pro entries: {len(gemini_df)}")

    # Load detailed data for examples
    detailed_hunyuan = loader.load_detailed_hunyuan()
    print(f"  Detailed Hunyuan entries (with prompts/responses): {len(detailed_hunyuan)}")

    # Summary stats
    summary = loader.get_summary_stats()
    print(f"\n  Quick Summary:")
    print(f"    Languages: {summary['languages']}")
    print(f"    Prompt Types: {summary['prompt_types']}")
    print(f"    Turn Types: {summary['turn_types']}")
    print(f"    Hunyuan Pass Rate: {summary['hunyuan_pass_rate']*100:.1f}%")

    return {
        'loader': loader,
        'hunyuan_df': hunyuan_df,
        'gpt_df': gpt_df,
        'gemini_df': gemini_df,
        'detailed_hunyuan': detailed_hunyuan,
    }


def run_statistical_analysis(data):
    """Run all statistical analyses"""
    print("\n" + "="*60)
    print("STEP 2: Statistical Analysis")
    print("="*60)

    analyzer = StatisticalAnalyzer(
        data['hunyuan_df'],
        data['gpt_df'],
        data['gemini_df']
    )

    # Available metrics
    metrics = [m for m in NUMERIC_METRICS if m in data['hunyuan_df'].columns]
    print(f"  Analyzing {len(metrics)} metrics: {metrics}")

    # Compute all statistics
    stats = analyzer.compute_all_statistics(metrics)

    print(f"\n  Descriptive statistics computed for {len(stats['descriptive_hunyuan'])} metrics")
    print(f"  Confidence intervals computed")
    print(f"  Normality tests completed")
    print(f"  Model comparisons completed")

    # Pass rates
    pass_rates = stats['pass_fail_proportions']
    print(f"\n  Pass Rates:")
    for _, row in pass_rates.iterrows():
        print(f"    {row['model']}: {row['pass_rate']*100:.1f}% "
              f"(CI: [{row['ci_lower']*100:.1f}%, {row['ci_upper']*100:.1f}%])")

    # Export tables
    stats['descriptive_hunyuan'].to_csv(
        os.path.join(TABLES_DIR, 'descriptive_stats_hunyuan.csv'), index=False)
    stats['confidence_intervals_hunyuan'].to_csv(
        os.path.join(TABLES_DIR, 'confidence_intervals.csv'), index=False)
    stats['normality_tests'].to_csv(
        os.path.join(TABLES_DIR, 'normality_tests.csv'), index=False)
    stats['model_comparison'].to_csv(
        os.path.join(TABLES_DIR, 'model_comparison.csv'), index=False)
    stats['pass_fail_proportions'].to_csv(
        os.path.join(TABLES_DIR, 'pass_rates.csv'), index=False)

    # Add backward-compatible keys for visualization
    stats['confidence_intervals'] = stats['confidence_intervals_hunyuan']

    print(f"  Tables exported to {TABLES_DIR}/")

    # Add correlation matrices
    corr_matrix, pvalue_matrix = analyzer.compute_correlation_with_pvalues(
        data['hunyuan_df'], metrics)
    stats['correlation_matrix'] = corr_matrix
    stats['correlation_pvalues'] = pvalue_matrix

    corr_matrix.to_csv(os.path.join(TABLES_DIR, 'correlation_matrix.csv'))

    return stats, metrics


def run_domain_analysis(data):
    """Run domain breakdown analyses"""
    print("\n" + "="*60)
    print("STEP 3: Domain Analysis")
    print("="*60)

    analyzer = DomainAnalyzer(data['hunyuan_df'])
    domain_results = analyzer.compute_all_domain_analysis()

    print(f"  By Taxonomy L1: {len(domain_results['by_taxonomy_l1'])} categories")
    print(f"  By Language: {len(domain_results['by_language'])} languages")
    print(f"  By Prompt Type: {len(domain_results['by_prompt_type'])} types")
    print(f"  By Turn Type: {len(domain_results['by_turn_type'])} types")
    print(f"  Failure Types: {len(domain_results['failure_summary'])} categories")

    # Export tables
    for name, df in domain_results.items():
        if isinstance(df, type(None)) or (hasattr(df, 'empty') and df.empty):
            continue
        try:
            df.to_csv(os.path.join(TABLES_DIR, f'{name}.csv'), index=True)
        except Exception as e:
            print(f"    Warning: Could not export {name}: {e}")

    print(f"  Domain tables exported to {TABLES_DIR}/")

    return domain_results


def extract_examples(data):
    """Extract concrete code examples"""
    print("\n" + "="*60)
    print("STEP 4: Example Extraction")
    print("="*60)

    extractor = ExampleExtractor(data['detailed_hunyuan'])
    examples = extractor.extract_all_examples()

    print(f"  Failing examples by type: {len(examples['failing_by_type'])} failure types")
    print(f"  Reasoning gap examples: {len(examples['reasoning_gaps'])}")
    print(f"  Hallucination examples: {len(examples['hallucinations'])}")
    print(f"  Pass/fail pairs: {len(examples['pass_fail_pairs'])}")
    print(f"  Low accuracy examples: {len(examples['low_accuracy_examples'])}")
    print(f"  Best examples: {len(examples['best_examples'])}")

    return examples


def run_multimodel_domain_analysis(data):
    """Run multi-model domain breakdown analyses"""
    print("\n" + "="*60)
    print("STEP 3.5: Multi-Model Domain Analysis")
    print("="*60)

    analyzer = MultiModelDomainAnalyzer(
        data['hunyuan_df'],
        data['gpt_df'],
        data['gemini_df']
    )
    multimodel_results = analyzer.compute_all_multimodel_analysis()

    print(f"  By Language (all models): {len(multimodel_results['by_language_all_models'])} languages")
    print(f"  By Taxonomy L1 (all models): {len(multimodel_results['by_taxonomy_l1_all_models'])} categories")
    print(f"  By Prompt Type (all models): {len(multimodel_results['by_prompt_type_all_models'])} types")
    print(f"  By Turn Type (all models): {len(multimodel_results['by_turn_type_all_models'])} types")
    print(f"  Failure Summary (all models): {len(multimodel_results['failure_summary_all_models'])} failure types")

    # Export multi-model tables
    for name, df in multimodel_results.items():
        if isinstance(df, type(None)) or (hasattr(df, 'empty') and df.empty):
            continue
        try:
            df.to_csv(os.path.join(TABLES_DIR, f'{name}.csv'), index=True)
        except Exception as e:
            print(f"    Warning: Could not export {name}: {e}")

    print(f"  Multi-model tables exported to {TABLES_DIR}/")

    return multimodel_results


def generate_visualizations(data, stats, domain_results, metrics, multimodel_results=None):
    """Generate all visualizations"""
    print("\n" + "="*60)
    print("STEP 5: Visualization Generation")
    print("="*60)

    visualizer = Visualizer(FIGURES_DIR)

    figures = {}

    # Metric distributions
    print("  Generating metric distributions...")
    figures['metric_distributions'] = visualizer.plot_metric_distributions(
        data['hunyuan_df'], metrics)

    # Model comparison boxplots
    print("  Generating model comparison boxplots...")
    model_dfs = {
        HUNYUAN_MODEL: data['hunyuan_df'],
        GPT_MODEL: data['gpt_df'],
        GEMINI_MODEL: data['gemini_df'],
    }
    figures['metric_boxplots'] = visualizer.plot_metric_boxplots(model_dfs, metrics)

    # Correlation heatmap
    print("  Generating correlation heatmap...")
    figures['correlation_heatmap'] = visualizer.plot_correlation_heatmap(
        stats['correlation_matrix'], stats.get('correlation_pvalues'))

    # Confidence intervals
    print("  Generating confidence interval plot...")
    figures['confidence_intervals'] = visualizer.plot_confidence_intervals(
        stats['confidence_intervals'])

    # Pass rates
    print("  Generating pass rate chart...")
    figures['pass_rates'] = visualizer.plot_pass_rates(stats['pass_fail_proportions'])

    # Effect sizes
    print("  Generating effect size chart...")
    figures['effect_sizes'] = visualizer.plot_effect_sizes(stats['model_comparison'])

    # Domain breakdown
    print("  Generating domain breakdown chart...")
    if not domain_results['by_taxonomy_l1'].empty:
        figures['domain_breakdown'] = visualizer.plot_domain_breakdown(
            domain_results['by_taxonomy_l1'], 'category')

    # Language comparison
    print("  Generating language comparison chart...")
    if not domain_results['by_language'].empty:
        figures['language_comparison'] = visualizer.plot_language_comparison(
            domain_results['by_language'])

    # Failure taxonomy
    print("  Generating failure taxonomy chart...")
    if not domain_results['failure_summary'].empty:
        figures['failure_taxonomy'] = visualizer.plot_failure_taxonomy(
            domain_results['failure_summary'])

    # Prompt type comparison
    print("  Generating prompt type comparison...")
    if not domain_results['by_prompt_type'].empty:
        figures['prompt_type_comparison'] = visualizer.plot_prompt_type_comparison(
            domain_results['by_prompt_type'])

    # Multi-model comparison visualizations
    if multimodel_results:
        print("  Generating multi-model comparison visualizations...")

        # Multi-model metric comparison
        unified_desc = stats.get('unified_descriptive', None)
        if unified_desc is not None and not unified_desc.empty:
            figures['multimodel_metrics'] = visualizer.plot_multimodel_metric_comparison(
                unified_desc, filename="multimodel_metrics.png")

        # Multi-model confidence intervals
        unified_ci = stats.get('unified_confidence_intervals', None)
        if unified_ci is not None and not unified_ci.empty:
            figures['multimodel_ci'] = visualizer.plot_multimodel_ci_comparison(
                unified_ci, filename="multimodel_confidence_intervals.png")

        # Multi-model language comparison
        lang_all = multimodel_results.get('by_language_all_models', None)
        if lang_all is not None and not lang_all.empty:
            figures['multimodel_language'] = visualizer.plot_multimodel_language_comparison(
                lang_all, filename="multimodel_language.png")

        # Pass rate heatmaps
        pass_rate_lang = multimodel_results.get('pass_rate_by_language', None)
        if pass_rate_lang is not None and not pass_rate_lang.empty:
            figures['pass_rate_language_heatmap'] = visualizer.plot_multimodel_heatmap(
                pass_rate_lang, title="Pass Rate by Language",
                value_label="Pass Rate", filename="pass_rate_language_heatmap.png")

        pass_rate_tax = multimodel_results.get('pass_rate_by_taxonomy', None)
        if pass_rate_tax is not None and not pass_rate_tax.empty:
            figures['pass_rate_taxonomy_heatmap'] = visualizer.plot_multimodel_heatmap(
                pass_rate_tax, title="Pass Rate by Task Category",
                value_label="Pass Rate", filename="pass_rate_taxonomy_heatmap.png")

        # Multi-model failure comparison
        failure_all = multimodel_results.get('failure_summary_all_models', None)
        if failure_all is not None and not failure_all.empty:
            figures['multimodel_failures'] = visualizer.plot_multimodel_failure_comparison(
                failure_all, filename="multimodel_failures.png")

    print(f"\n  Generated {len(figures)} figures in {FIGURES_DIR}/")

    return figures


def generate_report(stats, domain_results, examples, figures, multimodel_results=None):
    """Generate the final markdown report"""
    print("\n" + "="*60)
    print("STEP 6: Report Generation")
    print("="*60)

    report = ReportGenerator()
    report.generate_full_report(stats, domain_results, examples, figures, multimodel_results)

    print(f"  Report generated successfully!")
    return report.output_path


def main():
    """Main execution function"""
    start_time = datetime.now()

    print("\n" + "="*60)
    print("CODEBENCH++ MODEL EVALUATION ANALYSIS")
    print("Hunyuan 2.0 vs GPT-5.1 vs Gemini-3-Pro")
    print("="*60)
    print(f"Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    # Setup
    setup_directories()

    # Load data
    data = load_data()

    # Statistical analysis
    stats, metrics = run_statistical_analysis(data)

    # Domain analysis (single model - Hunyuan)
    domain_results = run_domain_analysis(data)

    # Multi-model domain analysis
    multimodel_results = run_multimodel_domain_analysis(data)

    # Example extraction
    examples = extract_examples(data)

    # Visualizations (including multi-model)
    figures = generate_visualizations(data, stats, domain_results, metrics, multimodel_results)

    # Report generation (with multi-model comparison)
    report_path = generate_report(stats, domain_results, examples, figures, multimodel_results)

    # Export additional multi-model tables
    print("\n  Exporting additional multi-model tables...")
    stats['unified_descriptive'].to_csv(os.path.join(TABLES_DIR, 'unified_descriptive_stats.csv'), index=False)
    stats['unified_confidence_intervals'].to_csv(os.path.join(TABLES_DIR, 'unified_confidence_intervals.csv'), index=False)
    stats['pairwise_comparisons'].to_csv(os.path.join(TABLES_DIR, 'pairwise_comparisons.csv'), index=False)
    stats['descriptive_gpt'].to_csv(os.path.join(TABLES_DIR, 'descriptive_stats_gpt.csv'), index=False)
    stats['descriptive_gemini'].to_csv(os.path.join(TABLES_DIR, 'descriptive_stats_gemini.csv'), index=False)
    stats['confidence_intervals_gpt'].to_csv(os.path.join(TABLES_DIR, 'confidence_intervals_gpt.csv'), index=False)
    stats['confidence_intervals_gemini'].to_csv(os.path.join(TABLES_DIR, 'confidence_intervals_gemini.csv'), index=False)

    # Summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print(f"Duration: {duration:.1f} seconds")
    print(f"\nOutputs:")
    print(f"  Report: {report_path}")
    print(f"  Figures: {FIGURES_DIR}/")
    print(f"  Tables: {TABLES_DIR}/")
    print("\nDone!")

    return {
        'stats': stats,
        'domain_results': domain_results,
        'multimodel_results': multimodel_results,
        'examples': examples,
        'figures': figures,
        'report_path': report_path,
    }


if __name__ == "__main__":
    results = main()
