#!/usr/bin/env python3
"""Generate improved Hunyuan-centric visualizations"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TABLES_DIR = os.path.join(BASE_DIR, "output", "tables")
FIGURES_DIR = os.path.join(BASE_DIR, "output", "figures")

# Style
plt.style.use('seaborn-v0_8-whitegrid')
HUNYUAN_COLOR = '#e74c3c'  # Red for Hunyuan (focus)
GPT_COLOR = '#95a5a6'  # Gray for reference
GEMINI_COLOR = '#bdc3c7'  # Light gray for reference


def plot_hunyuan_pass_rate():
    """Pass rate with Hunyuan as focus"""
    pass_rates = pd.read_csv(os.path.join(TABLES_DIR, "pass_rates.csv"))

    fig, ax = plt.subplots(figsize=(10, 6))

    # Reorder: Hunyuan first
    order = ['Hunyuan 2.0', 'Gemini-3-Pro', 'GPT-5.1']
    pass_rates['order'] = pass_rates['model'].apply(lambda x: order.index(x) if x in order else 99)
    pass_rates = pass_rates.sort_values('order')

    colors = [HUNYUAN_COLOR if 'Hunyuan' in m else GPT_COLOR for m in pass_rates['model']]

    x = np.arange(len(pass_rates))
    bars = ax.bar(x, pass_rates['pass_rate'] * 100, color=colors, edgecolor='white', linewidth=2)

    # Error bars
    yerr_lower = (pass_rates['pass_rate'] - pass_rates['ci_lower']) * 100
    yerr_upper = (pass_rates['ci_upper'] - pass_rates['pass_rate']) * 100
    ax.errorbar(x, pass_rates['pass_rate'] * 100, yerr=[yerr_lower, yerr_upper],
                fmt='none', color='black', capsize=5, capthick=2)

    ax.set_ylabel('Pass Rate (%)', fontsize=12)
    ax.set_title('Hunyuan 2.0 Pass Rate vs Reference Models', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(pass_rates['model'], fontsize=11)
    ax.set_ylim(0, 70)

    # Value labels
    for bar, rate in zip(bars, pass_rates['pass_rate']):
        height = bar.get_height()
        ax.annotate(f'{rate*100:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5), textcoords="offset points",
                    ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "pass_rates.png"), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("Generated: pass_rates.png")


def plot_language_by_hunyuan_priority():
    """Language comparison sorted by Hunyuan's pass rate (lowest first = highest priority)"""
    lang_df = pd.read_csv(os.path.join(TABLES_DIR, "by_language_all_models.csv"))

    # Sort by Hunyuan pass rate (ascending - lowest first for priority)
    lang_df = lang_df.sort_values('hunyuan_pass_rate')

    fig, ax = plt.subplots(figsize=(12, 6))

    languages = lang_df['language'].tolist()
    x = np.arange(len(languages))
    width = 0.25

    # Hunyuan bars (highlighted)
    bars_h = ax.bar(x - width, lang_df['hunyuan_pass_rate'] * 100, width,
                    label='Hunyuan 2.0', color=HUNYUAN_COLOR, edgecolor='white', linewidth=1.5)
    # Reference bars (muted)
    ax.bar(x, lang_df['gemini_pass_rate'] * 100, width,
           label='Gemini-3-Pro', color=GEMINI_COLOR, edgecolor='white', linewidth=1)
    ax.bar(x + width, lang_df['gpt_pass_rate'] * 100, width,
           label='GPT-5.1', color=GPT_COLOR, edgecolor='white', linewidth=1)

    ax.set_xlabel('Language (sorted by Hunyuan priority)', fontsize=11)
    ax.set_ylabel('Pass Rate (%)', fontsize=11)
    ax.set_title('Hunyuan 2.0 Language Performance\n(Lowest = Highest Improvement Priority)',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(languages, fontsize=11)
    ax.legend(loc='upper left')
    ax.set_ylim(0, 80)

    # Add Hunyuan value labels
    for bar in bars_h:
        height = bar.get_height()
        ax.annotate(f'{height:.0f}%', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold', color=HUNYUAN_COLOR)

    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "language_priority.png"), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("Generated: language_priority.png")


def plot_failure_priority():
    """Horizontal bar chart showing failure types as improvement priorities"""
    failure_df = pd.read_csv(os.path.join(TABLES_DIR, "failure_summary_all_models.csv"))

    # Filter to Hunyuan data and sort by count
    failure_df = failure_df.sort_values('hunyuan_count', ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))

    # Color gradient based on count (higher = more red)
    max_count = failure_df['hunyuan_count'].max()
    colors = [plt.cm.Reds(0.3 + 0.6 * (c / max_count)) for c in failure_df['hunyuan_count']]

    bars = ax.barh(failure_df['failure_type'], failure_df['hunyuan_count'], color=colors, edgecolor='white')

    ax.set_xlabel('Number of Failures', fontsize=11)
    ax.set_title('Hunyuan 2.0 Failure Distribution\n(Higher = Higher Priority)', fontsize=13, fontweight='bold')

    # Add count and percentage labels
    for bar, pct in zip(bars, failure_df['hunyuan_percentage']):
        width = bar.get_width()
        ax.annotate(f'{int(width)} ({pct:.1f}%)',
                    xy=(width, bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points",
                    ha='left', va='center', fontsize=10, fontweight='bold')

    ax.set_xlim(0, max_count * 1.3)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "failure_priority.png"), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("Generated: failure_priority.png")


def plot_improvement_roadmap():
    """Visual summary of improvement priorities based on error rates"""
    # Data from the analysis
    priorities = [
        ('Logical Errors', 45.7, 161),
        ('Compilation Errors', 21.3, 75),
        ('Runtime Errors', 8.8, 31),
        ('Semantic Errors', 8.5, 30),
        ('Other', 8.2, 29),
        ('Security Errors', 4.0, 14),
        ('Resource Errors', 2.8, 10),
        ('Syntax Errors', 0.6, 2),
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    names = [p[0] for p in priorities]
    percentages = [p[1] for p in priorities]
    counts = [p[2] for p in priorities]

    # Color based on percentage
    colors = [plt.cm.Reds(0.3 + 0.6 * (p / 50)) for p in percentages]

    bars = ax.bar(names, percentages, color=colors, edgecolor='white', linewidth=2)

    ax.set_ylabel('% of Total Failures', fontsize=12)
    ax.set_title('Hunyuan 2.0 Improvement Priorities by Error Rate', fontsize=14, fontweight='bold')
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=10)

    # Add labels
    for bar, pct, cnt in zip(bars, percentages, counts):
        height = bar.get_height()
        ax.annotate(f'{pct:.1f}%\n({cnt})', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylim(0, 55)

    # Add priority annotations
    ax.axhline(y=20, color='orange', linestyle='--', alpha=0.7, linewidth=1.5)
    ax.text(7.5, 21, 'High Priority Threshold', fontsize=9, color='orange', ha='right')

    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "improvement_roadmap.png"), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("Generated: improvement_roadmap.png")


def plot_metric_gaps():
    """Bar chart showing metric gaps to close"""
    # Data from pairwise comparisons
    metrics = [
        ('Accuracy', 3.00, 3.85, 0.85),
        ('Code Quality', 3.24, 4.07, 0.83),
        ('Instruction Following', 3.20, 4.03, 0.83),
        ('Overall Rating', 3.08, 3.87, 0.79),
        ('Exception Handling', 3.15, 3.84, 0.69),
        ('Logical Soundness', 3.68, 4.21, 0.53),
        ('Efficiency', 3.81, 4.31, 0.50),
        ('CoT Alignment', 3.91, 4.37, 0.46),
        ('Presentation', 4.19, 4.54, 0.35),
        ('Reasoning Completeness', 4.09, 4.14, 0.05),
    ]

    fig, ax = plt.subplots(figsize=(14, 7))

    names = [m[0] for m in metrics]
    hunyuan = [m[1] for m in metrics]
    best = [m[2] for m in metrics]
    gaps = [m[3] for m in metrics]

    x = np.arange(len(names))
    width = 0.35

    # Hunyuan bars (red)
    bars_h = ax.bar(x - width/2, hunyuan, width, label='Hunyuan 2.0', color=HUNYUAN_COLOR, edgecolor='white')
    # Best reference bars (gray)
    ax.bar(x + width/2, best, width, label='Best Reference', color=GPT_COLOR, edgecolor='white')

    ax.set_ylabel('Score (1-5)', fontsize=12)
    ax.set_title('Hunyuan 2.0 Metrics vs Best Reference Model', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha='right', fontsize=10)
    ax.legend(loc='lower right')
    ax.set_ylim(0, 5.5)

    # Add gap annotations
    for i, (h, b, g) in enumerate(zip(hunyuan, best, gaps)):
        if g >= 0.3:
            ax.annotate(f'+{g:.2f}', xy=(i, b + 0.1), ha='center', fontsize=9,
                       fontweight='bold', color='darkgreen')

    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "metric_gaps.png"), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("Generated: metric_gaps.png")


def main():
    print("Generating improved Hunyuan-centric visualizations...")
    plot_hunyuan_pass_rate()
    plot_language_by_hunyuan_priority()
    plot_failure_priority()
    plot_improvement_roadmap()
    plot_metric_gaps()
    print("\nDone! New plots saved to output/figures/")


if __name__ == "__main__":
    main()
