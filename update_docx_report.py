#!/usr/bin/env python3
"""
Script to generate Hunyuan 2.0 DOCX report - Combined version with best elements from both reports.
"""

import os
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(BASE_DIR, "Hunyuan_2.0_Evaluation_Report_Updated.docx")
FIGURES_DIR = os.path.join(BASE_DIR, "output", "figures")


def set_cell_shading(cell, color):
    """Set cell background color"""
    shading = OxmlElement('w:shd')
    shading.set(qn('w:fill'), color)
    cell._tc.get_or_add_tcPr().append(shading)


def add_table(doc, headers, rows):
    """Add a formatted table with headers and rows"""
    table = doc.add_table(rows=1, cols=len(headers))
    try:
        table.style = 'Table Grid'
    except KeyError:
        pass
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    header_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        header_cells[i].text = str(h)
        header_cells[i].paragraphs[0].runs[0].bold = True
        set_cell_shading(header_cells[i], 'D9E2F3')

    for row_data in rows:
        row_cells = table.add_row().cells
        for i, val in enumerate(row_data):
            row_cells[i].text = str(val)

    doc.add_paragraph()
    return table


def add_heading(doc, text, level=1):
    return doc.add_heading(text, level=level)


def add_bullet_list(doc, items):
    for item in items:
        p = doc.add_paragraph()
        p.add_run("• " + item)


def add_paragraph(doc, text, bold=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    if bold:
        run.bold = True
    return p


def add_figure(doc, filename, caption, width=5):
    fig_path = os.path.join(FIGURES_DIR, filename)
    if os.path.exists(fig_path):
        try:
            doc.add_picture(fig_path, width=Inches(width))
            cap = doc.add_paragraph(f"Figure: {caption}")
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        except Exception as e:
            print(f"Could not add {filename}: {e}")


def main():
    print(f"Creating combined report: {OUTPUT_PATH}")
    doc = Document()

    # === Title ===
    doc.add_heading("Hunyuan 2.0 CodeBench++ Evaluation Report", level=0)
    subtitle = doc.add_paragraph()
    run = subtitle.add_run("Performance Analysis and Improvement Roadmap")
    run.italic = True
    run.font.size = Pt(14)

    # Metadata
    meta = doc.add_paragraph()
    meta.add_run("Generated: 2026-01-12\n").italic = True
    meta.add_run("Data Source: CodeBench++ Evaluation Dataset (Dec 16, 2025) | 500 tasks per model\n").italic = True
    meta.add_run("Reference Models: GPT-5.1, Gemini-3-Pro-Preview (for comparison)").italic = True
    doc.add_paragraph()

    # === KEY FINDINGS (from Final report) ===
    add_heading(doc, "Key Findings", level=1)
    add_paragraph(doc, "Critical Insights:", bold=True)
    add_bullet_list(doc, [
        "Logical and semantic errors dominate (~54%) — The primary barrier to correctness, followed by compilation + runtime errors (~30%)",
        "Strong presentation, weak accuracy and instruction following — Code is readable but often incorrect",
        "CoT-to-output disconnect — Good reasoning traces often don't translate to correct answers",
        "Front-end frameworks struggle — High failure rates across Vue, React, Angular, Next.js",
        "Go concurrency issues — Deadlocks common in concurrent code"
    ])

    # === Executive Summary ===
    add_heading(doc, "Executive Summary", level=1)

    add_paragraph(doc,
        "Hunyuan 2.0 achieves a 29.6% pass rate (95% CI: 25.8%-33.7%) on CodeBench++. "
        "For reference, GPT-5.1 achieves 54.4% and Gemini-3-Pro achieves 41.4%. "
        "This report identifies specific areas where Hunyuan 2.0 can improve.")

    add_table(doc,
        ["Metric", "Hunyuan 2.0", "GPT-5.1", "Gemini-3-Pro"],
        [
            ["Overall Pass Rate", "~30%", "~54%", "~41%"],
            ["Overall Rating", "3.08", "3.87", "3.59"],
        ])

    add_heading(doc, "Top Improvement Areas (by gap size)", level=2)
    add_table(doc,
        ["Priority", "Metric", "Hunyuan", "Best Reference", "Gap to Close"],
        [
            ["1", "Accuracy", "3.00", "3.85", "+0.85"],
            ["2", "Code Quality", "3.24", "4.07", "+0.83"],
            ["3", "Instruction Following", "3.20", "4.03", "+0.83"],
        ])

    add_heading(doc, "Strengths to Preserve", level=2)
    add_bullet_list(doc, [
        "Completeness of Reasoning Trace (4.09): On par with reference models",
        "Multi-turn Performance (+8pp): Pass rate improves from 28% to 36%",
        "Presentation Quality (4.19): Key strength — matches GPT-5.1, well-formatted and readable"
    ])

    add_heading(doc, "Root Cause Summary", level=2)
    add_paragraph(doc, "Hunyuan's failures stem from two primary sources:")
    add_bullet_list(doc, [
        "Logical Errors (45.7% of failures): Wrong algorithmic logic (40.9% of all failures)",
        "Compilation Errors (21.3%): Type mismatches, unresolved references, missing imports"
    ])

    # === Performance Gap Analysis ===
    add_heading(doc, "Performance Gap Analysis", level=1)

    add_heading(doc, "Current Position", level=2)
    add_table(doc,
        ["Model", "Pass Rate", "95% CI"],
        [
            ["Hunyuan 2.0", "29.6%", "25.8%-33.7%"],
            ["Gemini-3-Pro", "41.4%", "37.2%-45.8%"],
            ["GPT-5.1", "54.4%", "50.0%-58.7%"],
        ])

    add_figure(doc, "pass_rates.png", "Pass rates with 95% confidence intervals")

    add_heading(doc, "Largest Gaps (Priority Focus Areas)", level=2)
    add_table(doc,
        ["Metric", "Hunyuan", "GPT-5.1", "Gemini", "Gap to Close", "Issue"],
        [
            ["Accuracy", "3.00", "3.85", "3.50", "+0.85", "Core correctness"],
            ["Code Quality", "3.24", "4.07", "3.77", "+0.83", "Less maintainable code"],
            ["Instruction Following", "3.20", "4.03", "3.67", "+0.83", "Misses requirements"],
            ["Overall Rating", "3.08", "3.87", "3.58", "+0.79", "Combined deficits"],
            ["Exception Handling", "3.15", "3.84", "3.53", "+0.69", "Insufficient error handling"],
        ])

    add_heading(doc, "Strengths (No significant gap)", level=2)
    add_paragraph(doc,
        "Hunyuan matches reference models on Completeness of Reasoning Trace (4.09 vs 4.14). "
        "This strength should be preserved.")

    add_figure(doc, "multimodel_confidence_intervals.png", "Confidence intervals across all models", width=6)

    # === Domain-Specific Improvement Opportunities ===
    add_heading(doc, "Domain-Specific Improvement Opportunities", level=1)

    add_heading(doc, "Language-Specific Performance", level=2)
    add_table(doc,
        ["Language", "Hunyuan", "GPT-5.1", "Gemini", "Strategic Priority"],
        [
            ["Python", "22.0%", "47.0%", "38.0%", "CRITICAL (AI/ML use case)"],
            ["Java", "25.0%", "42.0%", "28.0%", "CRITICAL (Enterprise)"],
            ["C++", "27.0%", "40.0%", "38.0%", "Medium"],
            ["JavaScript", "37.0%", "73.0%", "63.0%", "High (Frontend)"],
            ["Go", "37.0%", "70.0%", "40.0%", "Medium"],
        ])

    add_paragraph(doc, "Language-Specific Issues:", bold=True)
    add_bullet_list(doc, [
        "Python: Lowest absolute pass rate (22%). Critical for AI/ML applications.",
        "Java: Low pass rate (25%). Enterprise adoption depends on Java proficiency.",
        "JavaScript: Framework compatibility issues; gaps in up-to-date knowledge of major JS frameworks.",
        "Go: Concurrency prompts are particularly prone to deadlocks; microservices tasks show instruction-following issues."
    ])

    add_figure(doc, "language_priority.png", "Language performance sorted by Hunyuan priority", width=6)

    # === Front-End Framework Performance (from Final report) ===
    add_heading(doc, "Front-End Framework Performance", level=2)
    add_paragraph(doc,
        "Hunyuan 2.0 struggles significantly with front-end frameworks. High failure rates occur across "
        "Vue.js, React.js, Angular.js, and Next.js. Common issues include failing to produce a sound design "
        "and incorrect implementation of framework-specific patterns.")

    add_table(doc,
        ["Framework", "Key Issues"],
        [
            ["Vue.js", "Basic instruction failures common"],
            ["React.js", "Significantly behind GPT-5.1 on accuracy"],
            ["Next.js", "Similar patterns to React with version issues"],
            ["Angular.js", "Most challenging framework for all models"],
        ])

    add_paragraph(doc,
        "Key Observation: All models encounter more difficulties with Angular prompts, likely because "
        "the framework is more complex to learn. For React and Vue specifically, Hunyuan 2.0 performs "
        "significantly lower than GPT-5.1.", bold=True)

    add_heading(doc, "Prompt Type Impact", level=2)
    add_table(doc,
        ["Prompt Type", "Hunyuan", "GPT-5.1", "Gemini"],
        [
            ["Unstructured", "41.3%", "68.0%", "58.7%"],
            ["Structured", "24.6%", "48.6%", "34.0%"],
        ])
    add_paragraph(doc,
        "Hunyuan shows a 16.7pp gap between unstructured and structured prompts, "
        "indicating difficulty with formal specifications.")

    # === Failure Pattern Analysis ===
    add_heading(doc, "Failure Pattern Analysis", level=1)

    add_heading(doc, "Failure Taxonomy", level=2)
    add_table(doc,
        ["Failure Type", "Count", "% of Failures", "Primary Subcategory"],
        [
            ["Logical Errors", "161", "45.7%", "Wrong Algorithmic Logic (89.4%)"],
            ["Compilation Errors", "75", "21.3%", "Unresolved Refs (36%), Type Mismatch (32%)"],
            ["Runtime Errors", "31", "8.8%", "Null/None Reference (54.8%)"],
            ["Semantic Errors", "30", "8.5%", "Misunderstood Constructs (56.7%)"],
            ["Other", "29", "8.2%", "—"],
            ["Security Errors", "14", "4.0%", "Improper Input Validation (100%)"],
            ["Resource Errors", "10", "2.8%", "Deadlock (50%)"],
            ["Syntax Errors", "2", "0.6%", "—"],
        ])

    add_figure(doc, "failure_priority.png", "Failure type distribution", width=5)

    # === Improvement Roadmap ===
    add_heading(doc, "Improvement Roadmap", level=1)
    add_paragraph(doc, "Priorities are ordered by error rate from current evaluation.")

    add_figure(doc, "improvement_roadmap.png", "Improvement priorities by error rate", width=6)

    add_heading(doc, "Priority 1: Reduce Logical Errors (45.7% of failures)", level=2)
    add_paragraph(doc, "Current State: 161 of 352 failures are logical errors. "
                       "Wrong Algorithmic Logic accounts for 89.4% of these.")
    add_paragraph(doc, "Recommended Interventions:", bold=True)
    add_bullet_list(doc, [
        "Train on algorithm implementation with explicit edge case coverage",
        "Emphasize loop invariants and termination conditions",
        "Include boundary condition testing in training examples",
        "Add self-verification: Does this handle empty input? Maximum values? Edge cases?"
    ])
    add_paragraph(doc, "Success Metric: Improve pass rate from ~30% to >50% on the 500-prompt benchmark", bold=True)

    add_heading(doc, "Priority 2: Reduce Compilation Errors (21.3% of failures)", level=2)
    add_paragraph(doc, "Current State: 75 of 352 failures are compilation errors. "
                       "Three subcategories account for 98.7%:")
    add_bullet_list(doc, [
        "Unresolved References (36%)",
        "Type Mismatch (32%)",
        "Missing Header/Import (30.7%)"
    ])
    add_paragraph(doc, "Recommended Interventions:", bold=True)
    add_bullet_list(doc, [
        "Language-specific training on type systems (Go, Java, C++)",
        "Include import/header requirements in training context",
        "Pre-output validation: syntax checking before response finalization"
    ])

    add_heading(doc, "Priority 3: Reduce Runtime Errors (8.8% of failures)", level=2)
    add_paragraph(doc, "Current State: 31 of 352 failures are runtime errors. "
                       "Null/None Reference accounts for 54.8%.")
    add_paragraph(doc, "Recommended Interventions:", bold=True)
    add_bullet_list(doc, [
        "Train on null-safety patterns",
        "Emphasize defensive programming practices",
        "Include null-check validation in code generation"
    ])

    add_heading(doc, "Priority 4: Bridge Reasoning-to-Code Gap", level=2)
    add_paragraph(doc, "Current State: Hunyuan scores 4.09 on Completeness of Reasoning "
                       "but only 3.00 on Accuracy—a 1.09-point gap.")
    add_paragraph(doc, "Recommended Interventions:", bold=True)
    add_bullet_list(doc, [
        "Prepare 3,000 new human-written training tasks, with 1,000 including explicit reasoning traces",
        "Mix outcome-supervised examples (final-answer labels) with process-supervised examples (step-by-step reasoning)",
        "Train on examples with explicit reasoning-to-implementation mapping",
        "Implement output verification: Does this code implement what I described?"
    ])

    add_heading(doc, "Priority 5: Improve Language & Framework Performance", level=2)
    add_table(doc,
        ["Area", "Current", "Target", "Focus"],
        [
            ["Python", "22%", "40%+", "Algorithmic correctness"],
            ["Java", "25%", "35%+", "Type system, OOP patterns"],
            ["Go", "37%", "55%+", "Concurrency patterns (reduce deadlocks)"],
            ["Front-end", "Low", "25% improvement", "Vue, React, Angular, Next.js patterns"],
        ])
    add_paragraph(doc, "Success Metric: Reduce Go failure rate by 30% and front-end failure rate by 25%", bold=True)

    add_heading(doc, "Priority 6: Improve Structured Prompt Handling", level=2)
    add_paragraph(doc, "Current State: 24.6% pass rate on structured prompts vs. 41.3% on unstructured (16.7pp gap).")
    add_paragraph(doc, "Recommended Interventions:", bold=True)
    add_bullet_list(doc, [
        "Train on structured requirement parsing",
        "Emphasize checklist-based verification against specifications"
    ])

    # === Proposed Improvement Pipeline (from Final report) ===
    add_heading(doc, "Proposed Improvement Pipeline", level=2)
    add_table(doc,
        ["Phase", "Action", "Deliverable"],
        [
            ["1", "SFT with Mixed Supervision", "3K training tasks (1K with traces)"],
            ["2", "Automated Verification Loop", "Test harness with per-cycle metrics"],
            ["3", "Domain-Specific Training", "Go concurrency + front-end framework data"],
            ["4", "PRM Development (Long-term)", "Process reward model for self-verification"],
        ])

    add_heading(doc, "Summary", level=2)
    add_table(doc,
        ["Priority", "Issue", "Error Rate", "Target"],
        [
            ["1", "Logical Errors", "45.7% of failures", "Pass rate >50%"],
            ["2", "Compilation Errors", "21.3% of failures", "<15% of failures"],
            ["3", "Runtime Errors", "8.8% of failures", "Reduce null refs"],
            ["4", "Reasoning-Code Gap", "1.09-point gap", "Close gap"],
            ["5", "Language/Framework", "Python 22%, Go 37%", "Python 40%+"],
            ["6", "Structured Prompts", "24.6% vs 41.3%", "Close gap"],
        ])

    # === Conclusion (from Final report) ===
    add_heading(doc, "Conclusion", level=1)
    add_paragraph(doc,
        "Hunyuan 2.0 shows meaningful progress over previous versions but remains behind GPT-5.1 and "
        "Gemini-3-Pro in key metrics. The model's primary strength—presentation quality—provides value "
        "for human-in-the-loop workflows where developers can review and correct generated code.")

    add_paragraph(doc,
        "Improving key dimensions (accuracy, instruction following, code quality) represents the most "
        "actionable improvement opportunity. Process-supervised fine-tuning targeting the CoT-to-output gap, "
        "combined with prioritized focus on low-performing domains, offers the clearest path forward.")

    add_paragraph(doc, "Priority Focus Areas:", bold=True)
    add_bullet_list(doc, [
        "Logical correctness (addressing the 46% logical error rate)",
        "Instruction following (closing the gap vs. GPT-5.1)",
        "CoT-to-output alignment (translating good reasoning to correct answers)",
        "Front-end framework handling and Go concurrency"
    ])

    # Save
    print(f"Saving report: {OUTPUT_PATH}")
    doc.save(OUTPUT_PATH)
    print("Done!")

    return OUTPUT_PATH


if __name__ == "__main__":
    output = main()
    print(f"\nReport saved to: {output}")
