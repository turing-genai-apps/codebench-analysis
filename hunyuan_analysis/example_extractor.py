"""Code example extraction module for Hunyuan 2.0 evaluation"""

import pandas as pd
import numpy as np
import re
from typing import List, Dict, Optional


class ExampleExtractor:
    """Extract representative code examples from evaluation data"""

    def __init__(self, detailed_df: pd.DataFrame):
        self.df = detailed_df

    def extract_failing_examples_by_type(self, n_per_type: int = 2) -> Dict[str, List[Dict]]:
        """Extract representative failing examples by Failure Taxonomy L1"""
        if 'Failure Taxonomy L1' not in self.df.columns:
            return {}

        failed = self.df[self.df['Pass/Fail'] == 'Fail']
        results = {}

        for failure_type in failed['Failure Taxonomy L1'].dropna().unique():
            type_examples = failed[failed['Failure Taxonomy L1'] == failure_type]
            # Sort by Overall Rating to get worst examples
            if 'Overall Rating' in type_examples.columns:
                type_examples = type_examples.sort_values('Overall Rating', ascending=True)

            examples = []
            for _, row in type_examples.head(n_per_type).iterrows():
                examples.append(self._extract_example_dict(row))

            results[failure_type] = examples

        return results

    def extract_reasoning_gaps(self, n_examples: int = 5) -> List[Dict]:
        """Find examples with high reasoning quality but poor final output alignment"""
        if 'Logical Soundness of Reasoning' not in self.df.columns:
            return []

        df = self.df.copy()

        # High Logical Soundness (>=4) but low Alignment (<=3)
        gaps = df[
            (df['Logical Soundness of Reasoning'] >= 4) &
            (df['Alignment Between CoT and Final Output'] <= 3)
        ].copy()

        if len(gaps) == 0:
            # Relax criteria
            gaps = df[
                (df['Logical Soundness of Reasoning'] >= 3.5) &
                (df['Alignment Between CoT and Final Output'] <= 3.5) &
                (df['Logical Soundness of Reasoning'] > df['Alignment Between CoT and Final Output'])
            ].copy()

        if len(gaps) == 0:
            return []

        # Calculate gap score
        gaps['gap_score'] = gaps['Logical Soundness of Reasoning'] - gaps['Alignment Between CoT and Final Output']
        gaps = gaps.sort_values('gap_score', ascending=False).head(n_examples)

        examples = []
        for _, row in gaps.iterrows():
            example = self._extract_example_dict(row)
            example['logical_soundness'] = row.get('Logical Soundness of Reasoning', np.nan)
            example['alignment'] = row.get('Alignment Between CoT and Final Output', np.nan)
            example['gap_score'] = row.get('gap_score', np.nan)
            example['rationale_logical'] = row.get('Rationale for Logical Soundness of Reasoning', '')
            example['rationale_alignment'] = row.get('Rationale for Alignment Between CoT and Final Output', '')
            examples.append(example)

        return examples

    def extract_hallucination_examples(self, n_examples: int = 5) -> List[Dict]:
        """Extract examples where Hallucinations == 'Yes'"""
        if 'Hallucinations' not in self.df.columns:
            return []

        hallucinations = self.df[self.df['Hallucinations'].str.lower() == 'yes']

        examples = []
        for _, row in hallucinations.head(n_examples).iterrows():
            example = self._extract_example_dict(row)
            example['hallucination_rationale'] = row.get('Rationale for Hallucinations', '')
            examples.append(example)

        return examples

    def extract_passing_vs_failing_pairs(self, category: str = None,
                                          n_pairs: int = 3) -> List[Dict]:
        """Find matching pass/fail examples in same category for comparison"""
        category_col = 'prompt_taxonomy_l1'
        if category_col not in self.df.columns:
            return []

        if category:
            df_filtered = self.df[self.df[category_col] == category]
        else:
            df_filtered = self.df

        passing = df_filtered[df_filtered['Pass/Fail'] == 'Pass']
        failing = df_filtered[df_filtered['Pass/Fail'] == 'Fail']

        pairs = []
        used_pass_ids = set()
        used_fail_ids = set()

        # Try to match by language and taxonomy
        for _, fail_row in failing.iterrows():
            if len(pairs) >= n_pairs:
                break

            fail_id = fail_row.get('evaluation_id', id(fail_row))
            if fail_id in used_fail_ids:
                continue

            # Find matching pass example
            match_criteria = passing[
                (passing['language'] == fail_row.get('language', '')) &
                (passing[category_col] == fail_row.get(category_col, ''))
            ]

            # Exclude already used
            match_criteria = match_criteria[
                ~match_criteria['evaluation_id'].isin(used_pass_ids)
            ] if 'evaluation_id' in match_criteria.columns else match_criteria

            if len(match_criteria) > 0:
                pass_row = match_criteria.iloc[0]
                pass_id = pass_row.get('evaluation_id', id(pass_row))

                pairs.append({
                    'passing_example': self._extract_example_dict(pass_row),
                    'failing_example': self._extract_example_dict(fail_row),
                    'language': fail_row.get('language', ''),
                    'category': fail_row.get(category_col, ''),
                })

                used_pass_ids.add(pass_id)
                used_fail_ids.add(fail_id)

        return pairs

    def extract_low_score_examples(self, metric: str, threshold: int = 2,
                                    n_examples: int = 5) -> List[Dict]:
        """Extract examples with low scores on a specific metric"""
        if metric not in self.df.columns:
            return []

        low_score = self.df[self.df[metric] <= threshold]
        low_score = low_score.sort_values(metric, ascending=True)

        examples = []
        for _, row in low_score.head(n_examples).iterrows():
            example = self._extract_example_dict(row)
            example['target_metric'] = metric
            example['target_score'] = row.get(metric, np.nan)
            example['target_rationale'] = row.get(f'Rationale for {metric}', '')
            examples.append(example)

        return examples

    def extract_best_examples(self, metric: str = 'Overall Rating',
                               n_examples: int = 3) -> List[Dict]:
        """Extract best performing examples for comparison"""
        if metric not in self.df.columns:
            return []

        passing = self.df[self.df['Pass/Fail'] == 'Pass']
        best = passing.sort_values(metric, ascending=False)

        examples = []
        for _, row in best.head(n_examples).iterrows():
            examples.append(self._extract_example_dict(row))

        return examples

    def _extract_example_dict(self, row: pd.Series) -> Dict:
        """Extract a standardized example dictionary from a row"""
        return {
            'evaluation_id': row.get('evaluation_id', 'N/A'),
            'language': row.get('language', 'N/A'),
            'prompt_type': row.get('Prompt Type', 'N/A'),
            'turn': row.get('Turn', 'N/A'),
            'taxonomy_l1': row.get('prompt_taxonomy_l1', 'N/A'),
            'taxonomy_l2': row.get('prompt_taxonomy_l2', 'N/A'),
            'prompt': self._truncate_text(row.get('prompt', ''), 1000),
            'reasoning': self._truncate_text(row.get('reasoning', ''), 2000),
            'response': self._truncate_text(row.get('response', ''), 3000),
            'pass_fail': row.get('Pass/Fail', 'N/A'),
            'overall_rating': row.get('Overall Rating', np.nan),
            'accuracy': row.get('Accuracy', np.nan),
            'code_quality': row.get('Code Quality', np.nan),
            'instruction_following': row.get('Instruction Following', np.nan),
            'failure_taxonomy_l1': row.get('Failure Taxonomy L1', ''),
            'failure_taxonomy_l2': row.get('Failure Taxonomy L2', ''),
            'failure_reason': row.get('Failure Reason', ''),
        }

    def _truncate_text(self, text: str, max_length: int) -> str:
        """Truncate text to maximum length"""
        if pd.isna(text):
            return ''
        text = str(text)
        if len(text) > max_length:
            return text[:max_length] + '... [truncated]'
        return text

    def format_code_snippet(self, response: str, max_lines: int = 50) -> str:
        """Extract and format code blocks from response"""
        if pd.isna(response):
            return ''

        response = str(response)

        # Try to extract code blocks
        code_blocks = re.findall(r'```[\w]*\n(.*?)```', response, re.DOTALL)

        if code_blocks:
            # Return the largest code block
            largest_block = max(code_blocks, key=len)
            lines = largest_block.split('\n')
            if len(lines) > max_lines:
                lines = lines[:max_lines] + ['... [truncated]']
            return '\n'.join(lines)

        # If no code blocks, return the response truncated by lines
        lines = response.split('\n')
        if len(lines) > max_lines:
            lines = lines[:max_lines] + ['... [truncated]']
        return '\n'.join(lines)

    def highlight_issues(self, example: Dict) -> str:
        """Generate markdown highlighting specific issues in an example"""
        sections = []

        # Header
        sections.append(f"### Example: {example.get('evaluation_id', 'N/A')}")
        sections.append(f"**Language:** {example.get('language', 'N/A')} | "
                       f"**Category:** {example.get('taxonomy_l1', 'N/A')} | "
                       f"**Result:** {example.get('pass_fail', 'N/A')}")
        sections.append("")

        # Scores
        scores = []
        for metric in ['overall_rating', 'accuracy', 'code_quality', 'instruction_following']:
            val = example.get(metric)
            if pd.notna(val):
                scores.append(f"{metric.replace('_', ' ').title()}: {val}")
        if scores:
            sections.append("**Scores:** " + " | ".join(scores))
            sections.append("")

        # Failure info
        if example.get('failure_taxonomy_l1'):
            sections.append(f"**Failure Type:** {example.get('failure_taxonomy_l1', '')} "
                          f"- {example.get('failure_taxonomy_l2', '')}")
            if example.get('failure_reason'):
                sections.append(f"**Failure Reason:** {example.get('failure_reason', '')}")
            sections.append("")

        # Prompt
        if example.get('prompt'):
            sections.append("**Prompt:**")
            sections.append(f"```\n{example.get('prompt', '')}\n```")
            sections.append("")

        # Response/Code
        if example.get('response'):
            code = self.format_code_snippet(example.get('response', ''))
            sections.append("**Response:**")
            sections.append(f"```\n{code}\n```")
            sections.append("")

        return '\n'.join(sections)

    def extract_all_examples(self) -> Dict:
        """Extract all example types and return as dictionary"""
        return {
            'failing_by_type': self.extract_failing_examples_by_type(n_per_type=2),
            'reasoning_gaps': self.extract_reasoning_gaps(n_examples=5),
            'hallucinations': self.extract_hallucination_examples(n_examples=5),
            'pass_fail_pairs': self.extract_passing_vs_failing_pairs(n_pairs=3),
            'low_accuracy_examples': self.extract_low_score_examples('Accuracy', threshold=2, n_examples=3),
            'low_instruction_following': self.extract_low_score_examples('Instruction Following', threshold=2, n_examples=3),
            'best_examples': self.extract_best_examples(n_examples=3),
        }
