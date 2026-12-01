"""Annotation boundary checks without modifying study judgments or calling models."""
import ast
from pathlib import Path
import unittest
import pandas as pd

import frozen_source


class AnnotationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = frozen_source.ROOT / frozen_source.FROZEN
        ns = {'LABELS': ['card_arrival', 'card_linking'],
              'SCOPE_VALUES': {'clearly_unsupported', 'overlapping_supported', 'ambiguous'},
              'DOMAIN_VALUES': {'banking', 'unrelated', 'uncertain'}}
        for source in frozen_source.cells():
            for node in ast.parse(source).body:
                if isinstance(node, ast.FunctionDef) and node.name == 'judgments_complete':
                    exec(compile(ast.Module(body=[node], type_ignores=[]), str(notebook), 'exec'), ns)
        cls.check = staticmethod(ns['judgments_complete'])

    def row(self, **changes):
        row = dict(scope_status='clearly_unsupported', domain_relation='unrelated',
                   nearest_intent='not_applicable', rationale='Weather request, not a supported banking service.',
                   annotator='Verification fixture', annotated_at='2026-10-06')
        return pd.DataFrame([{**row, **changes}])

    def test_unrelated_unsupported_can_have_no_meaningful_nearest_intent(self):
        self.assertTrue(self.check(self.row()))

    def test_unsupported_banking_and_uncertain_can_have_no_meaningful_nearest(self):
        for domain in ('banking', 'uncertain'):
            self.assertTrue(self.check(self.row(domain_relation=domain)))
            self.assertTrue(self.check(self.row(domain_relation=domain, nearest_intent='card_arrival')))

    def test_overlapping_and_ambiguous_scope_require_a_real_label(self):
        for scope in ('overlapping_supported', 'ambiguous'):
            self.assertFalse(self.check(self.row(scope_status=scope)))
            self.assertTrue(self.check(self.row(scope_status=scope, nearest_intent='card_linking')))

    def test_rationale_and_traceability_are_still_required(self):
        for field in ('rationale', 'annotator', 'annotated_at'):
            self.assertFalse(self.check(self.row(**{field: ''})))

    def test_missing_or_unknown_nearest_is_not_silently_accepted(self):
        for value in ('', 'unknown_label', 'N/A'):
            self.assertFalse(self.check(self.row(nearest_intent=value)))


if __name__ == '__main__':
    unittest.main()
