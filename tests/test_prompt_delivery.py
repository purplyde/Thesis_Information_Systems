"""Regression checks for templates silently dropping study instructions."""
import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import frozen_source


class PromptDeliveryTests(unittest.TestCase):
    def runtime(self, rendered):
        node = next(node for source in frozen_source.cells()
                    for node in ast.parse(source).body
                    if isinstance(node, ast.ClassDef) and node.name == 'LocalRuntime')
        calls = []
        def post(url, **kwargs):
            calls.append(url)
            payload = {'prompt': rendered} if url.endswith('/apply-template') else {'tokens': [1, 2]}
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)
        namespace = {'requests': SimpleNamespace(post=post)}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'notebook', 'exec'), namespace)
        runtime = namespace['LocalRuntime']({'context_length': 100, 'max_tokens': 10}, 'fixture')
        return runtime, calls

    def test_dropped_system_instruction_stops_before_inference(self):
        runtime, calls = self.runtime('customer query')
        with self.assertRaisesRegex(AssertionError, 'omitted or changed'):
            runtime.rendered_prompt([{'role': 'system', 'content': 'all task definitions'},
                                     {'role': 'user', 'content': 'customer query'}])
        self.assertEqual(len(calls), 1)

    def test_complete_messages_are_token_checked(self):
        runtime, calls = self.runtime('all task definitions\ncustomer query')
        _, tokens = runtime.rendered_prompt([{'role': 'system', 'content': 'all task definitions'},
                                            {'role': 'user', 'content': 'customer query'}])
        self.assertEqual(tokens, 2)
        self.assertEqual(len(calls), 2)


if __name__ == '__main__':
    unittest.main()
