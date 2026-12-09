"""Unit tests for program parsing, config hygiene, and RAG part retrieval."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from seam.perception import SupportRetriever
from seam.programs import compile_cost_expression, extract_answer_block, strip_debug_traces
from seam.vocabulary import build_vocabulary_bindings

ROOT = Path(__file__).resolve().parents[1]


class TestProgramsAndPerception(unittest.TestCase):
    def test_strip_debug_traces(self):
        src = "def f():\n    import ipdb; ipdb.set_trace()\n    return 1.0\n"
        cleaned = strip_debug_traces(src)
        self.assertNotIn("ipdb", cleaned)

    def test_compile_cost_expression(self):
        reply = "<thinking>align gripper</thinking>\n<answer>\nmove_cost('gripper', 'bowl', [0, 0, 0.1])\n</answer>"
        self.assertEqual(extract_answer_block(reply), "move_cost('gripper', 'bowl', [0, 0, 0.1])")
        clouds = {"gripper": np.array([[0.0, 0.0, 0.1]]), "bowl": np.array([[0.0, 0.0, 0.0]])}
        bindings = build_vocabulary_bindings(lambda n, i=-1: clouds[n], env=SimpleNamespace())
        fn = compile_cost_expression(reply, bindings)
        self.assertAlmostEqual(fn(), 0.0, places=6)

    def test_support_retriever_matching(self):
        retriever = SupportRetriever(
            aliases={
                "bowl": [Path("database/bowl/image1.png")],
                "cup spout": [Path("database/cup spout/image1.png")],
                "cup handle": [Path("database/cup handle/image0.png")],
            }
        )
        res = retriever.retrieve("the spout of the cup")
        self.assertEqual(res.matched_alias, "cup spout")
        self.assertEqual(res.token_overlap, 2)
        self.assertEqual(len(res.image_paths), 1)

    def test_configs_have_no_hardcoded_secrets(self):
        for cfg_path in sorted((ROOT / "configs").glob("*.yaml")):
            text = cfg_path.read_text()
            self.assertNotIn("sk-", text, f"Possible hardcoded API key in {cfg_path}")
            parsed = yaml.safe_load(text)
            self.assertEqual(len(parsed["solver"]["rot_bounds"]), 3)


if __name__ == "__main__":
    unittest.main()
