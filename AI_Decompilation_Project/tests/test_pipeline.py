import unittest
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import decomp_ai as p


class TestPrototype(unittest.TestCase):
    def test_templates_are_valid(self):
        for cls in p.EXPRESSIONS:
            self.assertIn("return", p.recovered_c(cls))
            self.assertIn("int recovered", p.recovered_c(cls))

    def test_generation_compilation_and_disassembly(self):
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "fn.o"
            p.compile_object(p.make_source("bit_xor", 6, "mystery"), obj, "O0")
            asm = p.assembly_from_object(obj, "mystery")
            self.assertIn("xor", asm)
            self.assertTrue(len(asm) > 10)

    def test_behavioral_validation(self):
        source = p.make_source("add", 0, "original")
        count, failures = p.semantic_test(source, p.recovered_c("add"), "original")
        self.assertEqual(count, 107)
        self.assertFalse(failures)

    def test_behavioral_validation_detects_errors(self):
        source = p.make_source("add", 0, "original")
        _, failures = p.semantic_test(source, p.recovered_c("subtract"), "original")
        self.assertTrue(failures)

    def test_model_reconstructs_known_example(self):
        cls, _ = p.predict(p.MODEL, "mov eax, edi\nadd eax, esi\nret")
        self.assertIn(cls, p.EXPRESSIONS)


if __name__ == "__main__":
    unittest.main()
