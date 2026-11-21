#!/usr/bin/env python3
"""Educational ML-guided decompilation prototype (restricted C function grammar).

Trains a TF-IDF / logistic-regression classifier on x86-64 assembly emitted from
short two-int C functions. Predicts a known expression family and renders a
C function, then validates on a test suite. It is NOT a general decompiler.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "results" / "dataset.jsonl"
MODEL = ROOT / "results" / "classifier.joblib"
METRICS = ROOT / "results" / "metrics.json"

# Each class maps to the exact C expression reconstructed by the baseline.
# Calls to C are made only on small integers in evaluation (avoids signed overflow).
EXPRESSIONS = {
    "add": "a + b",
    "subtract": "a - b",
    "multiply": "a * b",
    "bit_and": "a & b",
    "bit_or": "a | b",
    "bit_xor": "a ^ b",
    "maximum": "a > b ? a : b",
    "minimum": "a < b ? a : b",
    "square": "a * a",
    "abs_diff": "a > b ? a - b : b - a",
    "nonnegative": "a > 0 ? a : 0",
    "conditional_add": "b > 0 ? a + b : a",
}

VARIANTS = [
    "return ({expr});",
    "int tmp = ({expr}); return tmp;",
    "const int result = ({expr}); return result;",
    "int value; value = ({expr}); return value;",
    "return (({expr}));",
    "int result = 0; result = ({expr}); return result;",
    "int x = a; int y = b; return ({expr_xy});",
    "int x = a; int y = b; int z = ({expr_xy}); return z;",
    "int result = ({expr}); result += 0; return result;",
    "int result = ({expr}); return (int)result;",
    "{{ int value = ({expr}); return value; }}",
    "int result = ({expr}); if (0) result = 99; return result;",
    "int t = ({expr}); return t + 0;",
    "int t = ({expr}); return t - 0;",
    "int t = ({expr}); return 0 + t;",
    "const int t = ({expr}); return (t);",
]


def need_tools():
    for executable in ("gcc", "objdump"):
        if not shutil.which(executable):
            raise RuntimeError(f"{executable} not found on PATH. Install GCC and binutils (MSYS2 on Windows).")


def command(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(args, check=True, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, **kwargs)


def make_source(label: str, variant: int, name: str) -> str:
    expr = EXPRESSIONS[label]
    body = VARIANTS[variant % len(VARIANTS)].format(expr=expr,
        expr_xy=re.sub(r"\ba\b", "x", re.sub(r"\bb\b", "y", expr)))
    return f"int {name}(int a, int b) {{ {body} }}\n"


def compile_object(source: str, outfile: Path, opt: str = "O0"):
    command(["gcc", "-x", "c", f"-{opt}", "-fno-inline", "-fno-stack-protector",
             "-fno-asynchronous-unwind-tables", "-c", "-o", str(outfile), "-"],
            input=source)


def assembly_from_object(object_path: Path, function: str) -> str:
    output = command(["objdump", "-d", "--no-show-raw-insn", "-M", "intel", str(object_path)]).stdout
    header = re.compile(r"^\s*[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
    inst = re.compile(r"^\s*[0-9a-fA-F]+:\s*(.*?)\s*$")
    found = False
    instructions = []
    for line in output.splitlines():
        match = header.match(line)
        if match:
            if found:
                break
            found = match.group(1) == function
            continue
        if found:
            match = inst.match(line)
            if match and match.group(1):
                instructions.append(match.group(1).strip())
    if not found or not instructions:
        raise ValueError(f"Could not find disassembly for {function!r} in {object_path}")
    return "\n".join(instructions)


def normalized(assembly: str) -> str:
    """Strip symbol-dependent numeric addresses; preserve meaningful instructions."""
    text = assembly.lower()
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\b0x[0-9a-f]+\b", "IMM", text)
    text = re.sub(r"\b[0-9a-f]{5,}\b", "ADDR", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def produce_dataset(path: Path, variants: int = 16, optimizations=("O0", "O1", "O2")) -> int:
    need_tools()
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory() as scratch, path.open("w", encoding="utf-8") as out:
        obj = Path(scratch) / "sample.o"
        for label in EXPRESSIONS:
            for variant in range(variants):
                # Names contain no label, preventing accidental direct label leakage.
                name = f"f_{variant:03d}"
                source = make_source(label, variant, name)
                for opt in optimizations:
                    compile_object(source, obj, opt)
                    asm = assembly_from_object(obj, name)
                    out.write(json.dumps({"label": label, "variant": variant, "opt": opt,
                                          "source": source, "assembly": asm}) + "\n")
                    count += 1
    return count


def load_dataset(path: Path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def train_model(dataset_path: Path, model_path: Path, metrics_path: Path):
    rows = load_dataset(dataset_path)
    if len(rows) < 20:
        raise ValueError("Dataset too small; run generate with at least 8 variants")
    # Entire variants (all optimization levels) stay together across splits.
    # The O2-only diagnostic additionally shows performance on unseen opt flags.
    n_variants = max(r["variant"] for r in rows) + 1
    split = max(1, (n_variants * 3) // 4)
    train_rows = [r for r in rows if r["variant"] < split and r["opt"] != "O2"]
    test_rows = [r for r in rows if r["variant"] >= split]
    cross_opt_rows = [r for r in rows if r["opt"] == "O2"]
    if not train_rows or not test_rows:
        raise ValueError("No rows for train/test split")
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    model.fit([normalized(r["assembly"]) for r in train_rows], [r["label"] for r in train_rows])

    def assess(split_rows):
        y = [r["label"] for r in split_rows]
        yhat = list(model.predict([normalized(r["assembly"]) for r in split_rows]))
        return {"samples": len(y), "accuracy": round(accuracy_score(y, yhat), 4),
                "correct": sum(a == b for a, b in zip(y, yhat)),
                "per_class": classification_report(y, yhat, output_dict=True, zero_division=0)}

    metrics = {"model": "TF-IDF char 2-5 grams + logistic regression",
               "classes": len(EXPRESSIONS), "total_samples": len(rows),
               "train_samples": len(train_rows), "split_rule": "variants < 75%, O0/O1 only",
               "test": assess(test_rows), "cross_optimization_O2": assess(cross_opt_rows),
               "note": "Classes are fixed function templates, NOT arbitrary C decompilation; shared syntax/semantics limit generalization."}
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def predict(model_path: Path, asm: str):
    model = joblib.load(model_path)
    probs = model.predict_proba([normalized(asm)])[0]
    classes = model.named_steps["clf"].classes_
    best = int(probs.argmax())
    return str(classes[best]), float(probs[best])


def recovered_c(label: str, name: str = "recovered") -> str:
    if label not in EXPRESSIONS:
        raise ValueError(f"Unknown template class: {label}")
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", name):
        raise ValueError("Function name must be a C identifier")
    return f"int {name}(int a, int b) {{\n    return {EXPRESSIONS[label]};\n}}\n"


def semantic_test(original_source: str, predicted_source: str, original_name: str, seed=44):
    """Compile both candidates and compare behavior on deterministic small inputs."""
    need_tools()
    rng = random.Random(seed)
    inputs = [(rng.randint(-20, 20), rng.randint(-20, 20)) for _ in range(100)]
    # Some boundary-like values, still safe for 32-bit int operations.
    inputs += [(0, 0), (1, 1), (-1, 1), (20, -20), (-20, 20), (0, 8), (8, 0)]
    with tempfile.TemporaryDirectory() as scratch:
        src = Path(scratch) / "test.c"
        dll = Path(scratch) / ("test.dll" if os.name == "nt" else "test.so")
        src.write_text(original_source + "\n" + predicted_source, encoding="utf-8")
        command(["gcc", "-shared", "-fPIC", "-O1", str(src), "-o", str(dll)])
        lib = ctypes.CDLL(str(dll))
        a = getattr(lib, original_name)
        b = getattr(lib, "recovered")
        a.argtypes = b.argtypes = [ctypes.c_int, ctypes.c_int]
        a.restype = b.restype = ctypes.c_int
        failures = []
        for x, y in inputs:
            v1, v2 = a(x, y), b(x, y)
            if v1 != v2:
                failures.append({"inputs": [x, y], "expected": v1, "actual": v2})
        return len(inputs), failures


def demo(model_path: Path, label="maximum", variant=8, opt="O1", out_dir=ROOT / "results"):
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "mystery_fn"
    original = make_source(label, variant, name)
    with tempfile.TemporaryDirectory() as scratch:
        obj = Path(scratch) / "demo.o"
        compile_object(original, obj, opt)
        asm = assembly_from_object(obj, name)
    predicted, score = predict(model_path, asm)
    candidate = recovered_c(predicted)
    count, errors = semantic_test(original, candidate, name)
    (out_dir / "demo_input.c").write_text(original, encoding="utf-8")
    (out_dir / "demo_assembly.txt").write_text(asm + "\n", encoding="utf-8")
    (out_dir / "demo_recovered.c").write_text(candidate, encoding="utf-8")
    result = {"demo_label": label, "predicted_label": predicted,
              "model_top_class_score": round(score, 4), "optimization": opt,
              "tests": count, "passed": count - len(errors), "failures": errors[:5],
              "note": "Model score is uncalibrated and is NOT a correctness guarantee."}
    (out_dir / "demo_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result



def benchmark(model_path: Path = MODEL, dataset_path: Path = DATASET, metrics_path: Path = METRICS):
    """Reproducible behavioral benchmark on held-out variants and an out-of-scope probe."""
    rows = load_dataset(dataset_path)
    split = (max(row["variant"] for row in rows) + 1) * 3 // 4
    heldout = [r for r in rows if r["variant"] >= split]
    model = joblib.load(model_path)
    passed = total = 0
    function_failures = []
    for row in heldout:
        label = model.predict([normalized(row["assembly"])])[0]
        function_name = f"f_{row['variant']:03d}"
        n, errors = semantic_test(row["source"], recovered_c(label), function_name)
        passed += n - len(errors)
        total += n
        if errors:
            function_failures.append({"expected": row["label"], "predicted": label,
                                      "opt": row["opt"], "error_example": errors[0]})

    unknown = "int strange(int a,int b){ return a + b + 5; }\n"
    with tempfile.TemporaryDirectory() as tmp:
        object_path = Path(tmp) / "unknown.o"
        compile_object(unknown, object_path, "O1")
        assembly = assembly_from_object(object_path, "strange")
    guess, score = predict(model_path, assembly)
    n_unknown, errors_unknown = semantic_test(unknown, recovered_c(guess), "strange")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["heldout_behavior"] = {
        "functions_tested": len(heldout), "tests_passed": passed,
        "tests_total": total, "functions_with_failures": len(function_failures),
        "examples_of_failures": function_failures[:5]}
    metrics["out_of_scope_probe"] = {
        "source": "a + b + 5", "predicted_class": guess,
        "model_score": round(score, 4),
        "behavior_passed": n_unknown - len(errors_unknown),
        "behavior_total": n_unknown}
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p_generate = sub.add_parser("generate", help="Compile a C function dataset and extract x86-64 assembly")
    p_generate.add_argument("--variants", type=int, default=16)
    sub.add_parser("train", help="Train baseline model, write held-out metrics")
    sub.add_parser("benchmark", help="Behavioral tests and out-of-scope failure probe")
    p_demo = sub.add_parser("demo", help="Decompile and behavior-test a held-out example")
    p_demo.add_argument("--class-name", choices=list(EXPRESSIONS), default="maximum")
    p_demo.add_argument("--variant", type=int, default=14)
    p_demo.add_argument("--opt", choices=("O0", "O1", "O2"), default="O1")
    p_dec = sub.add_parser("decompile", help="Predict a C function template from an object or binary symbol")
    p_dec.add_argument("--binary", type=Path, required=True)
    p_dec.add_argument("--function", required=True)
    p_dec.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "generate":
            print(f"Generated {produce_dataset(DATASET, args.variants)} examples: {DATASET}")
        elif args.action == "train":
            stats = train_model(DATASET, MODEL, METRICS)
            print(f"Model: {MODEL}")
            print(f"Holdout: {stats['test']['correct']}/{stats['test']['samples']} = {stats['test']['accuracy']:.1%}")
            print(f"O2 diagnostic: {stats['cross_optimization_O2']['accuracy']:.1%}")
        elif args.action == "benchmark":
            results = benchmark()
            print(json.dumps({"heldout_behavior": results["heldout_behavior"],
                              "out_of_scope_probe": results["out_of_scope_probe"]}, indent=2))
        elif args.action == "demo":
            print(json.dumps(demo(MODEL, args.class_name, args.variant, args.opt), indent=2))
        elif args.action == "decompile":
            need_tools()
            asm = assembly_from_object(args.binary, args.function)
            label, score = predict(MODEL, asm)
            code = recovered_c(label)
            print(f"Predicted restricted template: {label} (model score {score:.3f})")
            print(code)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(code, encoding="utf-8")
                print(f"Saved: {args.output}")
    except (OSError, subprocess.CalledProcessError, ValueError, RuntimeError, FileNotFoundError) as ex:
        print(f"ERROR: {ex}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
