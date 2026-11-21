# AI-Assisted Decompilation of C Programs

**Applied ML intermediate prototype / runnable code bundle**

This project contains a **tested, limited-scope machine-learning decompilation prototype** and separate optional scripts for a future Ghidra + LLM4Decompile pipeline. It is **not** a finished general-purpose decompiler. The current model classifies assembly from a fixed vocabulary of 12 two-argument integer C functions and reconstructs a C function from the predicted category.

## Files

- `decomp_ai.py`: build dataset, train TF-IDF + logistic regression model, benchmark, demo, and decompile a symbol from an object file.
- `examples/demo.c`: simple demonstration input.
- `results/dataset.jsonl`: 576 generated source/assembly examples (12 classes x 16 variants x 3 GCC optimization levels).
- `results/classifier.joblib`: trained baseline model; **only load joblib files you trust**.
- `results/metrics.json`: reproducible test results.
- `results/demo_input.c`, `demo_assembly.txt`, `demo_recovered.c`, `demo_result.json`: actual demonstration outputs.
- `tests/test_pipeline.py`: five unit tests, including behavior mismatch detection.
- `ghidra_scripts/ExportPseudocode.java` / `ghidra_pipeline.py`: optional Ghidra headless pseudocode export **prepared but not tested**.
- `llm_refine.py`: optional LLM4Decompile-v2 refinement inference **not executed in the verified run**.
- `requirements-llm.txt`: optional heavy model dependencies.

## Requirements

Python 3.10+, GCC, GNU objdump (binutils), `scikit-learn`, `joblib`.

On **Windows 11**, an easy way to obtain GCC and objdump is via MSYS2's UCRT64 environment. In the MSYS2 UCRT64 terminal:

```sh
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-binutils
```

Then confirm `gcc` and `objdump` are on PATH for the Python process you use. If using PowerShell, add `C:\msys64\ucrt64\bin` to your PATH. `python -m pip install -r requirements.txt` installs the Python dependencies.

On Linux, install `gcc` and `binutils` with your package manager.

## Reproduce the verified ML baseline

From this folder, run:

```sh
python -m pip install -r requirements.txt
python decomp_ai.py generate
python decomp_ai.py train
python decomp_ai.py benchmark
python decomp_ai.py demo
python -m unittest discover -s tests -v
```

You can also decompile a selected function symbol in a compiled object or executable:

```sh
gcc -O1 -c examples/demo.c -o demo.o
python decomp_ai.py decompile --binary demo.o --function mystery_fn --output results/from_binary.c
```

**Important:** `decompile` assumes a two-parameter `int f(int,int)` function with behavior within the **12 trained categories**. The generated `recovered` function should not be trusted on unrelated binaries. The model's `predict_proba` is a **relative classification score**, not a safety/correctness confidence estimate.

## Measured results from the packaged run

- Environment: Linux/x86-64, GCC + objdump, Python + scikit-learn.
- **576** compiled examples: **12** fixed behaviors, **16** syntactic variants, **3** optimization levels (`-O0`, `-O1`, `-O2`).
- Training: **288** compiled examples from variants 0–11 at `-O0`/`-O1`.
- Held-out test: **144/144** correct on variants 12–15, across three optimizations. These held-out source variants **share operation templates with training**; 100% does **not** imply success on arbitrary C.
- Unseen optimization diagnostic: `-O2` **192/192** correct, **but** this includes variants from the train side (compiled with unseen optimization).
- Behavioral test: **15,408/15,408** function calls matched on the 144 held-out examples. Each used 107 small, deterministic input pairs.
- Demo of a maximum function: **107/107** behavioral tests passed, reconstructed:

```c
int recovered(int a, int b) {
    return a > b ? a : b;
}
```

- Explicit **out-of-scope failure**: an unseen `a+b+5` function was classified as `add`, yielding **0/107** matching behavioral tests. This shows the baseline does not yet support unknown arithmetic operations.
- Five unit tests passed.

## Optional: Ghidra / LLM4Decompile-v2 (not yet verified)

The original proposal plans to refine **Ghidra-produced pseudocode** with the pretrained `LLM4Binary/llm4decompile-1.3b-v2` model and potentially apply LoRA fine-tuning. The included Ghidra export and optional model inference scripts prepare that next phase; they have **not** been exercised in the verified prototype. The ~1.3B-parameter checkpoint is a large download and normally requires substantially more RAM/VRAM than the baseline.

Example commands after installing Ghidra and its Java requirements:

```sh
python ghidra_pipeline.py --headless /path/to/ghidra/support/analyzeHeadless --binary demo.o --function mystery_fn --output results/ghidra_function.pseudo
python -m pip install -r requirements-llm.txt
python llm_refine.py --input-pseudo results/ghidra_function.pseudo --output results/llm_recovered.c
```

For Windows, use the corresponding `support/analyzeHeadless.bat` path. Manually review any generated C and test it before using it. Neural-model inference and LoRA training are **future tasks**, not current achievements.

## Paper and official resources

- Hanzhuo Tan et al., *LLM4Decompile: Decompiling Binary Code with Large Language Models* (EMNLP 2024): https://aclanthology.org/2024.emnlp-main.203/
- Project repository: https://github.com/albertan017/LLM4Decompile
- Ghidra headless documentation: https://github.com/NationalSecurityAgency/ghidra/blob/master/Ghidra/RuntimeScripts/support/analyzeHeadlessREADME.md

## Academic integrity / reproducibility

This package was assembled and verified for the requested report; review and run it yourself before submission. The report describes only work reproducible from the provided files. Model classification accuracy on synthetic classes is not equivalent to decompilation accuracy on real-world functions.
