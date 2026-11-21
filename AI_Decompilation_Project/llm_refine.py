#!/usr/bin/env python3
"""Optional pretrained LLM4Decompile-v2 Ghidra-pseudocode refinement.

This is a separate, heavier extension to the tested lightweight ML baseline.
It requires downloading a ~2.7 GB model and was NOT executed in the provided
CPU-only verification environment. Outputs are untrusted generated source.
"""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-pseudo", type=Path, required=True,
                        help="UTF-8 Ghidra C-like pseudocode for exactly one function")
    parser.add_argument("--output", type=Path, default=Path("results/llm_recovered.c"))
    parser.add_argument("--model-id", default="LLM4Binary/llm4decompile-1.3b-v2")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError as exc:
        raise SystemExit("Install optional packages: pip install -r requirements-llm.txt") from exc
    pseudocode = args.input_pseudo.read_text(encoding="utf-8").strip()
    if not pseudocode:
        parser.error("Input pseudocode is empty")
    prompt = f"# This is the assembly code:\n{pseudocode}\n# What is the source code?\n"
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype="auto", device_map="auto")
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
    decoded = tokenizer.decode(generated[0][inputs["input_ids"].shape[-1]:],
                               skip_special_tokens=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(decoded.strip() + "\n", encoding="utf-8")
    print(f"Saved unverified LLM-generated C: {args.output}")
    print("Manually review output and compile/test before trusting it.")


if __name__ == "__main__":
    main()
