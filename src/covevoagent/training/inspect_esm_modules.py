#!/usr/bin/env python
import argparse
import sys

import os


from covevoagent.models.model import (  # noqa: E402
    infer_present_suffixes,
    list_attention_related_module_names,
    list_linear_module_names,
    load_mlm_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect ESM module names for LoRA target selection.")
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="facebook/esm2_t33_650M_UR50D",
    )
    parser.add_argument("--max_print", type=int, default=200)
    return parser.parse_args()

def main():
    args = parse_args()
    model = load_mlm_model(args.model_name_or_path)

    linear_names = list_linear_module_names(model)
    attn_names = list_attention_related_module_names(model)

    print(f"Model: {args.model_name_or_path}")
    print(f"Total linear modules: {len(linear_names)}")
    print(f"Total attention-related modules: {len(attn_names)}")

    print("\n[Linear modules]")
    for name in linear_names[: args.max_print]:
        print(name)
    if len(linear_names) > args.max_print:
        print(f"... ({len(linear_names) - args.max_print} more)")

    print("\n[Attention-related modules]")
    for name in attn_names[: args.max_print]:
        print(name)
    if len(attn_names) > args.max_print:
        print(f"... ({len(attn_names) - args.max_print} more)")

    suggested_qkvd = infer_present_suffixes(linear_names, ["query", "key", "value", "dense"])
    suggested_qv = infer_present_suffixes(linear_names, ["query", "value"])

    print("\n[Suggested target_modules]")
    print(f"qkvd: {suggested_qkvd}")
    print(f"qv:   {suggested_qv}")


if __name__ == "__main__":
    main()
