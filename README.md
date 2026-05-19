# ArcticInference (Suffix-Only)

This repository is slimmed down to keep only the suffix decoding module and
its C++ extension.

## Included Components

- Python package: `arctic_inference.suffix_decoding`
- Native extension: `arctic_inference.suffix_decoding._C`
- C++ source: `csrc/suffix_decoding`

## Install (editable)

```bash
pip install -e .
```

## Runtime Dependency

- `numpy`

## Notes

- `torch`, `vllm`, embedding, benchmark, and other unrelated modules are
  intentionally removed from this minimal build.
