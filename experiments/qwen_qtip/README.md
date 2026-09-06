# Dense Qwen3 QTIP adapter

This directory adds dense Qwen3 support around the official QTIP layerwise
quantization core.  The implementation was developed against the upstream
QTIP checkout at commit `e90c668` and intentionally keeps that checkout
outside this repository.

Apply the zero-context patch to that upstream checkout before using the matrix
runner:

```bash
git apply --unidiff-zero /path/to/GSQ/experiments/qwen_qtip/patches/qtip_qwen3_compat.patch
```

Set `PHYSICAL_GPU` and the selected model-path variables (`QWEN3_4B_MODEL`,
`QWEN3_8B_MODEL`, `QWEN3_14B_MODEL`, `QWEN3_32B_MODEL`) in the environment.
Set `CALIBRATION_TOKENIZER` when Qwen3-4B is not among the selected models;
`QTIP_PYTHON`, `QTIP_REPO`, and output paths also remain configurable.  The
runner deliberately contains no host-specific model or interpreter paths.

The patch does two narrowly scoped things:

1. adds a scaled orthogonal DCT-II fallback for Qwen3 MLP dimensions whose odd
   factor has no supported Hadamard matrix; and
2. requires the `gate` artifact when deciding whether a quantized layer is
   complete enough to resume.

The Qwen3 endpoint uses official QTIP bitshift/codebook, incoherence transform,
trellis LDLQ, and layerwise fine-tuning, but does not include full-model e2e
fine-tuning.  Results must therefore be labelled
`official_layerwise_qtip_without_e2e_finetune`, not as official QTIP headline
checkpoints.  Formal result JSON files record the FP32/TF32 Hessian execution
and the fixed 8192/384 RP1T calibration sizes.

The reusable calibration cache, Hessians, quantized layer artifacts, HF model
weights, and full logs are deliberately excluded from Git.  The compact result
matrix is stored under `experiments/results/`.
