from __future__ import annotations

import copy
from pathlib import Path

import torch
import pytest
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer,
    Qwen3RotaryEmbedding,
)

from experiments.qwen_qtip.qwen3_layer import Qwen3QTIPDecoderLayer
from experiments.qwen_qtip.calibration_data import load_qtip_calibration_cache
from experiments.qwen_qtip.qtip_runtime import (
    import_qtip_runtime,
    install_qwen3_tp_plan_compat,
    install_torch24_dtensor_compat,
)


ROOT = Path(__file__).resolve().parents[1]
QTIP_ROOT = ROOT.parent / "QTIP_official_20260828"


def _tiny_qwen3():
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        attention_dropout=0.0,
    )
    return (
        config,
        Qwen3DecoderLayer(config, layer_idx=0).eval(),
        Qwen3RotaryEmbedding(config).eval(),
    )


def test_qwen3_qtip_decoder_adapter_matches_native_layer() -> None:
    torch.manual_seed(0)
    config, native, rotary = _tiny_qwen3()
    adapted = Qwen3QTIPDecoderLayer(
        copy.deepcopy(native),
        copy.deepcopy(rotary),
    ).eval()
    hidden = torch.randn(2, 17, config.hidden_size)
    position_ids = torch.arange(hidden.shape[1]).unsqueeze(0)
    position_embeddings = rotary(hidden, position_ids)

    with torch.no_grad():
        expected = native(
            hidden,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            use_cache=False,
        )[0]
        observed = adapted(hidden, position_ids=position_ids, use_cache=False)[0]

    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    assert adapted.self_attn is not native.self_attn
    assert adapted.mlp is not native.mlp


def test_qwen3_tp_plan_compat_repairs_transformers_none_sentinel(monkeypatch) -> None:
    import transformers.modeling_utils as modeling_utils

    config, _, _ = _tiny_qwen3()
    config.base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
    }
    monkeypatch.setattr(modeling_utils, "ALL_PARALLEL_STYLES", None)
    install_qwen3_tp_plan_compat(config)
    assert modeling_utils.ALL_PARALLEL_STYLES == {"colwise", "rowwise"}


def test_torch24_dtensor_compat_supports_transformers_save(monkeypatch) -> None:
    import torch.distributed.tensor as public_dtensor
    import transformers.modeling_utils as modeling_utils

    monkeypatch.delattr(public_dtensor, "DTensor", raising=False)
    monkeypatch.delattr(modeling_utils, "DTensor", raising=False)
    install_torch24_dtensor_compat()

    from torch.distributed._tensor import DTensor

    assert public_dtensor.DTensor is DTensor
    assert modeling_utils.DTensor is DTensor


@pytest.mark.parametrize("dimension,expected_factor", [(9728, 19), (17408, 17), (25600, 25)])
def test_qtip_incoherence_transform_supports_qwen3_mlp_dimensions(
    dimension: int,
    expected_factor: int,
) -> None:
    """Qwen3's non-power-of-two MLP widths still need an orthogonal transform."""
    _, utils = import_qtip_runtime(QTIP_ROOT)
    had_factor, factor = utils.get_hadK(dimension)
    assert factor == expected_factor
    assert had_factor.shape == (factor, factor)
    gram = had_factor.float() @ had_factor.float().T
    torch.testing.assert_close(
        gram,
        torch.eye(factor) * factor,
        rtol=1e-5,
        atol=1e-5,
    )

    signal = torch.randn(2, dimension)
    restored = utils.matmul_hadUt(utils.matmul_hadU(signal))
    torch.testing.assert_close(restored, signal, rtol=2e-5, atol=2e-5)


def test_qwen3_qtip_quantizer_uses_official_core_and_all_seven_linears() -> None:
    source = (ROOT / "experiments/qwen_qtip/quantize_finetune_qwen3.py").read_text()
    assert "finetune.quantize_finetune_decoder_layer" in source
    for suffix in ("'q'", "'k'", "'v'", "'o'", "'up'", "'gate'", "'down'"):
        assert suffix in source
    assert "torch.cuda.device_count()" not in source
    assert "Qwen3QTIPDecoderLayer" in source


def test_qwen3_qtip_hessian_defaults_match_upstream_protocol() -> None:
    source = (ROOT / "experiments/qwen_qtip/input_hessian_qwen3.py").read_text()
    assert "default=8192" in source
    assert "default=4096" in source
    assert "--token-cache" in source
    assert "register_input_hessian_hook" in source
    assert "torch.float32" in source
    assert "Qwen3QTIPDecoderLayer" in source


def test_qwen3_qtip_calibration_cache_is_shape_and_identity_gated(tmp_path: Path) -> None:
    path = tmp_path / "cache.pt"
    torch.save(
        {
            "metadata": {
                "format": "qtip-qwen3-calibration-v1",
                "tokenizer_model_type": "qwen3",
                "tokenizer_vocab_size": 128,
                "ctx_size": 16,
                "hessian_devset_size": 8,
                "finetune_devset_size": 4,
            },
            "hessian_tokens": torch.zeros(8, 16, dtype=torch.int32),
            "finetune_tokens": torch.zeros(4, 16, dtype=torch.int32),
        },
        path,
    )
    cache = load_qtip_calibration_cache(
        path,
        model_type="qwen3",
        vocab_size=128,
        ctx_size=16,
        hessian_devset_size=8,
        finetune_devset_size=4,
    )
    assert cache["hessian_tokens"].dtype == torch.int64
    assert cache["finetune_tokens"].shape == (4, 16)

    with pytest.raises(ValueError, match="vocab"):
        load_qtip_calibration_cache(
            path,
            model_type="qwen3",
            vocab_size=129,
            ctx_size=16,
            hessian_devset_size=8,
            finetune_devset_size=4,
        )


def test_qwen3_hfize_loads_dense_base_before_replacing_linears() -> None:
    source = (ROOT / "experiments/qwen_qtip/hfize_qwen3.py").read_text()
    dense_load = source.index("AutoModelForCausalLM.from_pretrained")
    replacement = source.index("replace_qwen3_linears(\n        model")
    assert dense_load < replacement


def test_target_qtip_matrix_is_single_gpu_and_keeps_official_2bit_defaults() -> None:
    source = (ROOT / "experiments/qwen_qtip/run_target_qtip_matrix_local.sh").read_text()
    assert "/data01/" not in source
    assert 'QTIP_PYTHON="${QTIP_PYTHON:-python}"' in source
    assert "Set PHYSICAL_GPU" in source
    assert "CUDA_VISIBLE_DEVICES=\"${PHYSICAL_GPU}\"" in source
    assert "--devset-size 8192" in source
    assert "--ctx-size 4096" in source
    assert "--scale-override 0.9" in source
    assert "--ft-epochs 5" in source
    assert "--td-x 16" in source and "--td-y 16" in source
    assert "--decode-mode quantlut_sym" in source
    assert "--tlut-bits 9" in source
    assert "build_calibration_cache" in source
    assert "--token-cache" in source
    assert "--ppl-seqlen 2048" in source
    for task in (
        "arc_challenge",
        "arc_easy",
        "hellaswag",
        "lambada_openai",
        "piqa",
        "winogrande",
    ):
        assert task in source
