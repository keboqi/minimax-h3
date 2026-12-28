"""Exercise the shared hybrid backbone without model checkpoints."""

import pytest
import torch
from h3_app.serve.cache_pools import HybridRecurrentPool, PagedKVPool
from h3_app.serve.models.fish_realtime import _FishQwen35Backbone, _FishQwen35LayerWeights
from h3_app.serve.models.haru import HaruDuplexRunner, _HaruBackboneLayerWeights


def tiny_backbone(runner, weights):
    model = runner.__new__(runner)
    model.device, model.dtype = torch.device("cpu"), torch.float32
    model.num_heads, model.num_kv_heads, model.head_dim = 2, 1, 4
    model.hidden_size = 8
    model.max_seq_len, model.rotary_dim, model.rope_theta = 128, 4, 10000.
    model.lin_key_heads = model.lin_val_heads = 1
    model.lin_head_dim = 4
    model.rms_norm_eps = 1e-6
    model.kv_pool = PagedKVPool(
        num_layers=1, num_kv_heads=1, head_dim=4, max_streams=2, max_context_tokens=128,
        initial_pages=1, device=model.device, dtype=model.dtype,
    )
    model.recurrent_pool = HybridRecurrentPool(
        num_layers=1, max_slots=2, conv_dim=12, conv_kernel=4, num_value_heads=1, value_head_dim=4,
        key_head_dim=4, device=model.device, dtype=model.dtype,
    )
    model._init_attention(2)
    model.final_norm_w = torch.zeros(8)
    model._ffn = lambda layer, x: 0.1 * x
    model.layers = [
        weights(
            0, True, False, 0, -1, torch.zeros(8), torch.zeros(8),
            q_proj_w=torch.randn(16, 8), k_proj_w=torch.randn(4, 8), v_proj_w=torch.randn(4, 8),
            o_proj_w=torch.randn(8, 8), q_norm_w=torch.zeros(4), k_norm_w=torch.zeros(4),
        ),
        weights(
            1, False, False, -1, 0, torch.zeros(8), torch.zeros(8),
            in_qkv_w=torch.randn(12, 8), in_z_w=torch.randn(4, 8), in_b_w=torch.randn(1, 8),
            in_a_w=torch.randn(1, 8), conv1d_w=torch.randn(12, 4), g_decay=-torch.ones(1),
            dt_bias=torch.zeros(1), gdn_norm_w=torch.ones(4), gdn_out_w=torch.randn(8, 4),
        ),
    ]
    return model


@pytest.mark.parametrize("runner, weights", [
    (HaruDuplexRunner, _HaruBackboneLayerWeights),
    (_FishQwen35Backbone, _FishQwen35LayerWeights),
])
def test_chunked_prefill_and_reordered_decode_match_full_prompt(runner, weights):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        model = tiny_backbone(runner, weights)
        prompts = [torch.randn(21, 8), torch.randn(5, 8)]

    expected = []
    for slot, prompt in enumerate(prompts):
        expected.append(model.prefill_slot(slot, prompt))
        model.kv_pool.free_slot(slot)
        model.recurrent_pool.reset_slot(slot)

    for slot, prompt in enumerate(prompts):
        cut = len(prompt) - 3
        first = model.prefill_slot(slot, prompt[:cut])
        tail = model.prefill_slot(slot, prompt[cut:-1], start_pos=cut)
        torch.testing.assert_close(torch.cat([first, tail]), expected[slot][:-1], atol=1e-5, rtol=1e-5)

    result = model.decode_step_batch(
        torch.stack([prompts[1][-1], prompts[0][-1]]),
        slot_ids=torch.tensor([1, 0], dtype=torch.int32),
        positions=torch.tensor([4, 20], dtype=torch.int32),
    )
    torch.testing.assert_close(result, torch.stack([expected[1][-1], expected[0][-1]]), atol=1e-5, rtol=1e-5)
