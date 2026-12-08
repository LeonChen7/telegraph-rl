import pytest
import torch

from telegraph.generation import GenConfig, generate, left_pad, sample_from_logits
from telegraph.model import (KVCache, ModelConfig, Qwen3ForCausalLM, RMSNorm, apply_rope,
                             build_attention_mask, rope_cos_sin)


def test_rmsnorm_matches_formula():
    n = RMSNorm(8)
    x = torch.randn(2, 3, 8)
    ref = x / torch.sqrt((x ** 2).mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(n(x), ref, atol=1e-6)


def test_rope_is_relative():
    """q_m . k_n depends only on m - n."""
    d = 16
    q, k = torch.randn(1, 1, 1, d), torch.randn(1, 1, 1, d)

    def score(m, n):
        cq, sq = rope_cos_sin(torch.tensor([[m]]), d, 10_000.0, torch.float32)
        ck, sk = rope_cos_sin(torch.tensor([[n]]), d, 10_000.0, torch.float32)
        return (apply_rope(q, cq, sq) * apply_rope(k, ck, sk)).sum()

    assert torch.allclose(score(5, 2), score(13, 10), atol=1e-5)
    assert not torch.allclose(score(5, 2), score(5, 4), atol=1e-3)


def test_attention_mask_never_empty():
    km = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
    m = build_attention_mask(km, 4)
    assert m.shape == (2, 1, 4, 4)
    assert m.any(-1).all()                       # every query sees something
    assert not m[0, 0, 3, 0] and m[0, 0, 3, 2]   # padding hidden, causal past visible
    assert not m[1, 0, 1, 2]                     # no peeking at the future


def test_kv_cache_matches_full_forward(tiny):
    model, _ = tiny
    ids = torch.randint(0, 200, (2, 10))
    full = model(ids).logits
    cache = KVCache(model.config, 2, 10, torch.device("cpu"), torch.float32)
    a = model(ids[:, :6], cache=cache).logits
    steps = [model(ids[:, i:i + 1], cache=cache, attention_mask=torch.ones(2, i + 1)).logits
             for i in range(6, 10)]
    inc = torch.cat([a] + steps, dim=1)
    assert torch.allclose(full, inc, atol=1e-5)


def test_left_padding_does_not_change_logits(tiny):
    model, _ = tiny
    seq = [5, 6, 7, 8]
    ids, mask = left_pad([seq, [1, 2] + seq], 0, "cpu")
    out = model(ids, attention_mask=mask).logits
    alone = model(torch.tensor([seq])).logits
    assert torch.allclose(out[0, -1], alone[0, -1], atol=1e-5)


def test_top_p_keeps_only_the_nucleus():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    g = torch.Generator().manual_seed(0)
    draws = {sample_from_logits(logits, 1.0, 0.8, g).item() for _ in range(200)}
    assert draws == {0, 1}
    assert sample_from_logits(logits, 0.0).item() == 0


def test_generate_stops_and_is_reproducible(tiny):
    model, tok = tiny
    prompts = [tok.encode("hello"), tok.encode("a longer prompt here")]
    gen = GenConfig(max_new_tokens=12, temperature=1.0)
    a = generate(model, prompts, gen, tok.eos_ids, tok.pad_id, torch.Generator().manual_seed(1))
    b = generate(model, prompts, gen, tok.eos_ids, tok.pad_id, torch.Generator().manual_seed(1))
    assert a == b
    for c in a:
        assert 1 <= len(c) <= 12
        assert all(t not in tok.eos_ids for t in c[:-1])


def test_batched_generation_equals_single(tiny):
    model, tok = tiny
    p1, p2 = tok.encode("short"), tok.encode("quite a bit longer prompt")
    gen = GenConfig(max_new_tokens=8, temperature=0.0)
    both = generate(model, [p1, p2], gen, tok.eos_ids, tok.pad_id)
    assert both[0] == generate(model, [p1], gen, tok.eos_ids, tok.pad_id)[0]
    assert both[1] == generate(model, [p2], gen, tok.eos_ids, tok.pad_id)[0]


def test_parity_with_transformers():
    """Our from-scratch Qwen3 loads HF weights and gives the same logits."""
    tr = pytest.importorskip("transformers")
    hf_cfg = tr.Qwen3Config(vocab_size=300, hidden_size=64, intermediate_size=96,
                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=16, max_position_embeddings=128, rope_theta=10_000.0,
                            tie_word_embeddings=True)
    torch.manual_seed(0)
    hf = tr.Qwen3ForCausalLM(hf_cfg).eval()
    ours = Qwen3ForCausalLM(ModelConfig.from_hf(hf_cfg.to_dict())).eval()
    missing, unexpected = ours.load_state_dict(hf.state_dict(), strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}
    ids = torch.randint(0, 300, (2, 12))
    mask = torch.ones_like(ids)
    mask[0, :3] = 0                                  # left padding on row 0
    with torch.no_grad():
        a = hf(input_ids=ids, attention_mask=mask).logits
        b = ours(ids, attention_mask=mask).logits
    assert torch.allclose(a[1], b[1], atol=1e-4)
    assert torch.allclose(a[0, 3:], b[0, 3:], atol=1e-4)
