import torch

from telegraph.data import load_demo
from telegraph.lora import (apply_lora, base_only, disable_lora, load_adapter, lora_parameters,
                            merge_and_unload, save_adapter, stack_new_adapter)
from telegraph.model import count_parameters
from telegraph.receiver import LexicalReceiver, ReceiverRequest, closed_book_filter
from telegraph.reward import RewardConfig, TelegramScorer, effective_word_count


def test_lora_starts_as_identity_and_only_adapters_train(tiny):
    model, _ = tiny
    ids = torch.randint(0, 200, (1, 7))
    before = model(ids).logits
    apply_lora(model, 4, 8, targets=["q_proj", "v_proj"])
    assert torch.allclose(before, model(ids).logits)
    trainable = count_parameters(model, trainable_only=True)
    assert trainable == sum(p.numel() for p in lora_parameters(model))
    assert trainable < 0.1 * count_parameters(model)


def test_merge_equals_unmerged(tiny):
    model, _ = tiny
    apply_lora(model, 4, 8, targets=["q_proj", "down_proj"])
    for p in lora_parameters(model):
        torch.nn.init.normal_(p, std=0.05)
    ids = torch.randint(0, 200, (1, 7))
    live = model(ids).logits
    with disable_lora(model):
        assert not torch.allclose(live, model(ids).logits)
    merge_and_unload(model)
    assert torch.allclose(live, model(ids).logits, atol=1e-5)


def test_adapter_roundtrip_and_stacking(tiny, tmp_path):
    model, _ = tiny
    ids = torch.randint(0, 200, (1, 7))
    base_logits = model(ids).logits
    apply_lora(model, 4, 8, targets=["q_proj", "v_proj"])
    for p in lora_parameters(model):
        torch.nn.init.normal_(p, std=0.05)
    sft_logits = model(ids).logits
    save_adapter(model, tmp_path / "a", {"r": 4, "alpha": 8, "targets": ["q_proj", "v_proj"]})

    from telegraph.model import build_model
    fresh, _ = build_model("tiny", torch.device("cpu"), torch.float32, seed=0)
    load_adapter(fresh, tmp_path / "a")
    assert torch.allclose(fresh(ids).logits, sft_logits, atol=1e-6)
    stack_new_adapter(fresh, 2, 4)                     # SFT frozen underneath, fresh on top
    assert torch.allclose(fresh(ids).logits, sft_logits, atol=1e-6)
    with base_only(fresh):                              # the "self" receiver
        assert torch.allclose(fresh(ids).logits, base_logits, atol=1e-6)
    with disable_lora(fresh):                           # the reference = SFT
        assert torch.allclose(fresh(ids).logits, sft_logits, atol=1e-6)


def test_lexical_receiver():
    r = LexicalReceiver()
    out = r.answer([
        ReceiverRequest("Renk built it; Ostervik granite", "who?", ["Tobias Renk"]),
        ReceiverRequest("Dornach-Kell line", "where?", ["the Dornach mine", "Dornach"]),
        ReceiverRequest("nothing useful", "when?", ["1968"]),
    ])
    assert out == ["renk", "Dornach", "unknown"]
    assert r.calls == 3


def test_reward_gate_and_scoring():
    p = load_demo()[0]                       # Varnholm
    scorer = TelegramScorer(LexicalReceiver(), RewardConfig())
    ref = p.meta["reference"]["20"]
    good, over, empty = scorer.score([(ref, 20, p), (p.context, 20, p), ("", 20, p)])
    assert not good.over_budget and good.reward > 0.5 and good.reward == good.mean_f1
    assert over.over_budget and over.reward == 0.0 and over.mean_f1 is None  # receiver not asked
    assert empty.reward == 0.0
    soft = TelegramScorer(LexicalReceiver(), RewardConfig(gate="soft"))
    s = soft.score([(p.context, 20, p)])[0]
    assert s.mean_f1 == 1.0 and s.reward < 0


def test_glue_guard():
    cfg = RewardConfig(glue_guard=True, max_word_chars=16)
    assert effective_word_count("ArmstrongAldrinlandedEagle", cfg) == 5
    assert effective_word_count("Armstrong Aldrin", cfg) == 2
    assert effective_word_count("ArmstrongAldrinlandedEagle", RewardConfig()) == 1


def test_closed_book_filter_keeps_fictional_questions():
    kept, stats = closed_book_filter(load_demo(), LexicalReceiver())
    # with no telegram the lexical receiver knows nothing -> nothing dropped
    assert stats["dropped_questions"] == 0 and len(kept) == 10
