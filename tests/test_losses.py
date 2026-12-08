import math

import torch

from telegraph.losses import (aggregate, clipped_surrogate, dpo_loss, gae, grpo_loss,
                              group_advantages, kl_estimate, masked_mean, token_logprobs,
                              value_loss)


def test_token_logprobs_matches_log_softmax():
    logits = torch.randn(2, 5, 11)
    tgt = torch.randint(0, 11, (2, 5))
    ref = torch.log_softmax(logits, -1).gather(-1, tgt[..., None]).squeeze(-1)
    assert torch.allclose(token_logprobs(logits, tgt), ref, atol=1e-6)


def test_group_advantages():
    r = torch.tensor([1.0, 0.0, 0.5, 0.5, 0.2, 0.2, 0.2, 0.2])
    a = group_advantages(r, 4)
    g0 = a[:4]
    assert abs(g0.sum().item()) < 1e-6                     # zero mean inside a group
    assert abs(g0.std(correction=0).item() - 1) < 1e-3     # unit std inside a group
    assert torch.all(a[4:] == 0)                           # identical rewards -> no signal
    raw = group_advantages(r, 4, scale=False)
    assert torch.allclose(raw[:4], torch.tensor([0.5, -0.5, 0.0, 0.0]))


def test_kl_estimators():
    logp = torch.log(torch.tensor([0.5, 0.2]))
    ref = torch.log(torch.tensor([0.25, 0.4]))
    k3 = kl_estimate(logp, ref, "k3")
    assert torch.all(k3 >= 0)
    assert torch.allclose(kl_estimate(logp, logp, "k3"), torch.zeros(2))
    assert torch.allclose(kl_estimate(logp, ref, "k1"), logp - ref)


def test_clipped_surrogate_blocks_large_moves():
    old = torch.zeros(1, 3)
    logp = torch.log(torch.tensor([[1.5, 0.5, 1.1]]))     # ratios 1.5, 0.5, 1.1
    adv = torch.ones(1, 3)
    loss, clipped = clipped_surrogate(logp, old, adv, 0.2)
    assert torch.allclose(loss, -torch.tensor([[1.2, 0.5, 1.1]]))
    assert clipped.tolist() == [[1.0, 0.0, 0.0]]
    # positive advantage + ratio already above 1+eps -> no gradient to go further
    logp.requires_grad_(True)
    l, _ = clipped_surrogate(logp, old, adv, 0.2)
    l.sum().backward()
    assert logp.grad[0, 0] == 0 and logp.grad[0, 2] != 0


def test_grpo_loss_gradient_direction():
    logp = torch.zeros(2, 3, requires_grad=True)
    old = torch.zeros(2, 3)
    adv = torch.tensor([1.0, -1.0])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.float32)
    loss, st = grpo_loss(logp, old, None, adv, mask, 0.2, 0.0)
    loss.backward()
    assert torch.all(logp.grad[0, :2] < 0)   # minimising loss raises logp of good sample
    assert torch.all(logp.grad[1] > 0)       # and lowers the bad one
    assert logp.grad[0, 2] == 0              # padding gets nothing


def test_aggregation_modes():
    x = torch.tensor([[1.0, 1.0, 1.0, 1.0], [3.0, 0.0, 0.0, 0.0]])
    m = torch.tensor([[1.0, 1, 1, 1], [1, 0, 0, 0]])
    assert abs(aggregate(x, m, "token-mean").item() - 7 / 5) < 1e-6
    assert abs(aggregate(x, m, "seq-mean").item() - 2.0) < 1e-6
    assert abs(aggregate(x, m, "constant").item() - 7 / 8) < 1e-6


def test_dpo_loss_at_init_is_log2():
    z = torch.zeros(4)
    loss, st = dpo_loss(z, z, z, z, 0.1)
    assert abs(loss.item() - math.log(2)) < 1e-6 and st["pair_acc"] == 0.0
    better = torch.tensor([1.0, 1.0, 1.0, 1.0])
    loss2, st2 = dpo_loss(better, z, z, z, 0.1)
    assert loss2.item() < math.log(2) and st2["pair_acc"] == 1.0


def test_gae_hand_computed():
    r = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    v = torch.tensor([[0.5, 0.6, 0.7, 9.9]])
    m = torch.tensor([[1.0, 1.0, 1.0, 0.0]])        # last slot is padding
    adv, ret = gae(r, v, m, gamma=1.0, lam=1.0)
    # lam = gamma = 1 -> advantage = return-to-go - V
    assert torch.allclose(adv[0, :3], torch.tensor([0.5, 0.4, 0.3]))
    assert adv[0, 3] == 0
    adv0, _ = gae(r, v, m, gamma=1.0, lam=0.0)      # lam = 0 -> one-step TD error
    assert torch.allclose(adv0[0, :3], torch.tensor([0.1, 0.1, 0.3]))


def test_value_loss_clipping():
    v = torch.tensor([[2.0]])
    old = torch.tensor([[0.0]])
    ret = torch.tensor([[1.0]])
    m = torch.ones(1, 1)
    # unclipped error (2-1)^2 = 1, clipped value 0.2 -> (0.2-1)^2 = 0.64; take the max
    assert abs(value_loss(v, old, ret, m, 0.2).item() - 0.5) < 1e-6
    assert masked_mean(torch.tensor([1.0, 3.0]), torch.tensor([1.0, 0.0])).item() == 1.0
