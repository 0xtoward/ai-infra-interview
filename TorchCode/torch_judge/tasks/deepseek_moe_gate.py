"""DeepSeek-MoE Gating (sigmoid + aux-loss-free bias + group-limited top-k) task."""

TASK = {
    "title": "DeepSeek-MoE Gating",
    "difficulty": "Hard",
    "group": "⭐ DeepSeek-V4",
    "function_name": "deepseek_moe_gate",
    "hint": (
        "scores = sigmoid(hidden @ gate_weight). For SELECTION use choice = scores + "
        "e_score_bias (aux-loss-free balancing). Group-limited: view experts as "
        "(N, n_group, E/n_group), group_score = top2-per-group summed, pick topk_group "
        "groups, mask the rest to -inf, then top_k experts. CRUCIAL: the returned weights "
        "come from the RAW scores (gather sigmoid scores at the chosen ids), NOT from the "
        "bias-adjusted choice. Normalize weights to sum 1, then * routed_scaling_factor. "
        "Return (topk_ids [N,top_k], topk_weights [N,top_k]). V4 uses sqrt(softplus) "
        "instead of sigmoid and skips grouping — same idea."
    ),
    "tests": [
        {
            "name": "Output shapes",
            "code": """
import torch
torch.manual_seed(0)
N, d, E = 6, 16, 8
hidden = torch.randn(N, d)
gw = torch.randn(d, E)
bias = torch.zeros(E)
ids, w = {fn}(hidden, gw, bias, n_group=4, topk_group=2, top_k=3, routed_scaling_factor=1.0)
assert ids.shape == (N, 3), f'ids shape {ids.shape}'
assert w.shape == (N, 3), f'w shape {w.shape}'
""",
        },
        {
            "name": "Weights use RAW scores, not the bias-adjusted ones",
            "code": """
import torch
# hidden = eye → logits == gw rows, so we control logits directly
N = E = 4
hidden = torch.eye(N)
gw = torch.tensor([[ -2.0, 1.0, 0.5, -1.0 ]] * N)      # raw logits per token (same here)
bias = torch.tensor([10.0, 0.0, 0.0, 0.0])            # huge bias on expert 0 → forces its selection
ids, w = {fn}(hidden, gw, bias, n_group=1, topk_group=1, top_k=2, routed_scaling_factor=1.0)
scores = torch.sigmoid(gw[0])                          # raw scores
# expert 0 must be selected (bias), but its WEIGHT must be its raw sigmoid (small ~0.12), not ~sigmoid(8)
assert 0 in ids[0].tolist(), 'bias should force expert 0 into the selection'
expected = scores.gather(0, ids[0])
expected = expected / expected.sum()                   # norm
assert torch.allclose(w[0], expected, atol=1e-5), 'weights must come from RAW sigmoid scores (no bias)'
""",
        },
        {
            "name": "Group-limited: chosen experts only from top groups",
            "code": """
import torch
torch.manual_seed(1)
N, E, n_group, topk_group, top_k = 3, 8, 4, 2, 2
hidden = torch.eye(N) if N == E else torch.randn(N, E)
gw = torch.randn(E, E)
bias = torch.zeros(E)
ids, w = {fn}(hidden, gw, bias, n_group=n_group, topk_group=topk_group, top_k=top_k, routed_scaling_factor=1.0)
scores = torch.sigmoid(hidden @ gw)
choice = scores + bias
g = choice.view(N, n_group, E // n_group)
group_score = g.topk(2, dim=-1).values.sum(-1)
top_groups = group_score.topk(topk_group, dim=-1).indices          # (N, topk_group)
for n in range(N):
    allowed = set(top_groups[n].tolist())
    for e in ids[n].tolist():
        assert (e // (E // n_group)) in allowed, 'selected an expert outside the chosen groups'
""",
        },
        {
            "name": "n_group=1 degenerates to plain biased top-k",
            "code": """
import torch
torch.manual_seed(2)
N, E = 4, 6
hidden = torch.randn(N, E)
gw = torch.randn(E, E)
bias = torch.randn(E)
ids, w = {fn}(hidden, gw, bias, n_group=1, topk_group=1, top_k=3, routed_scaling_factor=1.0)
choice = torch.sigmoid(hidden @ gw) + bias
ref_ids = choice.topk(3, dim=-1).indices
for n in range(N):
    assert set(ids[n].tolist()) == set(ref_ids[n].tolist()), 'no grouping → top-k of (scores+bias)'
""",
        },
        {
            "name": "Weights normalized * routed_scaling_factor",
            "code": """
import torch
torch.manual_seed(3)
hidden = torch.randn(5, 8)
gw = torch.randn(8, 8)
bias = torch.zeros(8)
for rsf in (1.0, 2.5):
    _, w = {fn}(hidden, gw, bias, n_group=2, topk_group=2, top_k=4, routed_scaling_factor=rsf)
    assert torch.allclose(w.sum(dim=-1), torch.full((5,), rsf), atol=1e-5), 'sum should equal routed_scaling_factor'
""",
        },
    ],
}
