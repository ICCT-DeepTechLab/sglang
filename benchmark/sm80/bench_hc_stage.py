"""HyperConnection stage time: old path (norm, mix, combine) vs new (mix + inject
logits, combine + next norm), on Qwen4-35B-A3B shapes with random weights.

24 sites x 8.4 MB of weights exceed the 40 MB A100 L2, so every stage reads cold
weights, as in the model. Each path runs as one CUDA graph over all sites; the
time printed is per stage. Also checks both paths against an fp32 reference.

    python benchmark/sm80/bench_hc_stage.py
"""

import statistics

import torch
import torch.nn.functional as F

from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

torch.manual_seed(0)
dev = "cuda"
HC, H, LR, SITES = 4, 2048, 256, 24  # 24 sites x 8.4 MB of weights = 5x the 40 MB L2
cfg = HyperConnectionConfig(
    hc_count=HC,
    hidden_size=H,
    params_dtype=torch.bfloat16,
    hc_lowrank=LR,
    hc_per_branch_norm=True,
)
sites = []
for _ in range(SITES):
    g = GatedResidual(cfg).to(dev, dtype=torch.bfloat16)
    with torch.no_grad():
        g.input_mix_weight_down.weight.normal_(0, 0.02)
        g.input_mix_weight_up.weight.normal_(0, 0.05)
        g.block_inject_weight.weight.normal_(0, 0.02)
        g.hc_norm.weight.normal_(0, 0.1)
    sites.append(g)
print(
    "inject_logits_ok", sites[0]._inject_logits_ok, "jit_mix_ok", sites[0]._jit_mix_ok
)


def ref_stage(g, nxt, r, y):
    rf = r.float()

    def norm(m, x):
        xg = x.float().unflatten(-1, (HC, H))
        return (
            xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + m.variance_epsilon)
        ).flatten(-2) * (1 + m.weight.float())

    n = norm(g.hc_norm, r).to(r.dtype).float()
    t = F.silu(n @ g.input_mix_weight_down.weight.float().T / HC)
    gate = torch.sigmoid(
        t.to(r.dtype).float() @ g.input_mix_weight_up.weight.float().T
    ).unflatten(-1, (HC, H))
    mixed = (gate * n.unflatten(-1, (HC, H))).mean(-2)
    a = 2 * torch.sigmoid(n @ g.block_inject_weight.weight.float().T / HC)
    comb = (
        (rf.unflatten(-1, (HC, H)) + a.unsqueeze(-1) * y.float().unsqueeze(-2))
        .flatten(-2)
        .to(r.dtype)
    )
    return mixed, comb, norm(nxt.hc_norm, comb)


def old_stage(g, nxt, r, prepared, y):
    mixed, res = g.mix(r, prepared_norm=None)
    return mixed, g.combine(y, res), None


def new_stage(g, nxt, r, prepared, y):
    mixed, res = g.mix(r, prepared_norm=prepared)
    comb, normed = g.combine_and_normalize(y, res, nxt.hc_norm)
    return mixed, comb, normed


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def set_new(flag):
    for g in sites:
        g._inject_logits_ok = flag


with torch.no_grad():
    for rows in (1, 4):
        r = torch.randn(rows, HC * H, device=dev).to(torch.bfloat16)
        y = (0.5 * torch.randn(rows, H, device=dev)).to(torch.bfloat16)
        g, nxt = sites[0], sites[1]
        m_ref, c_ref, n_ref = ref_stage(g, nxt, r, y)
        set_new(False)
        m_old, c_old, _ = old_stage(g, nxt, r, None, y)
        set_new(True)
        m_new, c_new, n_new = new_stage(g, nxt, r, None, y)
        n_sep = nxt.hc_norm(c_new)
        print(
            f"rows={rows} rel-L2 vs fp32 ref: mixed old {rel(m_old, m_ref):.2e} new {rel(m_new, m_ref):.2e} | "
            f"combined old {rel(c_old, c_ref):.2e} new {rel(c_new, c_ref):.2e} | normed new {rel(n_new, n_ref):.2e} "
            f"| new vs old combined {rel(c_new, c_old):.2e} mismatched {(c_new != c_old).float().mean().item():.4f} "
            f"| fused norm vs separate norm bit-equal {bool((n_new == n_sep).all())}"
        )
        assert (
            rel(m_new, m_ref) < 3e-3
            and rel(c_new, c_ref) < 3e-3
            and rel(n_new, n_ref) < 3e-3
        ), "numerics"

        for name, flag, stage in (("old", False, old_stage), ("new", True, new_stage)):
            set_new(flag)

            def chain():
                cur, prepared = r, None
                for i in range(SITES):
                    mixed, cur, prepared = stage(
                        sites[i], sites[(i + 1) % SITES], cur, prepared, y
                    )
                return cur

            for _ in range(3):
                chain()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = chain()
            for _ in range(20):
                graph.replay()
            ts = []
            for _ in range(7):
                e0, e1 = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                e0.record()
                for _ in range(50):
                    graph.replay()
                e1.record()
                e1.synchronize()
                ts.append(e0.elapsed_time(e1) * 1e3 / 50 / SITES)
            print(
                f"rows={rows} {name}: {min(ts):6.2f} us/stage (median {statistics.median(ts):.2f}) finite={bool(torch.isfinite(out.float()).all())}",
                flush=True,
            )
