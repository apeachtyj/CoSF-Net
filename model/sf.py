"""Original structure-function encoder, consolidated without changing arithmetic.
Internal base classes preserve initialization and calibration order.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F



# Original component: FineAnatomicalPropagation
class FineAnatomicalPropagation(nn.Module):

    def __init__(self, regions=13, rank=2, n=348):
        super().__init__()
        self.n = n
        w = 4
        self.structural = nn.Linear(13, rank)
        self.s_token = nn.Linear(1, w)
        self.position = nn.Parameter(torch.randn(n, w) * 0.02)
        self.mix = nn.Linear(3 * w, w)
        self.norm = nn.LayerNorm(w)
        self.functional = nn.Linear(28, rank)
        self.joint = nn.Linear(7 * w, rank)
        self.register_buffer('pool', torch.zeros(7, n))
        ij = torch.triu_indices(7, 7, 0)
        self.register_buffer('edge_i', ij[0])
        self.register_buffer('edge_j', ij[1])
        self.register_buffer('fc_mean', torch.zeros(n, n))
        self.register_buffer('fc_scale', torch.ones(n, n))
        self.register_buffer('pooled_mean', torch.zeros(28))
        self.register_buffer('pooled_scale', torch.ones(28))
        self.register_buffer('balance', torch.ones(2, 3))

    def propagate(self, x, h):
        pos = F.relu(x) / math.sqrt(self.n)
        neg = F.relu(-x) / math.sqrt(self.n)
        for _ in range(2):
            h = self.norm(h + 0.2 * F.gelu(self.mix(torch.cat([h, pos @ h, neg @ h], -1))))
        return h

    def pooled_edges(self, fc):
        pooled = self.pool @ fc @ self.pool.T
        return pooled[:, self.edge_i, self.edge_j]

    def raw(self, s, fc, present, mode):
        clean = torch.where(present[:, None, None].bool(), fc, self.fc_mean[None])
        x = torch.tanh((clean - self.fc_mean) / self.fc_scale)
        hs = self.s_token(s[:, 13:, None]) + self.position
        if mode == 'synergy':
            h = self.propagate(x, hs)
        elif mode == 'additive':
            h = 0.5 * (self.propagate(torch.zeros_like(x), hs) + self.propagate(x, self.position[None].expand(len(s), -1, -1)))
        else:
            raise ValueError(mode)
        zs = self.structural(s[:, :13])
        zf = self.functional((self.pooled_edges(clean) - self.pooled_mean) / self.pooled_scale) * present[:, None]
        joint = self.joint((self.pool @ h).flatten(1)) * present[:, None]
        return torch.stack([zs, zf, joint], 1)

    @torch.no_grad()
    def calibrate(self, s, fc, present):
        good = present.bool()
        assert good.any()
        assert (self.pool.sum(1) > 0).all()
        self.fc_mean.copy_(fc[good].mean(0))
        self.fc_scale.copy_(fc[good].std(0, unbiased=False).clamp_min(0.01))
        edges = self.pooled_edges(fc[good])
        self.pooled_mean.copy_(edges.mean(0))
        self.pooled_scale.copy_(edges.std(0, unbiased=False).clamp_min(0.01))
        for idx, mode in enumerate(['synergy', 'additive']):
            h = self.raw(s, fc, present, mode)
            rms = h[good].square().mean((0, 2)).sqrt().clamp_min(0.01)
            self.balance[idx].copy_(torch.stack([rms[0] / rms[0], rms[0] / rms[1], rms[0] / rms[2]]))

    def forward(self, s, fc, present, mode='synergy'):
        idx = 0 if mode == 'synergy' else 1
        return (self.raw(s, fc, present, mode) * self.balance[idx][None, :, None]).flatten(1)

# Original component: SparseAnatomicalPropagation
class SparseAnatomicalPropagation(FineAnatomicalPropagation):

    def propagate(self, x, h):
        k = min(32, self.n - 1)
        score = x.abs().clone()
        idx = torch.arange(self.n, device=x.device)
        score[:, idx, idx] = -float('inf')
        selected = score.topk(k, dim=-1).indices
        mask = torch.zeros_like(x, dtype=torch.bool).scatter_(-1, selected, True)
        mask = mask | mask.transpose(-1, -2)
        graph = x * mask
        pos = F.relu(graph) / math.sqrt(k)
        neg = F.relu(-graph) / math.sqrt(k)
        for _ in range(2):
            h = self.norm(h + 0.2 * F.gelu(self.mix(torch.cat([h, pos @ h, neg @ h], -1))))
        return h

# Original component: HierarchicalPairMomentFusion
class HierarchicalPairMomentFusion(SparseAnatomicalPropagation):
    MODES = ['synergy', 'auto']

    def __init__(self, regions=13, rank=2, n=348, identity_only=False):
        super().__init__(regions, rank, n)
        self.identity_only = identity_only
        if identity_only:
            return
        self.f_token = nn.Linear(7, 4)
        self.joint = nn.Linear(28 + 224, rank)
        self.register_buffer('profile_mean', torch.zeros(n, 7))
        self.register_buffer('profile_scale', torch.ones(n, 7))
        self.register_buffer('moment_mean', torch.zeros(2, 224))
        self.register_buffer('moment_scale', torch.ones(2, 224))

    def tokens(self, s, clean):
        hs = F.gelu(self.s_token(s[:, 13:, None]) + self.position)
        profile = (clean @ self.pool.T - self.profile_mean) / self.profile_scale
        hf = F.gelu(self.f_token(profile) + self.position)
        return (hs, hf)

    def moments(self, hs, hf, mode):
        ms, mf = (self.pool @ hs, self.pool @ hf)
        ss = torch.einsum('kn,bnc,bnd->bkcd', self.pool, hs, hs)
        ff = torch.einsum('kn,bnc,bnd->bkcd', self.pool, hf, hf)
        if mode == 'synergy':
            second = torch.einsum('kn,bnc,bnd->bkcd', self.pool, hs, hf)
            mean_outer = ms[..., :, None] * mf[..., None, :]
        elif mode == 'auto':
            second = 0.5 * (ss + ff)
            mean_outer = 0.5 * (ms[..., :, None] * ms[..., None, :] + mf[..., :, None] * mf[..., None, :])
        else:
            raise ValueError(mode)
        within = second - mean_outer
        return torch.cat([within.flatten(1), mean_outer.flatten(1)], 1)

    def raw(self, s, fc, present, mode):
        if self.identity_only:
            return super().raw(s, fc, present, 'synergy')
        clean = torch.where(present[:, None, None].bool(), fc, self.fc_mean[None])
        hs, hf = self.tokens(s, clean)
        x = ((clean - self.fc_mean) / self.fc_scale).tanh()
        propagated = self.propagate(x, hs)
        j = self.MODES.index(mode)
        moment = (self.moments(hs, hf, mode) - self.moment_mean[j]) / self.moment_scale[j]
        joint = self.joint(torch.cat([(self.pool @ propagated).flatten(1), moment], 1)) * present[:, None]
        zs = self.structural(s[:, :13])
        zf = self.functional((self.pooled_edges(clean) - self.pooled_mean) / self.pooled_scale) * present[:, None]
        return torch.stack([zs, zf, joint], 1)

    @torch.no_grad()
    def calibrate(self, s, fc, present):
        if self.identity_only:
            return super().calibrate(s, fc, present)
        good = present.bool()
        self.fc_mean.copy_(fc[good].mean(0))
        self.fc_scale.copy_(fc[good].std(0, unbiased=False).clamp_min(0.01))
        edges = self.pooled_edges(fc[good])
        self.pooled_mean.copy_(edges.mean(0))
        self.pooled_scale.copy_(edges.std(0, unbiased=False).clamp_min(0.01))
        profiles = fc[good] @ self.pool.T
        self.profile_mean.copy_(profiles.mean(0))
        self.profile_scale.copy_(profiles.std(0, unbiased=False).clamp_min(0.01))
        hs, hf = self.tokens(s, fc)
        for j, mode in enumerate(self.MODES):
            moment = self.moments(hs, hf, mode)[good]
            self.moment_mean[j].copy_(moment.mean(0))
            self.moment_scale[j].copy_(moment.std(0, unbiased=False).clamp_min(0.01))
            value = self.raw(s, fc, present, mode)
            rms = value[good].square().mean((0, 2)).sqrt().clamp_min(0.01)
            self.balance[j].copy_(rms[0] / rms)

    def forward(self, s, fc, present, mode='synergy'):
        if self.identity_only:
            return super().forward(s, fc, present, 'synergy')
        return (self.raw(s, fc, present, mode) * self.balance[self.MODES.index(mode)][None, :, None]).flatten(1)

class FactorizedMomentReadout(nn.Module):

    def __init__(self, rank=2, n=348):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            random_reference = SparseAnatomicalPropagation(rank=rank, n=n)
        self.propagation = random_reference.joint
        self.network_weight = nn.Parameter(torch.full((rank, 2, 7), 1 / 7))
        self.channel_weight = nn.Parameter(torch.randn(rank, 2, 16) * 0.05)

    def forward(self, value):
        moment = value[:, 28:].reshape(-1, 2, 7, 16)
        direct = torch.einsum('btnc,rtn,rtc->br', moment, self.network_weight, self.channel_weight)
        return self.propagation(value[:, :28]) + direct


# Original component: FactorizedPairMomentFusion
class FactorizedPairMomentFusion(HierarchicalPairMomentFusion):

    def __init__(self, regions=13, rank=2, n=348, identity_only=False):
        super().__init__(regions, rank, n, identity_only)
        if not identity_only:
            self.joint = FactorizedMomentReadout(rank, n)

def integrated_kernel(u, power):
    x = u[..., :, None]
    y = u[..., None, :]
    maximum = torch.maximum(x, y)
    if power == 0:
        return 1 / 3 - maximum + 0.5 * (x.square() + y.square())
    if power == 1:
        f0 = lambda z: z - z.square()
        f1 = lambda z: 0.5 * z.square() - 2 / 3 * z.pow(3)
        constant = 1 / 6
    elif power == 2:
        f0 = lambda z: z - 2 * z.square() + 4 / 3 * z.pow(3)
        f1 = lambda z: 0.5 * z.square() - 4 / 3 * z.pow(3) + z.pow(4)
        constant = 2 / 15
    elif power == 3:
        f0 = lambda z: z - 3 * z.square() + 4 * z.pow(3) - 2 * z.pow(4)
        f1 = lambda z: 0.5 * z.square() - 2 * z.pow(3) + 3 * z.pow(4) - 8 / 5 * z.pow(5)
        constant = 1 / 10
    else:
        raise ValueError(power)
    return constant - f0(maximum) + f1(x) + f1(y)

def endpoint_excess(kernel, graph, pool):
    degree = graph.sum(-1)
    mass = torch.einsum('kn,bsn->bsk', pool, degree).clamp_min(1e-08)
    left = pool[None, None] * degree[:, :, None] / mass[..., None]
    right = torch.einsum('kn,bsnm->bskm', pool, graph) / mass[..., None]
    joint = torch.einsum('kn,bsnm,bnm->bsk', pool, graph, kernel) / mass
    independent = torch.einsum('bskn,bnm,bskm->bsk', left, kernel, right)
    return joint - independent


# Original component: AnalyticConditionalCopulaSF
class AnalyticConditionalCopulaSF(FactorizedPairMomentFusion):

    def __init__(self, variant='analytic_conditioned', n=348):
        super().__init__(n=n)
        assert variant in ['analytic_conditioned', 'analytic_static', 'symmetric_conditioned']
        self.variant = variant
        self.joint = self.joint.propagation
        del self.f_token, self.profile_mean, self.profile_scale, self.moment_mean, self.moment_scale
        self.energy_readout = nn.Linear(14, 2, bias=False)
        nn.init.zeros_(self.energy_readout.weight)
        self.context_weight = nn.Parameter(torch.zeros(7, 7))
        self.context_bias = nn.Parameter(torch.zeros(7))
        self.register_buffer('sorted_reference', torch.full((n, 512), float('inf')))
        self.register_buffer('reference_count', torch.tensor(0))
        self.register_buffer('context_mean', torch.zeros(7, 7))
        self.register_buffer('context_scale', torch.ones(7, 7))
        self.register_buffer('energy_mean', torch.zeros(14))
        self.register_buffer('energy_scale', torch.ones(14))
        self.register_buffer('energy_ready', torch.tensor(False))

    def ranks(self, s):
        query = s[:, 13:].T.contiguous()
        a = torch.searchsorted(self.sorted_reference, query, right=False)
        b = torch.searchsorted(self.sorted_reference, query, right=True)
        return ((a + b).to(s.dtype) / (2 * self.reference_count.clamp_min(1))).T.clamp(0.005, 0.995)

    def graphs(self, fc):
        score = fc.abs().clone()
        idx = torch.arange(self.n, device=fc.device)
        score[:, idx, idx] = -float('inf')
        indices = score.topk(min(32, self.n - 1), dim=-1).indices
        mask = torch.zeros_like(fc, dtype=torch.bool).scatter_(-1, indices, True)
        g = fc * (mask | mask.transpose(-1, -2))
        return torch.stack([g.clamp_min(0), (-g).clamp_min(0)], 1)

    def context(self, g):
        block = torch.einsum('kn,bsnm,lm->bskl', self.pool, g, self.pool)
        return (block[:, 0] - block[:, 1]) / (block[:, 0] + block[:, 1]).sum(-1, keepdim=True).clamp_min(1e-08)

    def energy(self, s, fc):
        u = self.ranks(s)
        g = self.graphs(fc)
        context = ((self.context(g) - self.context_mean) / self.context_scale).tanh()
        w = self.context_weight * 0 if self.variant == 'analytic_static' else self.context_weight
        beta = 0.5 * (self.context_bias[None] + torch.einsum('bkj,kj->bk', context, w) / math.sqrt(7)).tanh()
        first, second = (0, 2) if self.variant == 'symmetric_conditioned' else (1, 3)
        a = endpoint_excess(integrated_kernel(u, first), g, self.pool)
        b = endpoint_excess(integrated_kernel(u, second), g, self.pool)
        return (a + beta[:, None] * b).flatten(1)

    def raw(self, s, fc, present, mode):
        clean = torch.where(present[:, None, None].bool(), fc, self.fc_mean[None])
        hs = F.gelu(self.s_token(s[:, 13:, None]) + self.position)
        x = ((clean - self.fc_mean) / self.fc_scale).tanh()
        joint = self.joint((self.pool @ self.propagate(x, hs)).flatten(1))
        if bool(self.energy_ready):
            joint = joint + self.energy_readout(((self.energy(s, clean) - self.energy_mean) / self.energy_scale).tanh())
        zs = self.structural(s[:, :13])
        zf = self.functional((self.pooled_edges(clean) - self.pooled_mean) / self.pooled_scale) * present[:, None]
        return torch.stack([zs, zf, joint * present[:, None]], 1)

    @torch.no_grad()
    def calibrate(self, s, fc, present):
        self.energy_ready.fill_(False)
        good = present.bool()
        self.fc_mean.copy_(fc[good].mean(0))
        self.fc_scale.copy_(fc[good].std(0, unbiased=False).clamp_min(0.01))
        edges = self.pooled_edges(fc[good])
        self.pooled_mean.copy_(edges.mean(0))
        self.pooled_scale.copy_(edges.std(0, unbiased=False).clamp_min(0.01))
        reference = s[good, 13:].T.sort(-1).values
        assert 1 < reference.shape[1] <= 512
        self.sorted_reference.fill_(float('inf'))
        self.sorted_reference[:, :reference.shape[1]].copy_(reference)
        self.reference_count.fill_(reference.shape[1])
        context = torch.cat([self.context(self.graphs(chunk)) for chunk in fc[good].split(16)])
        self.context_mean.copy_(context.mean(0))
        self.context_scale.copy_(context.std(0, unbiased=False).clamp_min(0.01))
        energy = torch.cat([self.energy(sc, f) for sc, f in zip(s[good].split(16), fc[good].split(16))])
        self.energy_mean.copy_(energy.mean(0))
        self.energy_scale.copy_(energy.std(0, unbiased=False).clamp_min(0.001))
        self.energy_ready.fill_(True)
        for j, mode in enumerate(self.MODES):
            value = self.raw(s, fc, present, mode)
            rms = value[good].square().mean((0, 2)).sqrt().clamp_min(0.01)
            self.balance[j].copy_(rms[0] / rms)

# Original component: LeanCenteredCoDepthSF
class LeanCenteredCoDepthSF(AnalyticConditionalCopulaSF):

    def __init__(self, variant='co_depth', n=348):
        assert variant in ['co_depth', 'reference_depth', 'uncentered_depth', 'symmetric_depth']
        FactorizedPairMomentFusion.__init__(self, n=n)
        self.variant = variant
        self.joint = self.joint.propagation
        del self.f_token, self.profile_mean, self.profile_scale, self.moment_mean, self.moment_scale
        self.energy_readout = nn.Linear(14, 2, bias=False)
        nn.init.zeros_(self.energy_readout.weight)
        self.register_buffer('sorted_reference', torch.full((n, 512), float('inf')))
        self.register_buffer('reference_count', torch.tensor(0))
        self.register_buffer('energy_mean', torch.zeros(14))
        self.register_buffer('energy_scale', torch.ones(14))
        self.register_buffer('energy_ready', torch.tensor(False))
        self.register_buffer('reference_graph', torch.zeros(2, n, n))

    def energy(self, s, fc):
        u = self.ranks(s)
        g = self.reference_graph[None].expand(len(s), -1, -1, -1) if self.variant == 'reference_depth' else self.graphs(fc)
        degree = g.sum(-1)
        mass = torch.einsum('kn,bsn->bsk', self.pool, degree).clamp_min(1e-08)
        left = self.pool[None, None] * degree[:, :, None] / mass[..., None]
        right = torch.einsum('kn,bsnm->bskm', self.pool, g) / mass[..., None]
        maximum = torch.maximum(u[..., :, None], u[..., None, :])
        minimum = torch.minimum(u[..., :, None], u[..., None, :])
        result = []
        cap = torch.full((len(s), 7), 0.5, device=s.device, dtype=s.dtype)
        for k in range(7):
            c = cap[:, k, None, None]
            low = (c - maximum).clamp_min(0)
            high = (minimum - (1 - c)).clamp_min(0)
            kernel = low + high if self.variant == 'symmetric_depth' else low - high
            joint = torch.einsum('n,bsnm,bnm->bs', self.pool[k], g, kernel) / mass[:, :, k]
            independent = torch.einsum('bsn,bnm,bsm->bs', left[:, :, k], kernel, right[:, :, k])
            result.append(joint if self.variant == 'uncentered_depth' else joint - independent)
        return torch.stack(result, -1).flatten(1)

    @torch.no_grad()
    def calibrate(self, s, fc, present):
        self.energy_ready.fill_(False)
        good = present.bool()
        self.fc_mean.copy_(fc[good].mean(0))
        self.fc_scale.copy_(fc[good].std(0, unbiased=False).clamp_min(0.01))
        edges = self.pooled_edges(fc[good])
        self.pooled_mean.copy_(edges.mean(0))
        self.pooled_scale.copy_(edges.std(0, unbiased=False).clamp_min(0.01))
        reference = s[good, 13:].T.sort(-1).values
        assert 1 < reference.shape[1] <= 512
        self.sorted_reference.fill_(float('inf'))
        self.sorted_reference[:, :reference.shape[1]].copy_(reference)
        self.reference_count.fill_(reference.shape[1])
        self.reference_graph.copy_(sum((self.graphs(c).sum(0) for c in fc[good].split(16))) / int(good.sum()))
        energy = torch.cat([self.energy(sc, f) for sc, f in zip(s[good].split(16), fc[good].split(16))])
        self.energy_mean.copy_(energy.mean(0))
        self.energy_scale.copy_(energy.std(0, unbiased=False).clamp_min(0.001))
        self.energy_ready.fill_(True)
        for j, mode in enumerate(self.MODES):
            value = self.raw(s, fc, present, mode)
            rms = value[good].square().mean((0, 2)).sqrt().clamp_min(0.01)
            self.balance[j].copy_(rms[0] / rms)

# Original component: MorphologyConditionedReferenceSF
class MorphologyConditionedReferenceSF(LeanCenteredCoDepthSF):

    def __init__(self, variant='paired_reference', n=348):
        assert variant in ['paired_reference', 'additive_reference', 'permuted_reference', 'fixed_reference']
        super().__init__('co_depth', n)
        self.reference_variant = variant
        del self.energy_readout
        for key in ['sorted_reference', 'reference_count', 'energy_mean', 'energy_scale', 'energy_ready', 'reference_graph']:
            delattr(self, key)
        self.reference_logit = nn.Parameter(torch.zeros(7))
        self.register_buffer('condition_mean', torch.zeros(n))
        self.register_buffer('pair_mean', torch.zeros(n, n))
        self.register_buffer('reference_coefficient', torch.zeros(n, n, 3))
        self.register_buffer('reference_covariance', torch.zeros(n, n))
        self.register_buffer('reference_variance', torch.zeros(n, n))
        self.register_buffer('condition_permutation', torch.arange(n))
        self.register_buffer('ridge_penalty', torch.tensor(0.05))

    def condition(self, s):
        return s[:, 13:][:, self.condition_permutation].tanh() - self.condition_mean

    def design(self, t):
        left = t[:, :, None].expand(-1, -1, self.n)
        right = t[:, None, :].expand(-1, self.n, -1)
        pair = left * right - self.pair_mean
        if self.reference_variant == 'additive_reference':
            pair = torch.zeros_like(pair)
        return torch.stack([left, right, pair], -1)

    def predicted_deviation(self, s):
        t = self.condition(s)
        c = self.reference_coefficient
        pair = t[:, :, None] * t[:, None, :] - self.pair_mean
        return c[:, :, 0] * t[:, :, None] + c[:, :, 1] * t[:, None, :] + c[:, :, 2] * pair

    def conditioned_graph_input(self, s, clean):
        observed = (clean - self.fc_mean) / self.fc_scale
        expected = self.predicted_deviation(s)
        strength = torch.ones_like(self.reference_logit) if self.reference_variant == 'fixed_reference' else self.reference_logit.sigmoid()
        node = strength[self.pool.argmax(0)]
        alpha = 0.5 * (node[:, None] + node[None, :])
        variance = (1 - 2 * alpha * self.reference_covariance + alpha.square() * self.reference_variance).clamp_min(0.01)
        return ((observed - alpha * expected) / variance.sqrt()).tanh()

    def raw(self, s, fc, present, mode):
        clean = torch.where(present[:, None, None].bool(), fc, self.fc_mean[None])
        hs = F.gelu(self.s_token(s[:, 13:, None]) + self.position)
        x = self.conditioned_graph_input(s, clean)
        joint = self.joint((self.pool @ self.propagate(x, hs)).flatten(1)) * present[:, None]
        zs = self.structural(s[:, :13])
        zf = self.functional((self.pooled_edges(clean) - self.pooled_mean) / self.pooled_scale) * present[:, None]
        return torch.stack([zs, zf, joint], 1)

    @torch.no_grad()
    def calibrate(self, s, fc, present):
        good = present.bool()
        s = s[good]
        f = fc[good]
        count = len(s)
        self.fc_mean.copy_(f.mean(0))
        self.fc_scale.copy_(f.std(0, unbiased=False).clamp_min(0.01))
        edges = self.pooled_edges(f)
        self.pooled_mean.copy_(edges.mean(0))
        self.pooled_scale.copy_(edges.std(0, unbiased=False).clamp_min(0.01))
        if self.reference_variant == 'permuted_reference':
            gen = torch.Generator().manual_seed(42)
            order = torch.arange(self.n)
            for k in range(7):
                indices = torch.where(self.pool[k].cpu() > 0)[0]
                order[indices] = indices[torch.randperm(len(indices), generator=gen)]
            self.condition_permutation.copy_(order)
        self.condition_mean.copy_(s[:, 13:][:, self.condition_permutation].tanh().mean(0))
        t = self.condition(s)
        self.pair_mean.copy_(t.T @ t / count)
        gram = torch.zeros(self.n, self.n, 3, 3, device=s.device, dtype=torch.float64)
        rhs = torch.zeros(self.n, self.n, 3, device=s.device, dtype=torch.float64)
        for sc, ff in zip(s.split(16), f.split(16)):
            design = self.design(self.condition(sc)).double()
            y = ((ff - self.fc_mean) / self.fc_scale).double()
            gram += torch.einsum('bijc,bijd->ijcd', design, design) / count
            rhs += torch.einsum('bijc,bij->ijc', design, y) / count
        eye = torch.eye(3, device=s.device, dtype=torch.float64)
        coefficient = torch.linalg.solve(gram + float(self.ridge_penalty) * eye, rhs)
        self.reference_coefficient.copy_(coefficient)
        cross = torch.zeros_like(self.fc_mean)
        var = torch.zeros_like(cross)
        for sc, ff in zip(s.split(16), f.split(16)):
            g = self.predicted_deviation(sc)
            y = (ff - self.fc_mean) / self.fc_scale
            cross += (g * y).sum(0) / count
            var += g.square().sum(0) / count
        self.reference_covariance.copy_(cross)
        self.reference_variance.copy_(var)
        for j, mode in enumerate(self.MODES):
            value = self.raw(s, f, torch.ones(count, device=s.device, dtype=present.dtype), mode)
            rms = value.square().mean((0, 2)).sqrt().clamp_min(0.01)
            self.balance[j].copy_(rms[0] / rms)

# Original component: PooledMorphologyReferenceSF
class PooledMorphologyReferenceSF(MorphologyConditionedReferenceSF):

    @torch.no_grad()
    def calibrate(self, s, fc, present):
        super().calibrate(s, fc, present)
        if self.reference_variant == 'additive_reference':
            return
        good = present.bool()
        s = s[good]
        f = fc[good]
        count = len(s)
        gram = torch.zeros(self.n, self.n, 3, 3, device=s.device, dtype=torch.float64)
        rhs = torch.zeros(self.n, self.n, 3, device=s.device, dtype=torch.float64)
        for sc, ff in zip(s.split(16), f.split(16)):
            x = self.design(self.condition(sc)).double()
            y = ((ff - self.fc_mean) / self.fc_scale).double()
            gram += torch.einsum('bijc,bijd->ijcd', x, x) / count
            rhs += torch.einsum('bijc,bij->ijc', x, y) / count
        penalty = float(self.ridge_penalty)
        block = gram[:, :, :2, :2] + penalty * torch.eye(2, device=s.device, dtype=torch.float64)
        v = torch.linalg.solve(block, rhs[:, :, :2])
        w = torch.linalg.solve(block, gram[:, :, :2, 2])
        numerator = rhs[:, :, 2] - (gram[:, :, 2, :2] * v).sum(-1)
        denominator = gram[:, :, 2, 2] - (gram[:, :, 2, :2] * w).sum(-1)
        network = self.pool.argmax(0)
        coupling = torch.zeros(self.n, self.n, device=s.device, dtype=torch.float64)
        offdiag = ~torch.eye(self.n, device=s.device, dtype=torch.bool)
        for k in range(7):
            for l in range(k, 7):
                mask = ((network[:, None] == k) & (network[None, :] == l) | (network[:, None] == l) & (network[None, :] == k)) & offdiag
                value = numerator[mask].mean() / (denominator[mask].mean() + penalty)
                coupling[mask] = value
        coefficient = torch.cat([v - w * coupling[:, :, None], coupling[:, :, None]], -1)
        idx = torch.arange(self.n, device=s.device)
        coefficient[idx, idx] = 0
        self.reference_coefficient.copy_(coefficient)
        cross = torch.zeros_like(self.fc_mean)
        var = torch.zeros_like(cross)
        for sc, ff in zip(s.split(16), f.split(16)):
            g = self.predicted_deviation(sc)
            y = (ff - self.fc_mean) / self.fc_scale
            cross += (g * y).sum(0) / count
            var += g.square().sum(0) / count
        self.reference_covariance.copy_(cross)
        self.reference_variance.copy_(var)
        for j, mode in enumerate(self.MODES):
            value = self.raw(s, f, torch.ones(count, device=s.device, dtype=present.dtype), mode)
            rms = value.square().mean((0, 2)).sqrt().clamp_min(0.01)
            self.balance[j].copy_(rms[0] / rms)

# Original component: DependencePoolReferenceSF
class DependencePoolReferenceSF(PooledMorphologyReferenceSF):

    def __init__(self, variant='excess_pool', n=348):
        assert variant in ['excess_pool', 'uncentered_pool', 'permuted_pool']
        super().__init__('fixed_reference', n)
        self.pool_variant = variant
        self.pool_gain = torch.nn.Parameter(torch.zeros(2, 7))
        self.register_buffer('sorted_reference', torch.full((n, 512), float('inf')))
        self.register_buffer('reference_count', torch.tensor(0))
        self.register_buffer('pool_mean', torch.zeros(2, 7))
        self.register_buffer('pool_scale', torch.ones(2, 7))
        self.register_buffer('pool_ready', torch.tensor(False))
        self.register_buffer('pool_permutation', torch.arange(n))

    @torch.no_grad()
    def local_dependence(self, s, fc):
        u = self.ranks(s)
        if self.pool_variant == 'permuted_pool':
            u = u[:, self.pool_permutation]
        g = self.graphs(fc)
        kernel = (0.5 - torch.maximum(u[:, :, None], u[:, None, :])).clamp_min(0) - (torch.minimum(u[:, :, None], u[:, None, :]) - 0.5).clamp_min(0)
        degree = g.sum(-1)
        mass = torch.einsum('kn,bsn->bsk', self.pool, degree).clamp_min(1e-08)
        joint = (g * kernel[:, None]).sum(-1)
        membership = (self.pool > 0).to(s.dtype)
        result = torch.zeros_like(joint)
        for k in range(7):
            value = joint
            if self.pool_variant != 'uncentered_pool':
                right = torch.einsum('n,bsnm->bsm', self.pool[k], g) / mass[:, :, k, None]
                independent = torch.einsum('bij,bsj->bsi', kernel, right)
                value = value - degree * independent
            result += membership[k][None, None] * value / mass[:, :, k, None]
        return result

    def pooling_weights(self, s, fc):
        if not bool(self.pool_ready):
            return torch.ones(len(s), self.n, device=s.device, dtype=s.dtype)
        network = self.pool.argmax(0)
        q = self.local_dependence(s, fc)
        q = ((q - self.pool_mean[:, network][None]) / self.pool_scale[:, network][None]).tanh()
        gain = self.pool_gain.tanh()[:, network]
        return 1 + 0.25 * (gain[None] * q).sum(1)

    def raw(self, s, fc, present, mode):
        clean = torch.where(present[:, None, None].bool(), fc, self.fc_mean[None])
        hs = F.gelu(self.s_token(s[:, 13:, None]) + self.position)
        h = self.propagate(self.conditioned_graph_input(s, clean), hs)
        weights = self.pooling_weights(s, clean)
        joint = self.joint((self.pool @ (h * weights[:, :, None])).flatten(1)) * present[:, None]
        zs = self.structural(s[:, :13])
        zf = self.functional((self.pooled_edges(clean) - self.pooled_mean) / self.pooled_scale) * present[:, None]
        return torch.stack([zs, zf, joint], 1)

    @torch.no_grad()
    def calibrate(self, s, fc, present):
        self.pool_ready.fill_(False)
        good = present.bool()
        ref = s[good, 13:].T.sort(-1).values
        assert 1 < ref.shape[1] <= 512
        self.sorted_reference.fill_(float('inf'))
        self.sorted_reference[:, :ref.shape[1]].copy_(ref)
        self.reference_count.fill_(ref.shape[1])
        generator = torch.Generator().manual_seed(142)
        order = torch.arange(self.n)
        for k in range(7):
            ids = torch.where(self.pool[k].cpu() > 0)[0]
            order[ids] = ids[torch.randperm(len(ids), generator=generator)]
        self.pool_permutation.copy_(order)
        super().calibrate(s, fc, present)
        q = torch.cat([self.local_dependence(sc, f) for sc, f in zip(s[good].split(16), fc[good].split(16))])
        for k in range(7):
            value = q[:, :, self.pool[k] > 0]
            self.pool_mean[:, k].copy_(value.mean((0, 2)))
            self.pool_scale[:, k].copy_(value.std((0, 2), unbiased=False).clamp_min(0.001))
        self.pool_ready.fill_(True)
        for j, mode in enumerate(self.MODES):
            value = self.raw(s[good], fc[good], torch.ones_like(present[good]), mode)
            rms = value.square().mean((0, 2)).sqrt().clamp_min(0.01)
            self.balance[j].copy_(rms[0] / rms)

# Original component: NetworkDependencePoolSF
class NetworkDependencePoolSF(DependencePoolReferenceSF):

    @torch.no_grad()
    def local_dependence(self, s, fc):
        q = super().local_dependence(s, fc)
        network_values = torch.einsum('kn,bsn->bsk', self.pool, q)
        return network_values[:, :, self.pool.argmax(0)]

# Original component: ResponseConditionedReadoutSF
class ResponseConditionedReadoutSF(NetworkDependencePoolSF):

    def __init__(self, variant='response_readout', n=348):
        assert variant in ['response_readout', 'uncentered_readout', 'permuted_readout']
        mapping = {'response_readout': 'excess_pool', 'uncentered_readout': 'uncentered_pool', 'permuted_readout': 'permuted_pool'}
        super().__init__(mapping[variant], n)
        self.response_variant = variant
        self.pool_gain = torch.nn.Parameter(torch.zeros(2, 2, 7))

    def response_weights(self, s, fc):
        if not bool(self.pool_ready):
            return torch.ones(len(s), 2, 7, device=s.device, dtype=s.dtype)
        q = self.local_dependence(s, fc)
        network_q = torch.einsum('kn,bsn->bsk', self.pool, q)
        z = ((network_q - self.pool_mean[None]) / self.pool_scale[None]).tanh()
        delta = torch.einsum('csk,bsk->bck', 0.25 * self.pool_gain.tanh(), z)
        return 1 + delta

    def response(self, h, s, fc):
        value = self.joint(h.flatten(1))
        if not bool(self.pool_ready):
            return value
        weights = self.response_weights(s, fc)
        contribution = torch.einsum('bkd,ckd->bck', h, self.joint.weight.reshape(2, 7, 4))
        return value + (contribution * (weights - 1)).sum(-1)

    def raw(self, s, fc, present, mode):
        clean = torch.where(present[:, None, None].bool(), fc, self.fc_mean[None])
        hs = F.gelu(self.s_token(s[:, 13:, None]) + self.position)
        h = self.pool @ self.propagate(self.conditioned_graph_input(s, clean), hs)
        joint = self.response(h, s, clean) * present[:, None]
        zs = self.structural(s[:, :13])
        zf = self.functional((self.pooled_edges(clean) - self.pooled_mean) / self.pooled_scale) * present[:, None]
        return torch.stack([zs, zf, joint], 1)

# Original component: CalibratedResponseReadoutSF
class CalibratedResponseReadoutSF(ResponseConditionedReadoutSF):

    def __init__(self, variant='calibrated_response', n=348):
        assert variant in ['calibrated_response', 'static_context', 'permuted_context']
        super().__init__('permuted_readout' if variant == 'permuted_context' else 'response_readout', n)
        self.calibrated_variant = variant
        self.register_buffer('response_scale', torch.ones(2, 2, 7))
        self.register_buffer('response_ready', torch.tensor(False))

    def interaction_features(self, h, s, fc):
        q = self.local_dependence(s, fc)
        net = torch.einsum('kn,bsn->bsk', self.pool, q)
        z = ((net - self.pool_mean[None]) / self.pool_scale[None]).tanh()
        if self.calibrated_variant == 'static_context':
            return z[:, None].expand(-1, 2, -1, -1)
        contribution = torch.einsum('bkd,ckd->bck', h, self.joint.weight.reshape(2, 7, 4))
        return contribution[:, :, None, :] * z[:, None, :, :]

    def response(self, h, s, fc):
        base = self.joint(h.flatten(1))
        if not bool(self.response_ready):
            return base
        features = self.interaction_features(h, s, fc) / self.response_scale[None]
        return base + (self.pool_gain[None] * features).sum((-1, -2))

    @torch.no_grad()
    def calibrate(self, s, fc, present):
        self.response_ready.fill_(False)
        super().calibrate(s, fc, present)
        good = present.bool()
        features = []
        for sc, f in zip(s[good].split(16), fc[good].split(16)):
            hs = F.gelu(self.s_token(sc[:, 13:, None]) + self.position)
            h = self.pool @ self.propagate(self.conditioned_graph_input(sc, f), hs)
            features.append(self.interaction_features(h, sc, f))
        features = torch.cat(features)
        self.response_scale.copy_(features.square().mean(0).sqrt().clamp_min(0.01))
        self.response_ready.fill_(True)
        for j, mode in enumerate(self.MODES):
            value = self.raw(s[good], fc[good], torch.ones_like(present[good]), mode)
            rms = value.square().mean((0, 2)).sqrt().clamp_min(0.01)
            self.balance[j].copy_(rms[0] / rms)

# Original component: BoundedResponseReadoutSF
class BoundedResponseReadoutSF(CalibratedResponseReadoutSF):

    def __init__(self, variant='bounded_response', n=348):
        assert variant in ['bounded_response', 'bounded_static', 'bounded_permuted']
        mapping = {'bounded_response': 'calibrated_response', 'bounded_static': 'static_context', 'bounded_permuted': 'permuted_context'}
        super().__init__(mapping[variant], n)

    def response(self, h, s, fc):
        base = self.joint(h.flatten(1))
        if not bool(self.response_ready):
            return base
        features = (self.interaction_features(h, s, fc) / self.response_scale[None]).tanh()
        return base + (self.pool_gain[None] * features).sum((-1, -2))

# Original component: DependenceConditionedSF
class DependenceConditionedSF(BoundedResponseReadoutSF):

    def __init__(self, variant='response', n=348):
        assert variant in ['response', 'no_interaction', 'additive', 'permuted', 'uncentered']
        base = 'bounded_static' if variant == 'additive' else 'bounded_permuted' if variant == 'permuted' else 'bounded_response'
        super().__init__(base, n)
        self.dependence_variant = variant
        if variant == 'uncentered':
            self.pool_variant = 'uncentered_pool'

    def response(self, h, s, fc):
        if self.dependence_variant == 'no_interaction':
            return self.joint(h.flatten(1))
        return super().response(h, s, fc)

    def conditioned_graph_input(self, s, clean):
        return ((clean - self.fc_mean) / self.fc_scale).tanh()
