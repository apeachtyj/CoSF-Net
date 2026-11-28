"""Hierarchical elastic temporal fusion: one response, one hidden update."""
import math
import torch
from torch.nn import functional as F


def rms(x):
    return x / x.square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()


def coordinate(years, tau, power):
    x = years / (years + tau)
    factor = torch.exp((power - 1) * torch.log((years / tau).clamp_min(1e-6)))
    return x * factor / (1 - x + x * factor)


def response(p, image, clinical, years):
    tau = 2 * torch.exp(math.log(2) * torch.tanh(rms(image) @ p['clock']))
    power = torch.exp(math.log(2) * torch.tanh(p['elasticity'].expand(len(image), 1)))
    x = coordinate(years, tau, power)
    basis = torch.cat([(1-x).square(), 2*x*(1-x), x.square()], 1)
    code = torch.einsum('bt,trd,bd->br', basis, p['input'], rms(clinical))
    context = torch.cat([torch.ones_like(clinical[:, :1]),
                         clinical[:, [0, 1, 2, 3, 4, 6, 7]].tanh()], 1)
    code = code * (1 + .5 * torch.tanh(context @ p['clinical_gain']))
    angle = 2 * torch.asin(.25 * torch.tanh(rms(image) @ p['orientation']))
    perpendicular = torch.stack([-code[:, 1], code[:, 0]], 1)
    return F.linear(angle.cos()*code + angle.sin()*perpendicular, p['output'])


def curvature(p):
    operators = torch.einsum('hr,trd->thd', p['output'], p['input'])
    return (operators[2] - 2*operators[1] + operators[0]).square().mean()
