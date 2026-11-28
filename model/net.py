"""CoSF-Net: SF collaboration and hierarchical elastic temporal fusion."""
import torch
from torch import nn
from torch.nn import functional as F
from data.loader import load_yeo_mapping
from model.sf import DependenceConditionedSF
from model.time import response, curvature


class CoSFNet(nn.Module):
    def __init__(self, n, c, prep):
        super().__init__()
        if n != 348 or c != 9:
            raise ValueError('Selected model expects 348 ROIs and 9 clinical features')
        # Preserve historical random draw order, including a discarded layer.
        nn.Linear(n, 16)
        self.head = nn.Sequential(nn.Linear(16+c+1, 128), nn.ReLU(), nn.Linear(128, 1))
        self.dropout = nn.Dropout(.25)
        for name, value in [('pool', torch.zeros(13, n)), ('roi_mean', torch.zeros(n)),
                            ('roi_scale', torch.ones(n)), ('feature_mean', torch.zeros(13)),
                            ('feature_scale', torch.ones(13))]:
            self.register_buffer(name, value)
        with torch.no_grad():
            self.head[0].weight[:, :16].zero_()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            encoder = nn.Linear(13, 2)
        self.register_buffer('network_pool', torch.zeros(7, n))
        self.register_buffer('network_mean', torch.zeros(7))
        self.register_buffer('network_scale', torch.ones(7))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.fusion = DependenceConditionedSF(variant='response')
        self.fusion.structural = encoder
        self.register_buffer('time_mean', torch.tensor(float(prep.time_mean)))
        self.register_buffer('time_scale', torch.tensor(float(prep.time_scale)))
        # Legacy buffer retained solely for strict loading of the selected weights.
        self.register_buffer('eco_knots', torch.tensor([0., 1., 2., 3., 6.]))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            output = torch.linalg.qr(torch.randn(128, 2), mode='reduced')[0]
        self.time_fusion = nn.ParameterDict({
            'output': nn.Parameter(output), 'input': nn.Parameter(torch.zeros(5, 2, c)),
            'clinical_gain': nn.Parameter(torch.zeros(8, 2)),
            'image_gain': nn.Parameter(torch.zeros(6, 2))})
        del self.time_fusion['image_gain']
        self.time_fusion['orientation'] = nn.Parameter(torch.zeros(6, 1))
        self.time_fusion['input'] = nn.Parameter(torch.zeros(3, 2, c))
        self.time_fusion['clock'] = nn.Parameter(torch.zeros(6, 1))
        self.time_fusion['elasticity'] = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def calibrate(self, s, scale, pool):
        self.pool.copy_(torch.as_tensor(pool, device=s.device))
        self.roi_mean.copy_(torch.as_tensor(scale.mean, device=s.device))
        self.roi_scale.copy_(torch.as_tensor(scale.scale, device=s.device))
        features = (s*self.roi_scale+self.roi_mean) @ self.pool.T
        self.feature_mean.copy_(features.mean(0))
        self.feature_scale.copy_(features.std(0, unbiased=False).clamp_min(.0001))

    def regional_s(self, s):
        physical = s*self.roi_scale+self.roi_mean
        regional = (physical @ self.pool.T-self.feature_mean)/self.feature_scale
        return torch.cat([regional, s], 1)

    @torch.no_grad()
    def calibrate_fusion(self, a, names):
        s = a['s']
        membership, _ = load_yeo_mapping(names, 7)
        pool = membership/membership.sum(1, keepdims=True)
        self.network_pool.copy_(torch.as_tensor(pool, device=s.device))
        net = (s*self.roi_scale+self.roi_mean) @ self.network_pool.T
        self.network_mean.copy_(net.mean(0))
        self.network_scale.copy_(net.std(0, unbiased=False).clamp_min(.0001))
        self.fusion.pool.copy_(self.network_pool)
        self.fusion.calibrate(self.regional_s(s), a['fc'], a['present'])

    def regularization_loss(self):
        return curvature(self.time_fusion)

    def forward(self, s, fc, present, clinical, time, index):
        raw = self.fusion(self.regional_s(s), fc, present, 'synergy')
        image = (self.dropout(raw)*.3)[index]
        clinical = clinical[index]
        hidden = self.head[0](torch.cat([F.pad(image, (0, 10)), clinical, time], 1))
        years = ((time*self.time_scale+self.time_mean)/12).clamp_min(0)
        shift = response(self.time_fusion, image, clinical, years)
        return self.head[2](self.head[1](hidden+shift)).flatten()
