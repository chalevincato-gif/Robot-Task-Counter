import torch
from torch import nn
from torch.nn import functional as F

def features(v,s,mode):
    xyz=s[:,:3]
    rot=s[:,3:]
    angle=rot.norm(dim=1,keepdim=True)
    x,y,z=(rot/angle.clamp_min(1e-8)).T
    zero=x*0
    skew=torch.stack([zero,-z,y,z,zero,-x,-y,x,zero],1).reshape(-1,3,3)
    matrix=torch.eye(3)+angle.sin()[:,:,None]*skew+(1-angle.cos())[:,:,None]*(skew@skew)
    pose=torch.cat([xyz,matrix[:,:,:2].flatten(1)],1)
    if mode=='pose':return pose
    if mode=='vision':return v
    if mode=='fusion':return torch.cat([pose,v],1)
    return pose

class Detector(nn.Module):
    def __init__(self,mode,arch):
        super().__init__()
        self.mode=mode
        self.arch=arch
        if mode!='vision':self.robot=nn.Sequential(nn.Linear(9 if mode=='pose' else 26,24),nn.LayerNorm(24),nn.SiLU())
        if mode in ('vision','fusion'):self.image=nn.Sequential(nn.Dropout(.35),nn.Linear(1024,24),nn.LayerNorm(24),nn.SiLU())
        width=48 if mode=='fusion' else 24
        if arch=='cnn':
            self.net=nn.Sequential(nn.Conv1d(width,32,5,padding=2),nn.SiLU(),nn.Conv1d(32,32,5,padding=4,dilation=2),nn.SiLU())
        else:self.net=getattr(nn,arch)(width,16,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(64,1))
    def forward(self,x):
        parts=[]
        if self.mode!='vision':parts.append(self.robot(x[:,:,:self.robot[0].in_features]))
        if self.mode in ('vision','fusion'):parts.append(self.image(x[:,:,-1024:]))
        z=torch.cat(parts,2)
        h=self.net(z.transpose(1,2)).transpose(1,2) if self.arch=='cnn' else self.net(z)[0]
        mid=h.size(1)//2
        return self.head(torch.cat([h[:,mid-1:mid+1].mean(1),h.mean(1)],1)).flatten()

class VisualChange(nn.Module):
    """Project a shared set of local and contextual changes, independent of state."""

    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(512, 16, bias=False),
            nn.LayerNorm(16),
            nn.SiLU(),
        )
        self.compress = nn.Sequential(nn.Linear(35, 24), nn.LayerNorm(24), nn.SiLU())

    def forward(self, frames):
        # Overlapping time comparisons must see the same dropped channels.
        channel_mask = nn.functional.dropout(
            torch.ones_like(frames[:, :1]), p=0.25, training=self.training
        )
        adjacent = torch.diff(frames, dim=1, prepend=frames[:, :1])
        before = frames[:, :5].mean(1, keepdim=True)
        after = frames[:, -5:].mean(1, keepdim=True)
        displacement = after - before
        relative = frames - before
        energy = torch.stack(
            [a.square().mean(-1) for a in (adjacent, relative, frames - after)], dim=-1
        ).log1p()
        delta = self.project(adjacent * channel_mask)
        context = self.project(displacement * channel_mask).expand_as(delta)
        return self.compress(torch.cat([delta, context, energy], dim=2))

class Temporal(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gru = nn.GRU(width, 16, batch_first=True, bidirectional=True)

    def forward(self, values):
        sequence = self.gru(values)[0]
        mid = sequence.size(1) // 2
        return torch.cat(
            [sequence[:, mid - 1:mid + 1].mean(1), sequence.mean(1)], dim=1
        )

def classifier():
    return nn.Sequential(nn.Dropout(0.2), nn.Linear(64, 1))

class Net(nn.Module):
    """Input order: optional standardized state, then standardized ResNet18 frames."""

    def __init__(self, state_dim: int, mode: str):
        super().__init__()
        if mode not in {'vision', 'early', 'gate', 'late'}:
            raise ValueError(f'Unknown fusion setting {mode}')
        if state_dim < 0 or (state_dim == 0) != (mode == 'vision'):
            raise ValueError('Vision uses zero state channels; fusion requires state.')
        self.mode = mode
        self.state_dim = state_dim
        if state_dim:
            self.state = nn.Sequential(
                nn.Linear(state_dim, 24), nn.LayerNorm(24), nn.SiLU()
            )
        self.visual = VisualChange()
        self.temporal = Temporal(48 if mode == 'early' else 24)
        self.head = classifier()
        if mode in {'gate', 'late'}:
            self.visual_temporal = Temporal(24)
            self.visual_head = classifier()
        if mode == 'gate':
            self.gate = nn.Linear(128, 1)
            # Start near a state-heavy mixture, without hard disabling either modality.
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.state_dim + 512:
            raise ValueError('Check state width and the final 512 ResNet channels.')
        visual = self.visual(x[:, :, -512:])
        if self.mode == 'vision':
            return self.head(self.temporal(visual)).flatten()
        state = self.state(x[:, :, :self.state_dim])
        if self.mode == 'early':
            return self.head(self.temporal(torch.cat([state, visual], dim=2))).flatten()
        s = self.temporal(state)
        v = self.visual_temporal(visual)
        state_logit = self.head(s)
        image_logit = self.visual_head(v)
        if self.mode == 'late':
            return ((state_logit + image_logit) * 0.5).flatten()
        image_weight = self.gate(torch.cat([s, v], dim=1)).sigmoid()
        return torch.lerp(state_logit, image_logit, image_weight).flatten()
