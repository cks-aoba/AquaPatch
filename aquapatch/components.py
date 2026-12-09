import torch
import torch.nn.functional as F
from torch import nn, Tensor

class CausalDepthwiseTCNBlock(nn.Module):
    """Residual causal depthwise-separable TCN block used by AquaPatch."""

    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        self.channels = int(channels)
        self.dilation = int(dilation)
        self.left_padding = 2 * self.dilation
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            groups=channels,
            dilation=dilation,
            bias=True,
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1, bias=True)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: Tensor) -> Tensor:
        # Keep the training graph byte-for-byte on the original native
        # replicate-padding kernel.  In eval/deployment mode, spelling the
        # same left replication as expand+cat removes the padding operator
        # dispatch overhead on the fixed small CPU graph.  The values are
        # exactly identical for this causal padding pattern; the branch is
        # deliberately inference-only so optimizer dynamics are unchanged.
        if self.training:
            value = F.pad(x, (self.left_padding, 0), mode="replicate")
        else:
            left = x[..., :1].expand(-1, -1, self.left_padding)
            value = torch.cat((left, x), dim=-1)
        value = self.depthwise(value)
        value = self.pointwise(value)
        value = F.silu(value)
        value = self.dropout(value)
        return x + value


class SmallTargetHead(nn.Module):
    def __init__(self, in_features: int = 36):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 12)
        self.fc2 = nn.Linear(12, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.silu(self.fc1(x))).squeeze(-1)


class Branch(nn.Module):
    def __init__(self,width,patch,stride,dilations,ordered,dropout):
        super().__init__()
        self.width,self.patch,self.stride,self.ordered=width,patch,stride,ordered
        self.embedding=nn.Linear(patch,width)
        self.tcn=nn.ModuleList([CausalDepthwiseTCNBlock(width,d,dropout) for d in dilations])
        self.summary=nn.Linear((4 if ordered else 2)*width,width)

    def forward(self,x,embedding):
        patches=x.unfold(1,self.patch,self.stride).permute(0,2,1,3)
        value=self.embedding(patches)+embedding[None,:,None,:]
        b,c,n,d=value.shape
        value=value.reshape(b*c,n,d).transpose(1,2)
        for block in self.tcn:value=block(value)
        value=value.transpose(1,2).reshape(b,c,n,d)
        summaries=[value[:,:,-1]]
        if self.ordered:
            summaries += [part.mean(2) for part in torch.tensor_split(value,3,dim=2)]
        else:summaries += [value.mean(2)]
        return self.summary(torch.cat(summaries,dim=-1))

def coarse_history(x):
    if x.shape[1]%6:raise ValueError('History must be divisible by six')
    return x.reshape(x.shape[0],x.shape[1]//6,6,x.shape[2]).mean(2)
