"""Native dense decoder, random initialization only; no pretrained loader.

The 496,051,200-parameter default is a development architecture, not a release.
No KV cache or production training/checkpoint runner is provided here.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class NativeConfig:
    vocab_size: int = 32768
    hidden_size: int = 1024
    intermediate_size: int = 3328
    num_layers: int = 36
    num_heads: int = 16
    max_context: int = 32768
    rope_theta: float = 1000000.0
    norm_eps: float = 1e-6
    init_std: float = 0.02

    num_kv_heads: int | None = None

    def __post_init__(self):
        dims=(self.vocab_size,self.hidden_size,self.intermediate_size,self.num_layers,self.num_heads,self.max_context)
        if any(type(x) is not int or x <= 0 for x in dims):
            raise ValueError('positive integer dimensions required')
        if self.num_kv_heads is None:
            # Keep the head layout of older small development configurations.
            kv_heads = 4 if self.num_heads == 16 else self.num_heads
            object.__setattr__(self, 'num_kv_heads', kv_heads)
        if (type(self.num_kv_heads) is not int or self.num_kv_heads <= 0
                or self.num_heads % self.num_kv_heads):
            raise ValueError('KV heads must be a positive divisor of query heads')
        if self.hidden_size % self.num_heads or (self.hidden_size//self.num_heads)%2:
            raise ValueError('even head dimension and divisible hidden size required')
        if any(not math.isfinite(x) or x <= 0 for x in (self.rope_theta,self.norm_eps,self.init_std)):
            raise ValueError('positive finite numeric parameters required')

    def parameter_count(self):
        d=self.hidden_size; f=self.intermediate_size
        kv_width = self.num_kv_heads * (d // self.num_heads)
        attention = 2 * d * (d + kv_width)
        return self.vocab_size * d + self.num_layers * (attention + 3 * d * f + 2 * d) + d


class RMSNorm(nn.Module):
    def __init__(self,width,eps):
        super().__init__(); self.weight=nn.Parameter(torch.ones(width));self.eps=eps

    def forward(self,x):
        value=x.float()
        return (value*torch.rsqrt(value.square().mean(-1,keepdim=True)+self.eps)).to(x.dtype)*self.weight


def rotary(x,theta):
    """Rotate adjacent feature pairs using absolute positions starting at zero."""
    t=x.shape[-2];dim=x.shape[-1]
    inv=theta**(-torch.arange(0,dim,2,device=x.device,dtype=torch.float32)/dim)
    angle=torch.arange(t,device=x.device,dtype=torch.float32)[:,None]*inv[None,:]
    cosine=angle.cos().to(x.dtype);sine=angle.sin().to(x.dtype)
    even=x[...,0::2];odd=x[...,1::2]
    return torch.stack((even*cosine-odd*sine,even*sine+odd*cosine),dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); self.config=c
        d=c.hidden_size;f=c.intermediate_size
        self.norm1=RMSNorm(d,c.norm_eps);self.norm2=RMSNorm(d,c.norm_eps)
        kv_width = c.num_kv_heads * (d // c.num_heads)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv_width, bias=False)
        self.v = nn.Linear(d, kv_width, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gate=nn.Linear(d,f,bias=False);self.up=nn.Linear(d,f,bias=False);self.down=nn.Linear(f,d,bias=False)

    def forward(self,x):
        b,t,d=x.shape;c=self.config
        z=self.norm1(x)
        head_dim = d // c.num_heads

        def heads(projection, count):
            return projection(z).view(b, t, count, head_dim).transpose(1, 2)

        q = rotary(heads(self.q, c.num_heads), c.rope_theta)
        k = rotary(heads(self.k, c.num_kv_heads), c.rope_theta)
        v = heads(self.v, c.num_kv_heads)
        value = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=c.num_heads != c.num_kv_heads,
        )
        x=x+self.o(value.transpose(1,2).contiguous().view(b,t,d))
        z=self.norm2(x)
        return x+self.down(F.silu(self.gate(z))*self.up(z))


class NativeLM(nn.Module):
    def __init__(self,config=None):
        super().__init__();self.config=config or NativeConfig();c=self.config
        self.embedding=nn.Embedding(c.vocab_size,c.hidden_size)
        self.layers=nn.ModuleList(Block(c) for _ in range(c.num_layers))
        self.final_norm=RMSNorm(c.hidden_size,c.norm_eps)
        self.output=nn.Linear(c.hidden_size,c.vocab_size,bias=False)
        # Initialize each unique matrix once; bind the output only afterwards.
        nn.init.normal_(self.embedding.weight,mean=0,std=c.init_std)
        for layer in self.layers:
            for module in layer.modules():
                if isinstance(module,nn.Linear):
                    std=c.init_std/math.sqrt(2*c.num_layers) if module in (layer.o,layer.down) else c.init_std
                    nn.init.normal_(module.weight,mean=0,std=std)
        self.output.weight=self.embedding.weight

    def forward(self,input_ids):
        if input_ids.ndim!=2 or input_ids.shape[1]<1 or input_ids.shape[1]>self.config.max_context:
            raise ValueError('expected nonempty batch x sequence within context')
        if input_ids.dtype!=torch.long: raise ValueError('int64 token IDs required')
        x=self.embedding(input_ids)
        for layer in self.layers: x=layer(x)
        return self.output(self.final_norm(x))

    def loss(self,input_ids):
        if input_ids.shape[1]<2: raise ValueError('next-token loss requires at least2 tokens')
        logits=self(input_ids[:,:-1])
        return F.cross_entropy(logits.float().reshape(-1,self.config.vocab_size),input_ids[:,1:].reshape(-1))
