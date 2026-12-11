"""Phoenix pilot decoder with explicit context limits and compact KV cache.

Same parameter names as V1; mathematical changes must pass cache equivalence tests.
This is a research pilot, not a novel-architecture claim.
"""
import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        inverse = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * inverse).to(x.dtype) * self.weight


def rope(q, k, offset, theta):
    dim = q.shape[-1]
    frequencies = 1.0 / theta ** (torch.arange(0, dim, 2, device=q.device).float() / dim)
    positions = torch.arange(offset, offset + q.shape[-2], device=q.device).float()
    angles = torch.outer(positions, frequencies)
    angles = torch.cat((angles, angles), -1)[None, None]
    def rotate(x):
        first, second = x.chunk(2, -1)
        return x * angles.cos().to(x.dtype) + torch.cat((-second, first), -1) * angles.sin().to(x.dtype)
    return rotate(q), rotate(k)


class GQAAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, heads, kv = cfg['d_model'], cfg['n_heads'], cfg['n_kv_heads']
        if d % heads or heads % kv or (d // heads) % 2:
            raise ValueError('Dimensiones de atención/RoPE incompatibles')
        self.head_dim, self.n_heads, self.n_kv_heads = d // heads, heads, kv
        self.groups, self.rope_theta = heads // kv, cfg['rope_theta']
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, past=None, use_cache=False):
        b, t, d = x.shape
        q = self.q_proj(x).view(b,t,self.n_heads,self.head_dim).transpose(1,2)
        k = self.k_proj(x).view(b,t,self.n_kv_heads,self.head_dim).transpose(1,2)
        v = self.v_proj(x).view(b,t,self.n_kv_heads,self.head_dim).transpose(1,2)
        offset = 0 if past is None else past[0].shape[-2]
        q,k = rope(q,k,offset,self.rope_theta)
        if past is not None:
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
        cache = (k, v) if use_cache else None  # store only compact KV heads
        # Portable fallback: expand for SDPA. Kernel-level grouped attention is future work.
        keys = k.repeat_interleave(self.groups,dim=1)
        values = v.repeat_interleave(self.groups,dim=1)
        if offset == 0:
            out = F.scaled_dot_product_attention(q,keys,values,is_causal=True)
        else:
            # SDPA is_causal=True alone would incorrectly align a one-token query at index 0.
            qpos = torch.arange(offset,offset+t,device=x.device)[:,None]
            kpos = torch.arange(k.shape[-2],device=x.device)[None,:]
            out = F.scaled_dot_product_attention(q,keys,values,attn_mask=kpos <= qpos)
        return self.o_proj(out.transpose(1,2).contiguous().view(b,t,d)), cache


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d,h = cfg['d_model'],cfg['intermediate_size']
        self.gate = nn.Linear(d,h,bias=False)
        self.up = nn.Linear(d,h,bias=False)
        self.down = nn.Linear(h,d,bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x))*self.up(x))


class PhoenixBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg['d_model'],cfg['norm_eps'])
        self.ffn_norm = RMSNorm(cfg['d_model'],cfg['norm_eps'])
        self.attention = GQAAttention(cfg)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, past=None, use_cache=False):
        out,cache = self.attention(self.attn_norm(x),past,use_cache)
        x = x + out
        return x + self.mlp(self.ffn_norm(x)), cache


class PhoenixAI(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self.tok_embeddings = nn.Embedding(cfg['vocab_size'],cfg['d_model'])
        self.layers = nn.ModuleList([PhoenixBlock(cfg) for _ in range(cfg['n_layers'])])
        self.norm = RMSNorm(cfg['d_model'],cfg['norm_eps'])
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module,(nn.Linear,nn.Embedding)):
            nn.init.normal_(module.weight,mean=0.0,std=0.02)

    def forward(self, input_ids, labels=None, past_key_values=None, use_cache=False, last_only=False):
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError('Se esperan IDs [batch, longitud positiva]')
        if past_key_values is not None and len(past_key_values) != len(self.layers):
            raise ValueError('Número incorrecto de capas en caché')
        offset = 0 if past_key_values is None else past_key_values[0][0].shape[-2]
        if offset + input_ids.shape[-1] > self.cfg['max_seq_len']:
            raise ValueError('Se excedió el contexto entrenado')
        if labels is not None and (last_only or past_key_values is not None):
            raise ValueError('Labels requieren secuencia completa sin last_only')
        x = self.tok_embeddings(input_ids)
        caches=[]
        for i,layer in enumerate(self.layers):
            x,cache = layer(x, None if past_key_values is None else past_key_values[i],use_cache)
            if use_cache:
                caches.append(cache)
        x = self.norm(x[:, -1:] if last_only else x)
        logits = F.linear(x,self.tok_embeddings.weight)
        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError('Labels deben venir desplazadas un token y tener la forma de input_ids')
            loss = F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),labels.reshape(-1),ignore_index=-100)
        return dict(logits=logits,loss=loss,past_key_values=caches if use_cache else None)


def smoke_test():
    """Tiny CPU check; no Drive data, pretrained weights or GPU required."""
    torch.manual_seed(9)
    cfg=dict(vocab_size=300,d_model=32,n_layers=2,n_heads=4,n_kv_heads=2,
             intermediate_size=64,max_seq_len=32,norm_eps=1e-5,rope_theta=10000.)
    model=PhoenixAI(cfg).eval()
    x=torch.randint(0,300,(1,12))
    with torch.inference_mode():
        full=model(x)['logits']
        prefix=model(x[:,:8],use_cache=True)
        suffix=model(x[:,8:],past_key_values=prefix['past_key_values'],use_cache=True)
        torch.testing.assert_close(suffix['logits'],full[:,8:],atol=1e-5,rtol=1e-4)
        prefix=model(x[:,:-1],use_cache=True)
        last=model(x[:,-1:],past_key_values=prefix['past_key_values'],use_cache=True,last_only=True)
        torch.testing.assert_close(last['logits'],full[:,-1:],atol=1e-5,rtol=1e-4)
        changed=x.clone(); changed[:,-1]=(changed[:,-1]+1)%300
        torch.testing.assert_close(model(changed)['logits'][:,:-1],full[:,:-1],atol=1e-5,rtol=1e-4)
    model.train()
    loss=model(x[:,:-1],labels=x[:,1:])['loss']
    loss.backward()
    if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise AssertionError('Gradientes no finitos')
    print('PASS: causalidad, caché de un token y bloques, pérdida y backprop en CPU.')
    return True
