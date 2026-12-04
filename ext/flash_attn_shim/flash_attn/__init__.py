"""Minimal pure-PyTorch stand-in for the flash_attn API used by Kimi-Audio (no CUDA build on Blackwell).

Layouts follow flash-attn: q/k/v [B, S, H, D] (dense) or [total, H, D] (varlen with cu_seqlens).
Numerically equivalent (SDPA), only slower.
"""
import torch
import torch.nn.functional as F

__version__ = "2.7.4.post1-sdpa-shim"


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kw):
    Sq, Sk = q.shape[1], k.shape[1]
    mask, is_causal = None, False
    if causal and Sq == Sk:
        is_causal = True
    elif causal and Sq > 1:
        # flash-attn aligns the causal mask to the bottom-right corner (KV-cache decoding)
        i = torch.arange(Sq, device=q.device)[:, None]
        j = torch.arange(Sk, device=q.device)[None, :]
        mask = j <= i + (Sk - Sq)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                       attn_mask=mask, dropout_p=dropout_p, is_causal=is_causal,
                                       scale=softmax_scale, enable_gqa=k.shape[2] != q.shape[2])
    return o.transpose(1, 2)


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False, **kw):
    return flash_attn_func(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], dropout_p, softmax_scale, causal)


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None,
                           dropout_p=0.0, softmax_scale=None, causal=False, **kw):
    outs = []
    cq, ck = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for i in range(len(cq) - 1):
        qi, ki, vi = q[cq[i]:cq[i + 1]], k[ck[i]:ck[i + 1]], v[ck[i]:ck[i + 1]]
        o = flash_attn_func(qi[None], ki[None], vi[None], dropout_p, softmax_scale, causal)[0]
        outs.append(o)
    return torch.cat(outs, 0)


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen=None, dropout_p=0.0, softmax_scale=None,
                                     causal=False, **kw):
    return flash_attn_varlen_func(qkv[:, 0], qkv[:, 1], qkv[:, 2], cu_seqlens, cu_seqlens, max_seqlen,
                                  max_seqlen, dropout_p, softmax_scale, causal)
