import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """
    Rotary Positional Embedding (RoPE)
    Applies rotation to query and key tensors.
    """

    def __init__(self, dim, base=10000):
        
        super().__init__()
        assert dim % 2 == 0, "RoPE dimension must be even"
        self.dim = dim
        self.base = base

        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2).float() / dim)
        )

        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len, device):
        """
        Returns cos and sin matrices for given sequence length
        """
        positions = torch.arange(seq_len, device=device).float()
        freqs = torch.einsum("i,j->ij", positions, self.inv_freq)

        cos = freqs.cos()
        sin = freqs.sin()

        return cos, sin


def rotate_half(x):
    """
    Rotates last dimension pairs. 
    """
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)

def apply_rope(q, k, cos, sin):
    
    # Expand cos/sin to full head_dim
    cos = torch.repeat_interleave(cos, 2, dim=-1)
    sin = torch.repeat_interleave(sin, 2, dim=-1)

    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim)
    sin = sin.unsqueeze(0).unsqueeze(0)

    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)

    return q_rot, k_rot


class MultiHeadAttentionWithRoPE(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x):
        B, T, C = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(seq_len=T, device=x.device)
        q, k = apply_rope(q, k, cos, sin)

        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = attn.softmax(dim=-1)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        return self.out_proj(out)


q1 = torch.randn(1, 1, 10, 64)
k1 = torch.randn(1, 1, 10, 64)

rope = RotaryEmbedding(64)
cos, sin = rope(10, q1.device)

q_rot, k_rot = apply_rope(q1, k1, cos, sin)

# Dot products now encode relative position
attn = (q_rot @ k_rot.transpose(-2, -1))[0,0]
print(attn)


attn_1 = (q_rot @ k_rot.transpose(-2, -1))[0, 0]

cos_shift, sin_shift = rope(seq_len=20, device=q1.device)

q_shift, k_shift = apply_rope(
    q1, k1,
    cos_shift[5:15],  # shift by +5
    sin_shift[5:15]
)

attn_2 = (q_shift @ k_shift.transpose(-2, -1))[0, 0]

print(torch.allclose(attn_1, attn_2, atol=1e-4))
