import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import Optional, Sequence
from typing_extensions import Literal

# ==============================================================================
# 0. Registry Compatibility
# ==============================================================================
try:
    from basicsr.utils.registry import ARCH_REGISTRY
except ImportError:
    class MockRegistry:
        def register(self):
            def decorator(cls):
                return cls

            return decorator

    ARCH_REGISTRY = MockRegistry()

ATTN_TYPE = Literal['Naive', 'SDPA', 'Flex']


# ==============================================================================
# 1. Basic Auxiliary Functions
# ==============================================================================

def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    """
    Channel shuffle: Promotes information exchange between different groups.
    """
    batchsize, num_channels, height, width = x.data.size()
    channels_per_group = num_channels // groups

    # reshape -> transpose -> flatten
    x = x.view(batchsize, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batchsize, -1, height, width)
    return x


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    score = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
    score = score + bias
    score = F.softmax(score, dim=-1)
    out = score @ v
    return out


def apply_rpe(table: torch.Tensor, window_size: int):
    def bias_mod(score: torch.Tensor, b: int, h: int, q_idx: int, kv_idx: int):
        q_h = q_idx // window_size
        q_w = q_idx % window_size
        k_h = kv_idx // window_size
        k_w = kv_idx % window_size
        rel_h = k_h - q_h + window_size - 1
        rel_w = k_w - q_w + window_size - 1
        rel_idx = rel_h * (2 * window_size - 1) + rel_w
        return score + table[h, rel_idx]

    return bias_mod


def feat_to_win(x: torch.Tensor, window_size: Sequence[int], heads: int):
    return rearrange(
        x, 'b (qkv heads c) (h wh) (w ww) -> qkv (b h w) heads (wh ww) c',
        heads=heads, wh=window_size[0], ww=window_size[1], qkv=3
    )


def win_to_feat(x, window_size: Sequence[int], h_div: int, w_div: int):
    return rearrange(
        x, '(b h w) heads (wh ww) c -> b (heads c) (h wh) (w ww)',
        h=h_div, w=w_div, wh=window_size[0], ww=window_size[1]
    )


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            if self.training:
                return F.layer_norm(x.permute(0, 2, 3, 1).contiguous(), self.normalized_shape, self.weight,
                                    self.bias, self.eps).permute(0, 3, 1, 2).contiguous()
            else:
                return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias,
                                    self.eps).permute(0, 3, 1, 2)


# ==============================================================================
# Multi-Scale RepDWConv (Supports 7x7, 5x5, 3x3, 1x1 in parallel)
# ==============================================================================

class RepDWConv(nn.Module):
    """
    Enhanced re-parameterized depthwise convolution.
    Training: Main large kernel + parallel small kernels (7, 5, 3, 1).
    Inference: Fused into a single large kernel.
    """

    def __init__(self, channels, kernel_size):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.deploy = False

        # 1. Main branch: Large kernel DW convolution
        self.large_conv = nn.Conv2d(
            channels, channels, kernel_size,
            padding=kernel_size // 2, groups=channels, bias=False
        )

        # 2. Auxiliary branches
        self.aux_kernels = nn.ModuleList()
        self.aux_sizes = []

        candidates = [7, 5, 3, 1]

        # Add corresponding auxiliary branches if kernel_size is larger
        for k in candidates:
            if kernel_size > k:
                self.aux_sizes.append(k)
                self.aux_kernels.append(
                    nn.Conv2d(channels, channels, k,
                              padding=k // 2, groups=channels, bias=False)
                )

    def forward(self, x):
        if self.deploy:
            return self.large_conv(x)
        else:
            # Training: Main kernel output + all auxiliary kernel outputs
            out = self.large_conv(x)
            for aux_conv in self.aux_kernels:
                out = out + aux_conv(x)
            return out

    def switch_to_deploy(self):
        """Core fusion logic: Pad and merge all small kernels into the center of the large kernel."""
        if self.deploy:
            return

        w_large = self.large_conv.weight.data

        # Traverse and fuse all auxiliary kernels
        for aux_conv, k_size in zip(self.aux_kernels, self.aux_sizes):
            w_aux = aux_conv.weight.data

            # Calculate required padding
            pad_p = (self.kernel_size - k_size) // 2

            # F.pad format: (left, right, top, bottom)
            w_aux_padded = F.pad(w_aux, (pad_p, pad_p, pad_p, pad_p), "constant", 0)

            # Accumulate into main kernel weights
            w_large.add_(w_aux_padded)

        self.large_conv.weight.data.copy_(w_large)

        # Delete auxiliary branches to free memory
        del self.aux_kernels
        self.deploy = True


# ==============================================================================
# 2. Core Module: PMConvAttn (Integrated with Channel Shuffle)
# ==============================================================================

class PMConvAttn(nn.Module):
    def __init__(self,
                 pdim: int,
                 kernel_size: int = 13,
                 layer_idx: int = 0,
                 total_layers: int = 15,
                 gamma_max: float = 0.70,
                 gamma_min: float = 0.30):
        super().__init__()
        self.pdim = pdim
        self.lk_size = kernel_size
        self.deploy = False

        self.lk_conv = RepDWConv(pdim, kernel_size)

        # === Linear Decay Mask Propagation (LDMP) ===
        if total_layers > 1:
            denom = max(total_layers - 1, 1)
            t = layer_idx / denom
            gamma_val = gamma_max - (gamma_max - gamma_min) * t
        else:
            gamma_val = gamma_min
        self.register_buffer('gamma', torch.tensor(gamma_val))

        # === Multi-Scale Structure Gating ===
        self.proj_in = nn.Conv2d(pdim, pdim, 1)
        self.local_dv = nn.Conv2d(pdim, pdim, 3, 1, 1, groups=pdim)
        self.context_dv = nn.Conv2d(pdim, pdim, 3, 1, padding=3, dilation=3, groups=pdim)
        self.act = nn.GELU()
        self.proj_out = nn.Conv2d(pdim, pdim, 1)

        self.focus_scale = nn.Parameter(torch.ones(1, pdim, 1, 1) * 0.1)

    def forward(self, x: torch.Tensor, prev_mask: Optional[torch.Tensor] = None) -> tuple:
        # === Partial Channel Strategy (PCS) ===
        x1, x2 = torch.split(x, [self.pdim, x.shape[1] - self.pdim], dim=1)

        # 1. Value Extraction (RepDWConv)
        x1_value = self.lk_conv(x1)

        # 2. Mask Generation
        gate_feat = self.proj_in(x1)
        local_info = self.local_dv(gate_feat)
        struct_info = self.context_dv(gate_feat)
        gate_feat = self.act(local_info + struct_info)
        gate_logit = self.proj_out(gate_feat)
        current_mask = torch.sigmoid(gate_logit * self.focus_scale)

        # 3. Linear Decay Mask Propagation (LDMP)
        if prev_mask is not None:
            final_mask = self.gamma * prev_mask + (1 - self.gamma) * current_mask
        else:
            final_mask = current_mask

        # 4. Modulation
        x1_out = x1_value * final_mask

        # 5. Concatenation
        x = torch.cat([x1_out, x2], dim=1)

        # Perform physical shuffle only during training
        if not self.deploy:
            shuffle_groups = x.shape[1] // self.pdim
            x = channel_shuffle(x, groups=shuffle_groups)

        return x, final_mask

    def extra_repr(self):
        return (f'pdim={self.pdim}, kernel_size={self.lk_size}, '
                f'gamma={self.gamma.item():.4f}, type=PMCA_Rep_Shuffle_Dynamic')


# ==============================================================================
# 3. Auxiliary Modules (Wrapper & Adapter)
# ==============================================================================

class MaskGuidanceAdapter(nn.Module):
    def __init__(self, pdim: int, dim: int):
        super().__init__()
        self.adapter = nn.Conv2d(pdim, dim, 1, 1, 0)
        nn.init.zeros_(self.adapter.weight)
        nn.init.constant_(self.adapter.bias, 0)

    def forward(self, x: torch.Tensor, prev_mask: torch.Tensor) -> torch.Tensor:
        mod_factor = torch.sigmoid(self.adapter(prev_mask))
        return x * (1 + mod_factor)


class PMCAWrapper(nn.Module):
    def __init__(self, dim: int, pdim: int, kernel_size: int = 13,
                 layer_idx: int = 0, total_layers: int = 15):
        super().__init__()
        self.pmca = PMConvAttn(pdim, kernel_size,
                               layer_idx=layer_idx,
                               total_layers=total_layers)
        self.aggr = nn.Conv2d(dim, dim, 1, 1, 0)

    def forward(self, x: torch.Tensor, prev_mask: Optional[torch.Tensor] = None) -> tuple:
        x_att, new_mask = self.pmca(x, prev_mask)
        x = self.aggr(x_att)
        return x, new_mask

    def switch_to_deploy(self):
        """Absorb shuffle into the 1x1 convolution weights during deployment."""
        if getattr(self.pmca, 'deploy', False):
            return

        w = self.aggr.weight.data
        dim = w.shape[1]
        groups = dim // self.pmca.pdim

        idx = torch.arange(dim, dtype=torch.long)
        dummy_idx = idx.view(1, dim, 1, 1)
        shuffled_idx = channel_shuffle(dummy_idx, groups).view(-1)

        w_new = torch.zeros_like(w)
        w_new[:, shuffled_idx, :, :] = w

        self.aggr.weight.data = w_new
        self.pmca.deploy = True


class ConvFFN(nn.Module):
    def __init__(self, dim: int, kernel_size: int, exp_ratio: int):
        super().__init__()
        self.proj = nn.Conv2d(dim, int(dim * exp_ratio), 1, 1, 0)
        self.dwc = nn.Conv2d(int(dim * exp_ratio), int(dim * exp_ratio), kernel_size, 1, kernel_size // 2,
                             groups=int(dim * exp_ratio))
        self.aggr = nn.Conv2d(int(dim * exp_ratio), dim, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.proj(x))
        x = F.gelu(self.dwc(x)) + x
        x = self.aggr(x)
        return x


class WindowAttention(nn.Module):
    def __init__(self, dim: int, window_size: int, num_heads: int, attn_func=None, attn_type: ATTN_TYPE = 'Flex'):
        super().__init__()
        self.dim = dim
        self.window_size = (window_size, window_size) if isinstance(window_size, int) else window_size
        self.num_heads = num_heads
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1, 1, 0)
        self.to_out = nn.Conv2d(dim, dim, 1, 1, 0)
        self.attn_type = attn_type
        self.attn_func = attn_func
        self.relative_position_bias = nn.Parameter(
            torch.randn(num_heads, (2 * self.window_size[0] - 1) * (2 * self.window_size[1] - 1)).to(
                torch.float32) * 0.001
        )
        if self.attn_type == 'Flex':
            self.get_rpe = apply_rpe(self.relative_position_bias, self.window_size[0])
        else:
            self.rpe_idxs = self.create_table_idxs(self.window_size[0], num_heads)

    @staticmethod
    def create_table_idxs(window_size: int, heads: int):
        idxs_window = []
        for head in range(heads):
            for h in range(window_size ** 2):
                for w in range(window_size ** 2):
                    q_h, q_w = h // window_size, h % window_size
                    k_h, k_w = w // window_size, w % window_size
                    rel_h, rel_w = k_h - q_h + window_size - 1, k_w - q_w + window_size - 1
                    rel_idx = rel_h * (2 * window_size - 1) + rel_w
                    idxs_window.append((head, rel_idx))
        idxs = torch.tensor(idxs_window, dtype=torch.long, requires_grad=False)
        return idxs

    def pad_to_win(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        pad_h = (self.window_size[0] - h % self.window_size[0]) % self.window_size[0]
        pad_w = (self.window_size[1] - w % self.window_size[1]) % self.window_size[1]
        x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x = self.pad_to_win(x, h, w)
        h_div, w_div = x.shape[2] // self.window_size[0], x.shape[3] // self.window_size[1]
        qkv = self.to_qkv(x)
        dtype = qkv.dtype
        qkv = feat_to_win(qkv, self.window_size, self.num_heads)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.attn_type == 'Flex':
            out = self.attn_func(q, k, v, score_mod=self.get_rpe)
        elif self.attn_type == 'SDPA':
            bias = self.relative_position_bias[self.rpe_idxs[:, 0], self.rpe_idxs[:, 1]]
            bias = bias.reshape(1, self.num_heads, self.window_size[0] * self.window_size[1],
                                self.window_size[0] * self.window_size[1])
            try:
                from torch.nn.attention import SDPBackend, sdpa_kernel
                with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
                    out = self.attn_func(q, k, v, attn_mask=bias, is_causal=False)
            except ImportError:
                out = self.attn_func(q, k, v, attn_mask=bias, is_causal=False)
        elif self.attn_type == 'Naive':
            bias = self.relative_position_bias[self.rpe_idxs[:, 0], self.rpe_idxs[:, 1]]
            bias = bias.reshape(1, self.num_heads, self.window_size[0] * self.window_size[1],
                                self.window_size[0] * self.window_size[1])
            out = self.attn_func(q, k, v, bias)
        else:
            raise NotImplementedError(f'Attention type {self.attn_type} is not supported.')

        out = win_to_feat(out, self.window_size, h_div, w_div)
        out = self.to_out(out.to(dtype)[:, :, :h, :w])
        return out


# ==============================================================================
# 4. TGCB: Transformer-Guided Convolutional Block
# ==============================================================================

class TGCB(nn.Module):
    def __init__(self, dim: int, pdim: int, conv_blocks: int,
                 kernel_size: int, window_size: int, num_heads: int, exp_ratio: int,
                 attn_func=None, attn_type: ATTN_TYPE = 'Flex', use_ln: bool = False,
                 block_idx: int = 0,
                 total_conv_layers: int = 15):
        super().__init__()
        is_first_block = (block_idx == 0)
        self.ln_proj = LayerNorm(dim)
        self.proj = ConvFFN(dim, 3, 2)

        if not is_first_block:
            self.mask_guidance = MaskGuidanceAdapter(pdim, dim)
        else:
            self.mask_guidance = None

        self.ln_attn = LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads, attn_func, attn_type)

        self.lns = nn.ModuleList([LayerNorm(dim) if use_ln else nn.Identity() for _ in range(conv_blocks)])
        self.pconvs = nn.ModuleList()

        for i in range(conv_blocks):
            current_global_idx = block_idx * conv_blocks + i
            self.pconvs.append(
                PMCAWrapper(dim, pdim, kernel_size,
                            layer_idx=current_global_idx,
                            total_layers=total_conv_layers)
            )

        self.convffns = nn.ModuleList([ConvFFN(dim, 3, exp_ratio) for _ in range(conv_blocks)])
        self.ln_out = LayerNorm(dim)
        self.conv_out = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x: torch.Tensor, prev_mask: Optional[torch.Tensor] = None) -> tuple:
        skip = x
        x = self.ln_proj(x)
        x = self.proj(x)

        if prev_mask is not None and self.mask_guidance is not None:
            x_guided = self.mask_guidance(x, prev_mask)
            x = x + self.attn(self.ln_attn(x_guided))
        else:
            x = x + self.attn(self.ln_attn(x))

        current_mask = prev_mask

        for ln, pconv, convffn in zip(self.lns, self.pconvs, self.convffns):
            x_ffn = convffn(ln(x))
            x_attn, current_mask = pconv(x_ffn, prev_mask=current_mask)
            x = x + x_attn

        x = self.conv_out(self.ln_out(x))
        return x + skip, current_mask


# ==============================================================================
# 5. Main Class: TG_PMCA
# ==============================================================================

@ARCH_REGISTRY.register()
class TG_PMCA(nn.Module):
    def __init__(self, dim: int, pdim: int, kernel_size: int,
                 n_blocks: int, conv_blocks: int, window_size: int, num_heads: int,
                 upscaling_factor: int, exp_ratio: int = 2, attn_type: ATTN_TYPE = 'Naive',
                 use_ln: bool = False):
        super().__init__()

        if attn_type == 'Naive':
            attn_func = attention
        elif attn_type == 'SDPA':
            attn_func = F.scaled_dot_product_attention
        elif attn_type == 'Flex':
            try:
                from torch.nn.attention.flex_attention import flex_attention
                attn_func = torch.compile(flex_attention, dynamic=True)
            except ImportError:
                attn_func = attention
        else:
            raise NotImplementedError(f'Attention type {attn_type} is not supported.')

        self.proj = nn.Conv2d(3, dim, 3, 1, 1)

        total_conv_layers = n_blocks * conv_blocks

        self.blocks = nn.ModuleList([
            TGCB(dim, pdim, conv_blocks,
                 kernel_size, window_size, num_heads, exp_ratio,
                 attn_func, attn_type, use_ln=use_ln,
                 block_idx=i,
                 total_conv_layers=total_conv_layers) for i in range(n_blocks)
        ])

        self.last = nn.Conv2d(dim, dim, 3, 1, 1)
        self.to_img = nn.Conv2d(dim, 3 * upscaling_factor ** 2, 3, 1, 1)
        self.upscaling_factor = upscaling_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.proj(x)
        skip = feat

        current_mask = None
        for block in self.blocks:
            feat, current_mask = block(feat, prev_mask=current_mask)

        feat = self.last(feat) + skip
        x = self.to_img(feat) + torch.repeat_interleave(x, self.upscaling_factor ** 2, dim=1)
        x = F.pixel_shuffle(x, self.upscaling_factor)
        return x

    def switch_to_deploy(self):
        """
        [Crucial] Must be called before inference!
        Fuses multi-branch (13+7+5+3+1) into a single branch (13) and absorbs channel shuffles.
        This operation clears memory and accelerates inference.
        """
        print("Switching to deployment mode (fusing re-param weights)...")
        for m in self.modules():
            if isinstance(m, RepDWConv):
                m.switch_to_deploy()
            if isinstance(m, PMCAWrapper):
                m.switch_to_deploy()
        print("Switch finished. Aux branches & Channel Shuffles fused.")
