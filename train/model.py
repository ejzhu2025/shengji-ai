"""
升级 Play Policy Network

架构: MLP with residual blocks
输入: STATE_DIM (351)
输出: ACTION_DIM (54) logits — 每种牌型"是否打出"

推理时结合 action_mask 和规则引擎选合法牌。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from train.encoder import STATE_DIM, ACTION_DIM


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x):
        return F.gelu(x + self.net(x))


class PlayNet(nn.Module):
    """出牌策略网络"""

    def __init__(self, hidden: int = 512, n_blocks: int = 4, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(STATE_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(hidden, ACTION_DIM)
        self.value_head = nn.Linear(hidden, 1)

    def _backbone(self, state: torch.Tensor) -> torch.Tensor:
        x = self.embed(state)
        for blk in self.blocks:
            x = blk(x)
        return x

    def forward(self, state: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        state: (B, STATE_DIM)
        mask:  (B, ACTION_DIM) binary, 1=legal card type in hand
        returns: (B, ACTION_DIM) logits  (masked: illegal = -1e9)
        """
        x = self._backbone(state)
        logits = self.head(x)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, -1e9)
        return logits

    def forward_all(self, state: torch.Tensor,
                    mask: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        """一次前向：同时返回 logits 和 value estimate。
        returns: (logits (B, ACTION_DIM), value (B,))
        """
        x = self._backbone(state)
        logits = self.head(x)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, -1e9)
        value = self.value_head(x).squeeze(-1)
        return logits, value

    def action_probs(self, state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Sigmoid probabilities (multi-label) after masking."""
        return torch.sigmoid(self.forward(state, mask))

    @torch.no_grad()
    def select_cards(self, state: torch.Tensor, mask: torch.Tensor,
                     top_k: int = 1) -> list[int]:
        """
        Greedy inference: 返回概率最高的 top_k 个 card_idx。
        结果需要用规则引擎验证合法性。
        """
        probs = self.action_probs(state, mask).squeeze(0)
        idxs = probs.topk(top_k).indices.tolist()
        return idxs

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
