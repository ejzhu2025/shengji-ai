"""
监督学习训练 v3 — 向量化候选交叉熵

候选已在 collect 时预编码为 (MAX_CANDS, MAX_ROLES) int8 数组，
训练时用矩阵运算一次性计算所有候选分数，无 Python 循环。

用法:
  python -m train.train_sl --data data/greedy_50k_v3.npz --epochs 30
"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from train.model import PlayNet


class PlayDataset(Dataset):
    def __init__(self, npz_path: str, phase_filter: int = None):
        d = np.load(npz_path, allow_pickle=False)  # 纯数字，无需 pickle
        states    = d['states']
        masks     = d['masks']
        labels    = d['labels'].astype(np.int64)
        cand_arrs = d['cand_arrs']   # (N, MAX_CANDS, MAX_ROLES) int8
        n_cands   = d['n_cands'].astype(np.int64)
        phases    = d['phases']

        if phase_filter is not None:
            idx = phases == phase_filter
            states, masks, labels = states[idx], masks[idx], labels[idx]
            cand_arrs, n_cands    = cand_arrs[idx], n_cands[idx]

        self.states    = torch.from_numpy(states)
        self.masks     = torch.from_numpy(masks)
        self.labels    = torch.from_numpy(labels)
        self.cand_arrs = torch.from_numpy(cand_arrs).long()  # (N, MAX_CANDS, MAX_ROLES)
        self.n_cands   = torch.from_numpy(n_cands)

    def __len__(self):
        return len(self.states)

    def __getitem__(self, i):
        return (self.states[i], self.masks[i], self.labels[i],
                self.cand_arrs[i], self.n_cands[i])


def candidate_ce_loss_vectorized(logits, masks, labels, cand_arrs, n_cands):
    """
    完全向量化的候选交叉熵损失。

    logits   : (B, 54)
    masks    : (B, 54)
    labels   : (B,) int64，贪心选的候选 idx
    cand_arrs: (B, MAX_CANDS, MAX_ROLES) int64，role_idx，-1=padding
    n_cands  : (B,) int64，每条样本有效候选数

    返回: (loss, top1_acc)
    """
    B, MAX_CANDS, MAX_ROLES = cand_arrs.shape
    device = logits.device

    # mask 掉手牌外的牌
    masked_logits = logits.masked_fill(masks == 0, -1e9)  # (B, 54)

    # 把 -1 (padding) 替换为 0，避免越界 gather
    valid_mask  = (cand_arrs >= 0)                        # (B, MAX_CANDS, MAX_ROLES)
    safe_idxs   = cand_arrs.clamp(min=0)                  # (B, MAX_CANDS, MAX_ROLES)

    # 取 logit：(B, 54) → (B, MAX_CANDS, MAX_ROLES, 54) → gather → (B, MAX_CANDS, MAX_ROLES)
    gathered    = masked_logits.unsqueeze(1).unsqueeze(2).expand(
                      B, MAX_CANDS, MAX_ROLES, 54
                  ).gather(3, safe_idxs.unsqueeze(-1)).squeeze(-1)
    # gathered: (B, MAX_CANDS, MAX_ROLES)

    # padding 位置 logit 清零
    gathered = gathered * valid_mask.float()

    # 每个候选分数 = 有效 role_idx logit 的均值
    n_valid  = valid_mask.float().sum(-1).clamp(min=1)   # (B, MAX_CANDS)
    scores   = gathered.sum(-1) / n_valid                 # (B, MAX_CANDS)

    # 无效候选（超出 n_cands）置为 -inf
    cand_valid = torch.arange(MAX_CANDS, device=device).unsqueeze(0) < n_cands.unsqueeze(1)
    scores = scores.masked_fill(~cand_valid, -1e9)

    # 只对有多个候选的样本计算 loss
    multi = (n_cands > 1)
    if multi.sum() == 0:
        return torch.tensor(0.0, requires_grad=True, device=device), 1.0

    loss = F.cross_entropy(scores[multi], labels[multi].clamp(max=MAX_CANDS - 1))
    top1 = (scores[multi].argmax(-1) == labels[multi].clamp(max=MAX_CANDS - 1)).float().mean().item()
    return loss, top1


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps'  if torch.backends.mps.is_available() else 'cpu')
    print(f"设备: {device}")

    full_ds = PlayDataset(args.data)
    n_val   = max(1000, int(len(full_ds) * 0.1))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=4, pin_memory=(device.type == 'cuda'))
    val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False,
                              num_workers=4, pin_memory=(device.type == 'cuda'))
    print(f"训练集: {n_train}  验证集: {n_val}")

    model = PlayNet(hidden=args.hidden, n_blocks=args.blocks).to(device)
    print(f"参数量: {model.param_count():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    os.makedirs(args.ckpt_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        # ── Train ──
        model.train()
        total_loss = 0.0
        total_acc  = 0.0
        n_batches  = 0

        for states, masks, labels, cand_arrs, n_cands in train_loader:
            states    = states.to(device)
            masks     = masks.to(device)
            labels    = labels.to(device)
            cand_arrs = cand_arrs.to(device)
            n_cands   = n_cands.to(device)

            logits = model(states, masks)
            loss, acc = candidate_ce_loss_vectorized(logits, masks, labels, cand_arrs, n_cands)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_acc  += acc
            n_batches  += 1

        scheduler.step()

        # ── Val ──
        model.eval()
        val_loss = 0.0
        val_acc  = 0.0
        n_val_b  = 0

        with torch.no_grad():
            for states, masks, labels, cand_arrs, n_cands in val_loader:
                states    = states.to(device)
                masks     = masks.to(device)
                labels    = labels.to(device)
                cand_arrs = cand_arrs.to(device)
                n_cands   = n_cands.to(device)

                logits = model(states, masks)
                loss, acc = candidate_ce_loss_vectorized(logits, masks, labels, cand_arrs, n_cands)
                val_loss += loss.item()
                val_acc  += acc
                n_val_b  += 1

        tl = total_loss / max(n_batches, 1)
        ta = total_acc  / max(n_batches, 1)
        vl = val_loss   / max(n_val_b, 1)
        va = val_acc    / max(n_val_b, 1)

        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"loss={tl:.4f}  val_loss={vl:.4f}  "
              f"top1_acc={ta:.3f}  val_acc={va:.3f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        if va > best_val_acc:
            best_val_acc = va
            ckpt = os.path.join(args.ckpt_dir, 'best_sl.pt')
            torch.save({'epoch': epoch, 'state_dict': model.state_dict(),
                        'val_acc': va, 'args': vars(args)}, ckpt)
            print(f"  -> 保存最优模型 (val_acc={va:.3f})")

    print(f"\n训练完成。最优 val_acc: {best_val_acc:.3f}")
    print(f"模型保存在: {os.path.join(args.ckpt_dir, 'best_sl.pt')}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',     default='data/greedy_5k.npz')
    parser.add_argument('--epochs',   type=int,   default=30)
    parser.add_argument('--batch',    type=int,   default=512)
    parser.add_argument('--lr',       type=float, default=3e-4)
    parser.add_argument('--hidden',   type=int,   default=512)
    parser.add_argument('--blocks',   type=int,   default=4)
    parser.add_argument('--ckpt_dir', default='checkpoints')
    args = parser.parse_args()
    train(args)
