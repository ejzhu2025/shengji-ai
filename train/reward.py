"""
升级奖励函数设计

奖励层次（从稀疏到稠密）：
1. 终局奖励（最重要）：赢/输 + 升级幅度
2. 每墩 shaped reward：得分牌
3. 注意：shaped reward 只是辅助，防止 RL 忽略终局
"""


def terminal_reward(result: dict, player_id: int, defender_team: set) -> float:
    """
    终局奖励，基于升级幅度。

    result = {'winner': 'attacker'/'defender', 'levels': 0-3+, 'attacker_pts': int}
    """
    is_defender = player_id in defender_team
    winner = result['winner']
    levels = result['levels']

    # 基础胜负
    if winner == 'defender' and is_defender:
        base = 1.0
    elif winner == 'attacker' and not is_defender:
        base = 1.0
    else:
        base = -1.0

    # 升级幅度奖励 (levels 0-3+)
    level_bonus = levels * 0.3   # 升3级比升0级价值高

    return base + level_bonus * base   # 赢了更多奖励，输了更多惩罚


def trick_reward(trick_points: int, winner_id: int,
                 player_id: int, attacker_team: set) -> float:
    """
    每墩 shaped reward（辅助信号，权重要小）。

    规则：
    - 攻方赢到分 → 攻方得 +trick_points/200
    - 守方赢到分 → 守方得 +trick_points/200（即让攻方得-）
    """
    if trick_points == 0:
        return 0.0   # 没有分牌，不给 reward

    is_attacker = player_id in attacker_team
    winner_is_attacker = winner_id in attacker_team

    if is_attacker:
        return (trick_points / 200.0) if winner_is_attacker else -(trick_points / 200.0)
    else:
        return -(trick_points / 200.0) if winner_is_attacker else (trick_points / 200.0)


# ── 奖励权重 ──────────────────────────────────────────────────

TERMINAL_WEIGHT = 1.0    # 终局奖励权重（主导）
TRICK_WEIGHT    = 0.2    # 每墩 shaped reward 权重（辅助）

# 总奖励 = TERMINAL_WEIGHT * terminal_reward + TRICK_WEIGHT * sum(trick_rewards)
