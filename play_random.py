"""
随机AI对战演示：4个玩家随机出牌，跑完整局游戏
用来验证游戏引擎的完整流程
"""
import sys
import random
sys.path.insert(0, '/Users/ej/shengji')

from game.card import Card, Suit
from game.state import GameState, Phase
from game.combo import identify_combo
from game.rules import get_winner, validate_follow

def random_play(hand: list[Card], n: int) -> list[Card]:
    """随机选n张牌"""
    return random.sample(hand, n)


def run_game(seed: int = 42, verbose: bool = True):
    state = GameState()
    state.deal(seed=seed)

    # --- 叫主阶段（简化：P1强制叫♥单张）---
    state.trump_suit = Suit.HEART
    state.winning_bid = type('Bid', (), {'player': 1, 'suit': Suit.HEART, 'level': 1})()
    state.finalize_bid()

    if verbose:
        print(f"庄家: P{state.dealer}，主牌: rank={state.trump_rank} suit={state.trump_suit}")
        print(f"守方: {state.defender_team}，攻方: {state.attacker_team}")

    # --- 埋底（庄家随机埋8张）---
    kitty_cards = random.sample(state.hands[state.dealer], 8)
    state.bury_cards(state.dealer, kitty_cards)
    if verbose:
        print(f"底牌埋入: {kitty_cards}")

    # --- 打牌阶段 ---
    trick_count = 0
    while state.phase == Phase.PLAY:
        leader = state.current_player

        # 领出1张（简化：单张随机）
        lead_card = random.choice(state.hands[leader])
        state.start_trick(leader, [lead_card])
        lead_combo = identify_combo([lead_card], state.trump_rank, state.trump_suit)

        plays = [(leader, [lead_card])]

        # 其他三人跟牌
        for _ in range(3):
            player = state.current_player
            hand = state.hands[player]

            ts = state.trump_suit

            def is_lead_suit(c):
                from game.combo import _get_effective_suit
                if lead_combo.is_trump:
                    return c.is_trump(state.trump_rank, ts)
                return _get_effective_suit(c, state.trump_rank, ts) == lead_combo.suit

            matching = [c for c in hand if is_lead_suit(c)]
            if matching:
                follow = [random.choice(matching)]
            else:
                follow = [random.choice(hand)]

            state.follow_trick(player, follow)
            plays.append((player, follow))

        # 判断赢家
        winner = get_winner(plays, state.trump_rank, state.trump_suit)
        pts = sum(c.points for _, cards in plays for c in cards)

        if verbose and pts > 0:
            print(f"Trick {trick_count+1}: leader=P{leader}, winner=P{winner}, pts={pts}")

        state.finish_trick(winner)
        trick_count += 1

    # --- 结果 ---
    result = state.get_result()
    if verbose:
        print(f"\n=== 游戏结束 ===")
        print(f"攻方总得分: {state.attacker_points}")
        print(f"结果: {result}")

    return state.attacker_points, result


if __name__ == "__main__":
    total_pts, result = run_game(seed=42, verbose=True)
    print("\n引擎运行正常！")
