"""贪心AI自我对战测试（4个AI跑完整局，无需人类输入）"""
import sys
import random
sys.path.insert(0, '/Users/ej/shengji')

from game.card import Card, Suit
from game.state import GameState, Phase
from game.combo import identify_combo
from game.rules import get_winner
from ai.greedy import GreedyPlayer


def run_greedy_game(seed: int = 42, verbose: bool = True):
    state = GameState()
    state.deal(seed=seed)

    players = {
        0: GreedyPlayer(0, 'attacker'),
        1: GreedyPlayer(1, 'defender'),
        2: GreedyPlayer(2, 'attacker'),
        3: GreedyPlayer(3, 'defender'),
    }

    # 叫主：P1庄家叫♥
    bid_suit = players[1].choose_bid(state.hands[1], state.trump_rank)
    trump_suit = bid_suit or Suit.HEART
    state.trump_suit = trump_suit
    state.winning_bid = type('Bid', (), {'player': 1, 'suit': trump_suit, 'level': 1})()
    state.finalize_bid()

    if verbose:
        print(f"主牌: {trump_suit.value}  庄家: P{state.dealer}")

    # 庄家埋底
    kitty = players[state.dealer].choose_bury(
        state.hands[state.dealer], state.trump_rank, state.trump_suit
    )
    state.bury_cards(state.dealer, kitty)

    # 打牌
    trick_count = 0
    history = []
    while state.phase == Phase.PLAY:
        leader = state.current_player
        lead_cards = players[leader].choose_lead(
            state.hands[leader], state.trump_rank, state.trump_suit, history
        )
        state.start_trick(leader, lead_cards)
        lead_combo = identify_combo(lead_cards, state.trump_rank, state.trump_suit)

        current_plays = [(leader, lead_cards)]
        current_winner = leader

        for _ in range(3):
            player = state.current_player
            follow = players[player].choose_follow(
                state.hands[player], lead_combo,
                state.trump_rank, state.trump_suit, current_winner
            )
            state.follow_trick(player, follow)
            current_plays.append((player, follow))
            current_winner = get_winner(current_plays, state.trump_rank, state.trump_suit)

        winner = get_winner(current_plays, state.trump_rank, state.trump_suit)
        pts = sum(c.points for _, cards in current_plays for c in cards)
        if verbose and pts > 0:
            team = "攻" if winner in state.attacker_team else "守"
            cards_str = " | ".join(
                f"P{p}:{' '.join(str(c) for c in cs)}"
                for p, cs in current_plays
            )
            print(f"Trick{trick_count+1:02d} [{team}P{winner}赢 +{pts}]: {cards_str}")

        state.finish_trick(winner)
        history.append(current_plays)
        trick_count += 1

    result = state.get_result()
    print(f"\n攻方得分: {state.attacker_points}  结果: {result}")
    return state.attacker_points, result


if __name__ == "__main__":
    for seed in [42, 123, 999]:
        print(f"\n=== seed={seed} ===")
        run_greedy_game(seed=seed, verbose=True)
