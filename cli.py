"""
升级 CLI 人机对战

你是 P0（攻方），和 P2 配合对抗 P1（庄家，守方）和 P3
"""
import sys
import random
sys.path.insert(0, '/Users/ej/shengji')

from game.card import Card, Suit
from game.state import GameState, Phase
from game.combo import identify_combo, _get_effective_suit
from game.rules import get_winner, _card_trump_power
from ai.greedy import GreedyPlayer

# 玩家配置
HUMAN_PLAYER = 0
AI_PLAYERS = {
    1: GreedyPlayer(1, 'defender'),
    2: GreedyPlayer(2, 'attacker'),
    3: GreedyPlayer(3, 'defender'),
}

SUIT_ORDER = [Suit.SPADE, Suit.HEART, Suit.DIAMOND, Suit.CLUB]
SUIT_COLORS = {
    Suit.SPADE: '\033[97m',    # 白
    Suit.HEART: '\033[91m',    # 红
    Suit.DIAMOND: '\033[91m',  # 红
    Suit.CLUB: '\033[97m',     # 白
    Suit.JOKER: '\033[93m',    # 黄
}
RESET = '\033[0m'


def colored_card(card: Card) -> str:
    color = SUIT_COLORS.get(card.suit, '')
    return f"{color}{card}{RESET}"


def display_hand(hand: list[Card], trump_rank: int, trump_suit: Suit):
    """显示手牌，按花色分组"""
    trump = [c for c in hand if c.is_trump(trump_rank, trump_suit)]
    non_trump = [c for c in hand if not c.is_trump(trump_rank, trump_suit)]

    print("\n  你的手牌：")
    idx = 1
    card_map = {}

    # 非主牌按花色显示
    for suit in SUIT_ORDER:
        suit_cards = sorted([c for c in non_trump if c.suit == suit],
                            key=lambda c: c.rank)
        if suit_cards:
            line = f"  {suit.value}: "
            for c in suit_cards:
                line += f"[{idx}]{colored_card(c)} "
                card_map[idx] = c
                idx += 1
            print(line)

    # 主牌
    if trump:
        sorted_trump = sorted(trump,
                              key=lambda c: _card_trump_power(c, trump_rank, trump_suit))
        line = "  主: "
        for c in sorted_trump:
            line += f"[{idx}]{colored_card(c)} "
            card_map[idx] = c
            idx += 1
        print(line)

    return card_map


def get_human_cards(hand: list[Card], trump_rank: int, trump_suit: Suit,
                    n: int, prompt: str) -> list[Card]:
    """交互式选牌"""
    while True:
        card_map = display_hand(hand, trump_rank, trump_suit)
        print(f"\n  {prompt}（输入编号，多张用空格分隔，如: 1 3）：", end="")
        try:
            raw = input().strip()
            if not raw:
                continue
            indices = [int(x) for x in raw.split()]
            if len(indices) != n:
                print(f"  请选 {n} 张牌")
                continue
            selected = []
            for i in indices:
                if i not in card_map:
                    print(f"  无效编号: {i}")
                    break
                selected.append(card_map[i])
            else:
                return selected
        except ValueError:
            print("  请输入数字")
        except KeyboardInterrupt:
            print("\n  退出游戏")
            sys.exit(0)


def separator(char='-', width=50):
    print(char * width)


def show_trick_state(trick_plays: list, player_names: list):
    """显示当前出牌情况"""
    if not trick_plays:
        return
    print("  本轮出牌：")
    for pid, cards in trick_plays:
        cards_str = " ".join(colored_card(c) for c in cards)
        print(f"    {player_names[pid]}: {cards_str}")


def bid_phase(state: GameState) -> Suit:
    """叫主阶段（简化：人类选，AI固定策略）"""
    separator('=')
    print("  【叫主阶段】")
    print(f"  当前级别: {state.trump_rank}")

    # 显示手牌
    print("\n  你的手牌（叫主前）：")
    for suit in SUIT_ORDER:
        cards = sorted([c for c in state.hands[HUMAN_PLAYER] if c.suit == suit],
                       key=lambda c: c.rank)
        if cards:
            print(f"  {suit.value}: {' '.join(colored_card(c) for c in cards)}")

    jokers = [c for c in state.hands[HUMAN_PLAYER] if c.is_joker]
    if jokers:
        print(f"  王: {' '.join(colored_card(c) for c in jokers)}")

    print("\n  选择主牌花色：")
    print("  1=♠黑桃  2=♥红心  3=♦方块  4=♣梅花  5=无主（pass）")
    print("  选择: ", end="")

    suit_map = {1: Suit.SPADE, 2: Suit.HEART, 3: Suit.DIAMOND, 4: Suit.CLUB}
    while True:
        try:
            choice = int(input().strip())
            if choice == 5:
                print("  Pass，由AI叫主")
                return Suit.HEART  # 默认
            if choice in suit_map:
                return suit_map[choice]
        except (ValueError, KeyboardInterrupt):
            pass
        print("  请输入1-5: ", end="")


def play_game(seed: int = None):
    state = GameState()
    if seed is None:
        seed = random.randint(0, 9999)
    state.deal(seed=seed)

    player_names = ["你(P0)", "AI-P1", "AI-P2(队友)", "AI-P3"]

    separator('=', 60)
    print("  升级 - 人机对战")
    print(f"  你是 P0（攻方），队友是 P2")
    print(f"  对手是 P1（守方庄家）和 P3")
    separator('=', 60)

    # --- 叫主 ---
    trump_suit = bid_phase(state)
    state.trump_suit = trump_suit
    state.winning_bid = type('Bid', (), {'player': 1, 'suit': trump_suit, 'level': 1})()
    state.finalize_bid()

    print(f"\n  主牌确定：{trump_suit.value}，庄家：P{state.dealer}")

    # --- AI埋底 ---
    if state.dealer != HUMAN_PLAYER:
        ai = AI_PLAYERS[state.dealer]
        kitty = ai.choose_bury(
            state.hands[state.dealer], state.trump_rank, state.trump_suit
        )
        state.bury_cards(state.dealer, kitty)
        print(f"  庄家 {player_names[state.dealer]} 已埋底（8张）")
    else:
        print(f"\n  你是庄家，选择埋底 8 张：")
        kitty = get_human_cards(
            state.hands[HUMAN_PLAYER], state.trump_rank, state.trump_suit,
            8, "选8张埋入底牌"
        )
        state.bury_cards(HUMAN_PLAYER, kitty)

    # --- 打牌 ---
    trick_num = 0
    trick_plays_history = []

    while state.phase == Phase.PLAY:
        trick_num += 1
        separator()
        print(f"  第 {trick_num} 轮  |  攻方得分: {state.attacker_points}")
        separator()

        leader = state.current_player
        print(f"  领出：{player_names[leader]}")

        # 领出
        if leader == HUMAN_PLAYER:
            lead_cards = get_human_cards(
                state.hands[HUMAN_PLAYER], state.trump_rank, state.trump_suit,
                1, "选1张领出"
            )
        else:
            ai = AI_PLAYERS[leader]
            lead_cards = ai.choose_lead(
                state.hands[leader], state.trump_rank, state.trump_suit,
                trick_plays_history
            )
            print(f"  {player_names[leader]} 出: {' '.join(colored_card(c) for c in lead_cards)}")

        state.start_trick(leader, lead_cards)
        lead_combo = identify_combo(lead_cards, state.trump_rank, state.trump_suit)

        current_plays = [(leader, lead_cards)]
        current_winner = leader

        # 跟牌
        for _ in range(3):
            player = state.current_player
            show_trick_state(current_plays, player_names)

            if player == HUMAN_PLAYER:
                print(f"\n  轮到你跟牌（{len(lead_cards)}张）：")
                follow = get_human_cards(
                    state.hands[HUMAN_PLAYER], state.trump_rank, state.trump_suit,
                    len(lead_cards), f"选{len(lead_cards)}张跟牌"
                )
            else:
                ai = AI_PLAYERS[player]
                follow = ai.choose_follow(
                    state.hands[player], lead_combo,
                    state.trump_rank, state.trump_suit, current_winner
                )
                print(f"  {player_names[player]} 出: {' '.join(colored_card(c) for c in follow)}")

            state.follow_trick(player, follow)
            current_plays.append((player, follow))

            # 更新当前赢家
            current_winner = get_winner(current_plays, state.trump_rank, state.trump_suit)

        # 结算
        winner = get_winner(current_plays, state.trump_rank, state.trump_suit)
        pts = sum(c.points for _, cards in current_plays for c in cards)
        team = "攻方" if winner in state.attacker_team else "守方"

        print(f"\n  >>> 赢家：{player_names[winner]}（{team}）", end="")
        if pts > 0:
            print(f"  得 {pts} 分", end="")
        print()

        state.finish_trick(winner)
        trick_plays_history.append(current_plays)

    # --- 结果 ---
    separator('=', 60)
    print("  游戏结束！")
    print(f"  攻方总得分: {state.attacker_points} / 120")
    result = state.get_result()
    winner_team = "攻方" if result['winner'] == 'attacker' else "守方"
    print(f"  结果：{winner_team}获胜，升 {result['levels']} 级")
    separator('=', 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='升级 CLI 对战')
    parser.add_argument('--seed', type=int, default=None, help='随机种子（重现牌局）')
    args = parser.parse_args()
    play_game(seed=args.seed)
