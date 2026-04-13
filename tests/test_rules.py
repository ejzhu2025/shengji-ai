"""测试规则：赢家判断、合法出牌"""
import sys
sys.path.insert(0, '/Users/ej/shengji')

from game.card import Card, Suit, SMALL_JOKER, BIG_JOKER
from game.combo import identify_combo
from game.rules import get_winner, validate_follow, LeadInfo

TR = 2
TS = Suit.HEART


def test_winner_same_suit():
    # 黑桃：3 → 9 → 7，9最大
    plays = [
        (0, [Card(Suit.SPADE, 3)]),
        (1, [Card(Suit.SPADE, 9)]),
        (2, [Card(Suit.SPADE, 7)]),
        (3, [Card(Suit.CLUB, 5)]),  # 不同花色，不能赢
    ]
    winner = get_winner(plays, TR, TS)
    assert winner == 1, f"赢家应为P1，实际{winner}"
    print("✓ 同花色最大牌赢")


def test_winner_trump_beats_suit():
    # 主牌打非主
    plays = [
        (0, [Card(Suit.SPADE, 14)]),  # A黑桃领出
        (1, [Card(Suit.HEART, 3)]),   # 主牌3♥
        (2, [Card(Suit.SPADE, 13)]),  # K黑桃
        (3, [Card(Suit.CLUB, 8)]),    # 其他
    ]
    winner = get_winner(plays, TR, TS)
    assert winner == 1, f"主牌应赢，实际{winner}"
    print("✓ 主牌打非主牌获胜")


def test_winner_joker():
    # 大王 vs 小王
    plays = [
        (0, [SMALL_JOKER]),
        (1, [BIG_JOKER]),
        (2, [Card(Suit.HEART, 14)]),
        (3, [Card(Suit.SPADE, 2)]),
    ]
    winner = get_winner(plays, TR, TS)
    assert winner == 1, f"大王应赢，实际{winner}"
    print("✓ 大王赢小王")


def test_follow_validation():
    hand = [Card(Suit.SPADE, 5), Card(Suit.SPADE, 8), Card(Suit.HEART, 3)]
    lead_cards = [Card(Suit.SPADE, 10)]
    lead_info = LeadInfo(lead_cards, TR, TS)

    # 合法：打黑桃
    ok, msg = validate_follow([Card(Suit.SPADE, 5)], hand, lead_info, TR, TS)
    assert ok, msg

    # 非法：手里有黑桃却打红心
    ok, msg = validate_follow([Card(Suit.HEART, 3)], hand, lead_info, TR, TS)
    assert not ok, "手里有黑桃不应该打别的"
    print("✓ 跟牌合法性验证")


if __name__ == "__main__":
    test_winner_same_suit()
    test_winner_trump_beats_suit()
    test_winner_joker()
    test_follow_validation()
    print("\n所有规则测试通过！")
