"""测试出牌组合识别"""
import sys
sys.path.insert(0, '/Users/ej/shengji')

from game.card import Card, Suit, SMALL_JOKER, BIG_JOKER
from game.combo import identify_combo

TR = 2          # trump rank
TS = Suit.HEART  # trump suit


def test_single():
    cards = [Card(Suit.SPADE, 7)]
    c = identify_combo(cards, TR, TS)
    assert c.combo_type == 'single'
    assert not c.is_trump
    print("✓ 单张识别")


def test_pair():
    cards = [Card(Suit.SPADE, 7), Card(Suit.SPADE, 7)]
    c = identify_combo(cards, TR, TS)
    assert c.combo_type == 'pair'
    print("✓ 对子识别")


def test_tractor_non_trump():
    # 黑桃7-7-8-8，拖拉机
    cards = [Card(Suit.SPADE, 7), Card(Suit.SPADE, 7),
             Card(Suit.SPADE, 8), Card(Suit.SPADE, 8)]
    c = identify_combo(cards, TR, TS)
    assert c.combo_type == 'tractor', f"期望tractor，实际{c.combo_type}"
    print("✓ 非主牌拖拉机识别")


def test_joker_tractor():
    # 小王小王+大王大王 = 主牌拖拉机
    cards = [SMALL_JOKER, SMALL_JOKER, BIG_JOKER, BIG_JOKER]
    c = identify_combo(cards, TR, TS)
    assert c.combo_type == 'tractor', f"期望tractor，实际{c.combo_type}"
    assert c.is_trump
    print("✓ 大小王拖拉机识别")


def test_trump_single():
    cards = [Card(Suit.HEART, 9)]  # 主suit
    c = identify_combo(cards, TR, TS)
    assert c.combo_type == 'single'
    assert c.is_trump
    print("✓ 主牌单张识别")


def test_not_tractor_skip():
    # 黑桃6-6-8-8（不连续，不是拖拉机）
    cards = [Card(Suit.SPADE, 6), Card(Suit.SPADE, 6),
             Card(Suit.SPADE, 8), Card(Suit.SPADE, 8)]
    c = identify_combo(cards, TR, TS)
    assert c.combo_type != 'tractor', f"不应该是tractor"
    print("✓ 非连续对子不是拖拉机")


if __name__ == "__main__":
    test_single()
    test_pair()
    test_tractor_non_trump()
    test_joker_tractor()
    test_trump_single()
    test_not_tractor_skip()
    print("\n所有组合测试通过！")
