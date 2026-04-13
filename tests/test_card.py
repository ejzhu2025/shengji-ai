"""测试牌类基础功能"""
import sys
sys.path.insert(0, '/Users/ej/shengji')

from game.card import Card, Suit, make_deck, SMALL_JOKER, BIG_JOKER


def test_deck_size():
    deck = make_deck()
    assert len(deck) == 108, f"牌数应为108，实际{len(deck)}"
    print("✓ 牌数正确：108张")


def test_jokers():
    assert SMALL_JOKER.is_small_joker
    assert BIG_JOKER.is_big_joker
    assert SMALL_JOKER.is_trump(2, Suit.HEART)
    assert BIG_JOKER.is_trump(2, Suit.HEART)
    print("✓ 大小王判断正确")


def test_trump_detection():
    trump_rank = 2
    trump_suit = Suit.HEART

    # 主牌
    assert Card(Suit.HEART, 5).is_trump(trump_rank, trump_suit)   # 主suit
    assert Card(Suit.SPADE, 2).is_trump(trump_rank, trump_suit)   # 副suit主rank
    assert Card(Suit.HEART, 2).is_trump(trump_rank, trump_suit)   # 主suit主rank

    # 非主牌
    assert not Card(Suit.SPADE, 5).is_trump(trump_rank, trump_suit)
    assert not Card(Suit.CLUB, 10).is_trump(trump_rank, trump_suit)
    print("✓ 主牌判断正确")


def test_trump_order():
    trump_rank = 2
    trump_suit = Suit.HEART

    big = BIG_JOKER.trump_order(trump_rank, trump_suit)
    small = SMALL_JOKER.trump_order(trump_rank, trump_suit)
    trump_on = Card(Suit.HEART, 2).trump_order(trump_rank, trump_suit)
    trump_off = Card(Suit.SPADE, 2).trump_order(trump_rank, trump_suit)
    normal_trump = Card(Suit.HEART, 10).trump_order(trump_rank, trump_suit)

    assert big > small > trump_on > trump_off > normal_trump > 0
    print("✓ 主牌排序正确")


def test_points():
    assert Card(Suit.HEART, 5).points == 5
    assert Card(Suit.SPADE, 10).points == 10
    assert Card(Suit.CLUB, 13).points == 10  # K
    assert Card(Suit.DIAMOND, 7).points == 0
    print("✓ 计分牌正确")


if __name__ == "__main__":
    test_deck_size()
    test_jokers()
    test_trump_detection()
    test_trump_order()
    test_points()
    print("\n所有牌类测试通过！")
