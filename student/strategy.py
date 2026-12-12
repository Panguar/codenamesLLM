"""Кнопка «Предложить шифр» вызывает get_clue(board) на ноутбуке капитана."""

from .board import Board
from .clue_rules import allowed_words
from .vectors import MODEL, closest_match


def get_clue(board: Board) -> str:
    """Выбрать подсказку, которая безопасно связывает больше всего своих карточек."""
    related = [word for word in MODEL if closest_match(word, board["ours"]) > 0]
    candidates = allowed_words(related, board)
    if not candidates:
        raise ValueError(
            "Добавьте в слова_для_подсказок.txt строку со своей карточкой и подсказкой. "
            "Затем перезапустите бота."
        )
    best = max(candidates, key=lambda word: score_clue(word, board))
    return f"{best} {count_cards(best, board)}"


def score_clue(word: str, board: Board) -> tuple[bool, bool, int, int]:
    """Оценить подсказку. Python сравнивает такие оценки слева направо.

    1. Нет связи с чёрной карточкой.
    2. Нет связи с чужими и нейтральными.
    3. Сколько своих карточек называет подсказка.
    4. Сколько всего общих тем у подсказки со своими карточками.
    """
    return (
        closest_match(word, board["assassin"]) == 0,
        closest_match(word, board["opponents"] + board["neutral"]) == 0,
        count_cards(word, board),
        sum(closest_match(word, [card]) for card in board["ours"]),
    )


def count_cards(word: str, board: Board) -> int:
    """Посчитать свои карточки, которые связаны с подсказкой сильнее любой опасной.

    Если таких нет, остаётся 1: меньше одной карточки назвать нельзя.
    """
    danger = closest_match(
        word, board["opponents"] + board["neutral"] + board["assassin"]
    )
    return max(1, sum(closest_match(word, [card]) > danger for card in board["ours"]))
