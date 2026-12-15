"""Qwen играет за отгадчика: по подсказке выбирает слова со стола, не зная их цветов."""

import re

from support.llm import ask

from .board import Board


def normalize(text: str) -> str:
    """Привести слово к виду для сравнения: нижний регистр и «е» вместо «ё»."""
    return text.lower().replace("ё", "е")


def closed_cards(board: Board) -> list[str]:
    """Собрать закрытые карточки по алфавиту, чтобы порядок не выдавал их цвет."""
    cards = board["ours"] + board["opponents"] + board["neutral"] + board["assassin"]
    return sorted(cards, key=normalize)


def guess(clue: str, count: int, board: Board) -> list[str]:
    """Спросить Qwen, какие карточки она откроет по подсказке, в порядке уверенности.

    Возвращает не больше count карточек. Если Qwen назвала слово в другой форме
    или чего-то нет на доске, это слово просто не попадёт в список.
    """
    cards = closed_cards(board)
    question = (
        "Ты играешь в «Кодовые имена» и отгадываешь слова.\n"
        f"Слова на столе: {', '.join(cards)}.\n"
        f"Подсказка капитана: «{clue}», число {count}.\n"
        f"Выбери {count} слов со стола, которые больше всего подходят к подсказке. "
        "Начни с самого подходящего. В ответе напиши только эти слова через запятую."
    )
    answer = normalize(ask(question))
    # Ищем карточки в ответе как отдельные слова: «кит» не должен найтись внутри «Китай».
    found = []
    for card in cards:
        match = re.search(rf"(?<![а-я]){re.escape(normalize(card))}(?![а-я])", answer)
        if match:
            found.append((match.start(), card))
    return [card for _, card in sorted(found)][:count]
