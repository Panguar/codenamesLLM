"""Кнопка «Предложить шифр» вызывает get_clue(board) на ноутбуке капитана."""

import os
import sys

from support.llm import start_clue

from .board import Board
from .clue_rules import allowed_words
from .qwen_guess import guess
from .russian import russian_words
from .vectors import MODEL, closest_match

# Сколько лучших вариантов кода проверяет Qwen. Один вариант — один запрос из 10.
CHECKED_BY_QWEN = 5


def get_clue(board: Board) -> str:
    """Выбрать подсказку, которая безопасно связывает больше всего своих карточек."""
    related = [word for word in MODEL if closest_match(word, board["ours"]) > 0]
    candidates = [
        word for word in allowed_words(related, board) if not looks_related(word, board)
    ]
    if not candidates:
        # Править файл тем во время игры нельзя, поэтому бот обязан ответить сам:
        # берём любое допустимое слово, лучшее по той же оценке риска.
        say("Нет подсказки, связанной со своими карточками, беру самую безопасную.")
        candidates = [
            word for word in allowed_words(list(MODEL), board) if not looks_related(word, board)
        ]
    if not candidates:
        raise ValueError("Бот не нашёл ни одного допустимого слова для подсказки.")
    # Сортировка устойчивая: при равных оценках порядок тот же, что у max в прошлой версии.
    ranked = sorted(candidates, key=lambda word: score_clue(word, board), reverse=True)
    best = choose_with_qwen(ranked[:CHECKED_BY_QWEN], board)
    return f"{best} {count_cards(best, board)}"


def looks_related(word: str, board: Board) -> bool:
    """Строгий запасной фильтр однокоренных поверх clue_rules.

    Словарь родства неполный: например, «театр» и «театральный» в нём в разных группах.
    Поэтому отбрасываем подсказку, если похожа на любое слово с доски, в том числе открытое:
    - основа одного слова есть где угодно внутри другого: звезда — созвездие,
      род — природа, лист — листопад, принцесса — принц;
    - совпадают первые 5 букв (образ — образование);
    - у короткого слова совпадает всё, кроме последней буквы (мороз — мороженое);
    - двухбуквенное слово с карточки стоит в начале подсказки (яд — ядовитый).
    Иногда это отсекает и безобидное слово (род — город), зато не будет нарушения.
    На словах набора это убирает около 0,1% вариантов.
    """
    hint = word.lower().replace("ё", "е")
    for card in board["all"]:
        for part in russian_words(card):
            part = part.replace("ё", "е")
            if len(part) == 2 and hint.startswith(part):
                return True
            for root, other in ((stem(part), hint), (stem(hint), part)):
                if len(root) >= 3 and root in other:
                    return True
            short = min(hint, part, key=len)
            same = len(os.path.commonprefix([hint, part]))
            if same >= 5 or (len(short) >= 4 and same >= len(short) - 1):
                return True
    return False


def stem(word: str) -> str:
    """Грубо отрезать окончание: гласные, «й» и «ь» в конце. Звезда — звезд, учёный — учен."""
    while len(word) > 3 and word[-1] in "аеиоуыэюяйь":
        word = word[:-1]
    return word


def choose_with_qwen(ranked: list[str], board: Board) -> str:
    """Дать Qwen отгадать каждый вариант и выбрать лучший с учётом её ответов.

    Если Qwen не ответила хотя бы на один вариант, берём лучший вариант кода.
    Ловим любую ошибку, а не только LLMUnavailable: например, если Ollama упадёт
    посреди ответа. Игрок должен получить подсказку, а не сообщение об ошибке.
    """
    start_clue()
    guesses = {}
    try:
        for word in ranked:
            guesses[word] = guess(word, count_cards(word, board), board)
    except Exception as error:
        say(f"Qwen не помогла, беру вариант без неё. {error!r}")
        say(f"Выбрано: {ranked[0]} {count_cards(ranked[0], board)}")
        return ranked[0]
    say("Qwen проверила варианты (что она открыла бы по каждому):")
    for word in ranked:
        opened = ", ".join(f"{card} ({card_color(card, board)})" for card in guesses[word])
        say(f"  {word} {count_cards(word, board)}: {opened or 'ничего'}")
    best = max(ranked, key=lambda word: final_score(word, guesses[word], board))
    say(f"Выбрано: {best} {count_cards(best, board)}")
    return best


def say(text: str) -> None:
    """Напечатать строку капитану. Ошибка кодировки консоли не должна ронять бота."""
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "utf-8"
        print(text.encode(encoding, "replace").decode(encoding), flush=True)


def card_color(card: str, board: Board) -> str:
    """Подписать карточку для вывода в консоль капитану."""
    if card in board["ours"]:
        return "своя"
    if card in board["assassin"]:
        return "ЧЁРНАЯ"
    if card in board["opponents"]:
        return "чужая"
    return "нейтральная"


def final_score(
    word: str, guessed: list[str], board: Board
) -> tuple[bool, bool, bool, int, int, int]:
    """Добавить к оценке кода ответ Qwen.

    Qwen открывает карточки по порядку, как отгадчики. Считаем свои карточки до первой
    ошибки. Чёрная в любом месте её ответа понижает вариант. Но риск по файлу тем важнее:
    Qwen ошибается, поэтому она выбирает только среди одинаково безопасных вариантов.
    """
    no_black, no_others, count, strength = score_clue(word, board)
    qwen_black = any(card in board["assassin"] for card in guessed)
    hits = 0
    for card in guessed:
        if card not in board["ours"]:
            break
        hits += 1
    return (no_black, no_others, not qwen_black, hits, count, strength)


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
