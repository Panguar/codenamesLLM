"""Запустить игру и подключить к кнопке функцию стратегии из папки student."""

import threading

from student.strategy import get_clue
from support.browser import play
from support.llm import warm_up

if __name__ == "__main__":
    # Модель грузится в фоне, чтобы браузер открылся сразу.
    threading.Thread(target=warm_up, daemon=True).start()
    play(get_clue)
