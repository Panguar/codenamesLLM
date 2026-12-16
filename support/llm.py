"""Подключение к языковой модели Qwen через локальное приложение Ollama.

До игры: установите Ollama с https://ollama.com/download, откройте приложение и один раз
скачайте модель командой `python -m support.llm`. Во время игры интернет для модели не нужен.

В стратегии: `from support.llm import LLMUnavailable, ask, start_clue`.
В начале каждой подсказки вызовите start_clue(), затем ask(question). Если модель не ответила
или лимит исчерпан, ask бросает LLMUnavailable, и стратегия должна обойтись без модели.
"""

import json
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

# Правила курса разрешают Qwen 1.5B, 4B и 9B. 4B целиком помещается в видеокарту на 6 ГБ.
MODEL = "qwen3.5:4b"
OLLAMA = "http://127.0.0.1:11434/api"

# По правилам на одну подсказку даётся 10 запросов и 60 секунд. 15 секунд оставляем про запас.
MAX_REQUESTS = 10
MAX_SECONDS = 45

# Ollama работает на этом же компьютере, поэтому системный прокси не нужен.
_opener = build_opener(ProxyHandler({}))

# think=False выключает режим рассуждений: иначе модель долго думает вслух и съедает минуту.
# temperature=0 даёт один и тот же ответ на один и тот же вопрос.
# num_predict ограничивает длину ответа: без него модель может писать по 10 секунд.
# keep_alive держит модель в памяти между ходами. После простоя загрузка может занять
# почти минуту и съесть весь лимит подсказки, поэтому держим модель сутки.
GENERATE_SETTINGS: dict[str, object] = {
    "think": False,
    "options": {"temperature": 0, "num_predict": 100},
    "keep_alive": "24h",
}
WARM_UP_SECONDS = 180
_requests_left = 0
_deadline = 0.0


class LLMUnavailable(RuntimeError):
    """Модель не ответила или лимит на подсказку исчерпан."""


def start_clue() -> None:
    """Начать новую подсказку: обновить счётчик запросов и запустить отсчёт времени."""
    global _requests_left, _deadline
    _requests_left = MAX_REQUESTS
    _deadline = time.monotonic() + MAX_SECONDS


def _request(endpoint: str, timeout: float, **payload: object) -> dict[str, object]:
    """Отправить запрос приложению Ollama на этом компьютере и прочитать ответ целиком."""
    request = Request(
        f"{OLLAMA}/{endpoint}",
        data=json.dumps({"model": MODEL, "stream": False, **payload}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with _opener.open(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        if endpoint == "generate" and error.code == 404:
            raise LLMUnavailable(
                "Модель не скачана. До игры выполните: python -m support.llm"
            ) from error
        details = error.read().decode(errors="replace")
        raise LLMUnavailable(f"Ollama: {details or error.reason}") from error
    except TimeoutError as error:
        raise LLMUnavailable("Ollama не успела ответить.") from error
    except (OSError, ValueError) as error:
        raise LLMUnavailable(f"Нет связи с Ollama: {error}") from error
    if not isinstance(result, dict):
        raise LLMUnavailable("Ollama вернула неожиданный формат ответа.")
    return result


def ask(question: str) -> str:
    """Задать Qwen один вопрос и вернуть ответ строкой. Неудачный запрос тоже тратит лимит."""
    global _requests_left
    seconds_left = _deadline - time.monotonic()
    if _requests_left <= 0 or seconds_left <= 0:
        raise LLMUnavailable("Лимит на подсказку исчерпан или не вызвана start_clue().")
    _requests_left -= 1
    text = _request(
        "generate", timeout=seconds_left, prompt=question, **GENERATE_SETTINGS
    ).get("response")
    if not isinstance(text, str):
        raise LLMUnavailable("В ответе Ollama нет текста.")
    return text.strip()


def warm_up() -> None:
    """Загрузить модель в видеокарту при запуске бота, до первой подсказки.

    Не тратит лимит подсказки. Если Ollama не запущена, только предупреждает:
    бот всё равно будет подсказывать, но без модели.
    """
    started = time.monotonic()
    try:
        _request("generate", timeout=WARM_UP_SECONDS, keep_alive=GENERATE_SETTINGS["keep_alive"])
    except LLMUnavailable as error:
        print(f"Qwen недоступна, бот будет подсказывать без неё. {error}", flush=True)
        return
    print(f"Qwen готова, загрузка заняла {time.monotonic() - started:.0f} с.", flush=True)


def download() -> None:
    """Скачать модель до игры. Нужен интернет."""
    print(f"Скачиваю {MODEL}. Это может занять несколько минут.", flush=True)
    _request("pull", timeout=1800)
    print("Готово.")


if __name__ == "__main__":
    download()
