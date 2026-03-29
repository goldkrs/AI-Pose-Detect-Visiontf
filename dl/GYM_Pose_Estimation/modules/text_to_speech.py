import queue
import threading

import pyttsx3


engine = pyttsx3.init()
_speech_queue = queue.Queue()


def _speech_worker():
    while True:
        text = _speech_queue.get()
        if text is None:
            break

        try:
            engine.say(text)
            engine.runAndWait()
        finally:
            _speech_queue.task_done()


_worker = threading.Thread(target=_speech_worker, daemon=True)
_worker.start()


def speak(text):
    _speech_queue.put(text)
