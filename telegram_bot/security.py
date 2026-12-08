"""Конфиденциальность (Fernet), целостность (валидация), доступность (антифлуд)."""
import html
import math
import time
from collections import defaultdict, deque
from cryptography.fernet import Fernet
from config import FERNET_KEY, KEY_PATH, RANGES

#  шифрование истории запросов (at rest) 
if FERNET_KEY:
    _key = FERNET_KEY.encode()
else:
    if not KEY_PATH.exists():
        KEY_PATH.write_bytes(Fernet.generate_key())
    _key = KEY_PATH.read_bytes()
_fernet = Fernet(_key)

def encrypt(text: str) -> bytes:
    return _fernet.encrypt(text.encode())

def decrypt(blob: bytes) -> str:
    return _fernet.decrypt(blob).decode()

#  очистка и экранирование пользовательских строк 
def clean(text: str, limit: int = 64) -> str:
    t = "".join(ch for ch in (text or "") if ch.isprintable())
    return html.escape(t[:limit])

#  валидация ввода 
def parse_num(text: str):
    if not isinstance(text, str) or len(text) > 32:
        return None, "Слишком длинное или нечисловое значение."
    try:
        v = float(text.strip().replace(",", "."))
    except ValueError:
        return None, "Ожидается число, например 298.5."
    if not math.isfinite(v):
        return None, "Значение должно быть конечным числом."
    return v, None

def validate(feature: str, text: str):
    v, err = parse_num(text)
    if err:
        return None, err
    lo, hi = RANGES[feature]
    if not (lo <= v <= hi):
        return None, f"Диапазон канала: {lo}…{hi}."
    return v, None

#  антифлуд 
class RateLimiter:
    def __init__(self, max_req=20, window=60, min_gap=0.5):
        self.max_req, self.window, self.min_gap = max_req, window, min_gap
        self.hits = defaultdict(deque)
        self.last, self.warned = {}, {}

    def allow(self, uid: int) -> bool:
        now = time.monotonic()
        q = self.hits[uid]
        while q and now - q[0] > self.window:
            q.popleft()
        if now - self.last.get(uid, 0) < self.min_gap:
            return False
        if len(q) >= self.max_req:
            return False
        q.append(now)
        self.last[uid] = now
        return True

    def should_warn(self, uid: int) -> bool:
        now = time.monotonic()
        if now - self.warned.get(uid, 0) > 5:
            self.warned[uid] = now
            return True
        return False