from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton as Btn
from config import PRESETS, CHARTS

def main_menu(is_admin=False):
    rows = [[Btn(text="🔧 Диагностика", callback_data="m:diag"),
             Btn(text="⚡ Сценарии", callback_data="m:preset")],
            [Btn(text="🧠 Модели", callback_data="m:models"),
             Btn(text="📊 Сравнение", callback_data="m:compare")],
            [Btn(text="📈 Графики", callback_data="m:charts"),
             Btn(text="🕘 История", callback_data="m:history")],
            [Btn(text="🔐 Безопасность", callback_data="m:sec")]]
    if is_admin:
        rows.append([Btn(text="🛡 Админ-панель", callback_data="m:admin")])
    return InlineKeyboardMarkup(inline_keyboard=rows)

def type_kb():
    return InlineKeyboardMarkup(inline_keyboard=[
        [Btn(text=t, callback_data=t) for t in ("L", "M", "H")],
        [Btn(text="❌ Отмена", callback_data="fsm:cancel")]])

def cancel_kb():
    return InlineKeyboardMarkup(inline_keyboard=[
        [Btn(text="❌ Отмена", callback_data="fsm:cancel")]])

def back_kb():
    return InlineKeyboardMarkup(inline_keyboard=[
        [Btn(text="⬅️ Меню", callback_data="menu")]])

def presets_kb():
    rows = [[Btn(text=name, callback_data=f"preset:{k}")]
            for k, (name, _) in PRESETS.items()]
    rows.append([Btn(text="⬅️ Меню", callback_data="menu")])
    return InlineKeyboardMarkup(inline_keyboard=rows)

def models_kb(names, current):
    rows = [[Btn(text=("✅ " if n == current else "") + n, callback_data=f"model:{n}")]
            for n in names]
    rows.append([Btn(text="⬅️ Меню", callback_data="menu")])
    return InlineKeyboardMarkup(inline_keyboard=rows)

def charts_kb():
    rows = [[Btn(text=f"Л{i+1:02d} · {name}", callback_data=f"chart:{i}")]
            for i, (name, _) in enumerate(CHARTS)]
    rows.append([Btn(text="⬅️ Меню", callback_data="menu")])
    return InlineKeyboardMarkup(inline_keyboard=rows)

def admin_kb():
    return InlineKeyboardMarkup(inline_keyboard=[
        [Btn(text="👥 Пользователи", callback_data="adm:users"),
         Btn(text="⏳ Заявки", callback_data="adm:pending")],
        [Btn(text="📜 Аудит", callback_data="adm:audit")],
        [Btn(text="⬅️ Меню", callback_data="menu")]])

def approve_kb(uid):
    return InlineKeyboardMarkup(inline_keyboard=[
        [Btn(text="✅ Одобрить", callback_data=f"appr:{uid}"),
         Btn(text="⛔ Отклонить", callback_data=f"deny:{uid}")]])