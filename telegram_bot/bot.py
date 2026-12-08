import asyncio
import html
import json
import logging

from aiogram import Bot, Dispatcher, Router, F, BaseMiddleware
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import (Message, CallbackQuery, FSInputFile, ErrorEvent)

import database as db
import ml_core as ml
import keyboards as kb
from config import (BOT_TOKEN, ADMIN_IDS, LOG_PATH, RU, CODE, RECOMMEND,
                    PRESETS, HISTORY_LIMIT)
from security import RateLimiter, clean, validate

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                    handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"),
                              logging.StreamHandler()])
log = logging.getLogger("ceh-bot")
router = Router()
limiter = RateLimiter()

PROMPT = {
    'air': '🌡 <b>Канал B.</b> Температура воздуха, K (290–315).\nПример: <code>298.5</code>',
    'proc': '🌡 <b>Канал C.</b> Температура процесса, K (300–320).\nПример: <code>308.6</code>',
    'rpm': '⚙️ <b>Канал D.</b> Обороты шпинделя (500–3500).\nПример: <code>1500</code>',
    'torque': '🔩 <b>Канал E.</b> Крутящий момент, Н·м (0–100).\nПример: <code>40</code>',
    'wear': '🛠 <b>Канал F.</b> Износ инструмента, мин (0–300).\nПример: <code>50</code>'}
NEXT = {'air': 'proc', 'proc': 'rpm', 'rpm': 'torque', 'torque': 'wear', 'wear': None}

class Diag(StatesGroup):
    type = State(); air = State(); proc = State()
    rpm = State(); torque = State(); wear = State()

#  MIDDLEWARES 
class RateLimitMiddleware(BaseMiddleware):
    async def __call__(self, handler, event, data):
        user = data.get("event_from_user")
        if user and not limiter.allow(user.id):
            if isinstance(event, CallbackQuery):
                await event.answer("⏳ Слишком часто, подождите.", show_alert=False)
            elif limiter.should_warn(user.id):
                await event.answer("⏳ Слишком много запросов. Подождите немного.")
            return
        return await handler(event, data)

class AuthMiddleware(BaseMiddleware):
    async def __call__(self, handler, event, data):
        user = data.get("event_from_user")
        if user is None:
            return await handler(event, data)
        bot: Bot = data["bot"]
        uname = clean(user.username or user.full_name or "")
        rec = await db.get_user(user.id)

        if user.id in ADMIN_IDS:
            if rec is None:
                await db.upsert_user(user.id, uname, "approved", "admin")
            else:
                await db.set_status(user.id, "approved")
                await db.set_role(user.id, "admin")
            data["user_rec"] = await db.get_user(user.id)
            return await handler(event, data)

        if rec is None:
            await db.upsert_user(user.id, uname, "pending", "user")
            await db.audit(user.id, "access_request")
            for aid in ADMIN_IDS:
                try:
                    await bot.send_message(
                        aid, f"🔔 <b>Заявка на доступ</b>\nID: <code>{user.id}</code>\n"
                             f"Имя: {uname}", reply_markup=kb.approve_kb(user.id))
                except Exception:
                    pass
            await self._reply(event, f"⛔ Доступ по заявке. Ваш ID: <code>{user.id}</code>.\n"
                                     f"Запрос отправлен администратору.")
            return
        if rec["status"] == "pending":
            await self._reply(event, "⏳ Заявка ожидает подтверждения администратором.")
            return
        if rec["status"] == "blocked":
            await self._reply(event, "🚫 Доступ запрещён администратором.")
            return
        data["user_rec"] = rec
        return await handler(event, data)

    async def _reply(self, event, text):
        if isinstance(event, CallbackQuery):
            await event.answer(text, show_alert=True)
        else:
            await event.answer(text)

class AuditMiddleware(BaseMiddleware):
    async def __call__(self, handler, event, data):
        user = data.get("event_from_user")
        if user:
            if isinstance(event, Message):
                action = (event.text or "").split()[0][:32] if event.text else event.content_type
            else:
                action = "cb:" + (event.data or "").split(":")[0]
            await db.audit(user.id, action)
        return await handler(event, data)

#  HELPERS 
def format_result(best, probs, model_name):
    lines = ["🏭 <b>ЦЕХ·КОНТРОЛЬ</b>",
             f"Вердикт: <b>{RU[best]}</b> ({CODE[best]})",
             f"Алгоритм: {html.escape(model_name)}",
             f"Уверенность: <b>{probs[best]*100:.1f}%</b>", "", "<pre>"]
    for cls, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        n = int(round(p * 10))
        lines.append(f"{CODE[cls]} {'█'*n}{'░'*(10-n)} {p*100:5.1f}%")
    lines += ["</pre>", "💡 " + RECOMMEND[best]]
    return "\n".join(lines)

async def run_diagnosis(target, vals, user_id):
    if not ml.ready():
        await target.answer("⚠️ Модели не загружены. Проверьте артефакты обучения.")
        return
    model_name = await db.get_model(user_id) or ml.default_model()
    if model_name not in ml.MODELS:
        model_name = ml.default_model()
    best, probs = ml.predict(model_name, vals)
    await db.add_history(user_id, json.dumps(
        {"model": model_name, "vals": vals, "best": best, "conf": probs[best]}))
    await db.audit(user_id, "predict")
    await target.answer(format_result(best, probs, model_name),
                        reply_markup=kb.main_menu(user_id in ADMIN_IDS))

async def show_menu(target, user_id, state: FSMContext):
    await state.clear()
    await target.answer("🏭 <b>ЦЕХ·КОНТРОЛЬ</b> — пульт диагностики.\nВыберите раздел:",
                        reply_markup=kb.main_menu(user_id in ADMIN_IDS))

#  BASIC 
@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext):
    await show_menu(message, message.from_user.id, state)

@router.callback_query(F.data == "menu")
async def cb_menu(cb: CallbackQuery, state: FSMContext):
    await show_menu(cb.message, cb.from_user.id, state)
    await cb.answer()

@router.message(Command("help"))
async def cmd_help(message: Message):
    await message.answer(
        "🔧 /diag — пошаговая диагностика\n⚡ /scenarios — быстрые сценарии\n"
        "🧠 /models — выбор алгоритма\n📊 /compare — сравнение моделей\n"
        "📈 /charts — графики\n🕘 /history — история\n🔐 /security — защита данных\n"
        "❌ /cancel — отмена ввода", reply_markup=kb.back_kb())

@router.message(Command("cancel"))
@router.callback_query(F.data == "fsm:cancel")
async def cancel(event, state: FSMContext):
    await state.clear()
    target = event.message if isinstance(event, CallbackQuery) else event
    if isinstance(event, CallbackQuery):
        await event.answer("Отменено")
    await show_menu(target, event.from_user.id, state)

#  DIAGNOSTICS (FSM) 
@router.message(Command("diag"))
async def cmd_diag(message: Message, state: FSMContext):
    await state.set_state(Diag.type)
    await message.answer("🔧 <b>Диагностика.</b> Канал A — тип станка:", reply_markup=kb.type_kb())

@router.callback_query(F.data == "m:diag")
async def cb_diag(cb: CallbackQuery, state: FSMContext):
    await state.set_state(Diag.type)
    await cb.message.answer("🔧 <b>Диагностика.</b> Канал A — тип станка:", reply_markup=kb.type_kb())
    await cb.answer()

@router.callback_query(StateFilter(Diag.type), F.data.in_({"L", "M", "H"}))
async def step_type(cb: CallbackQuery, state: FSMContext):
    await state.update_data(type=cb.data)
    await state.set_state(Diag.air)
    await cb.message.edit_text(f"Тип: <b>{cb.data}</b>\n\n" + PROMPT['air'],
                               reply_markup=kb.cancel_kb())
    await cb.answer()

@router.message(StateFilter(Diag.air, Diag.proc, Diag.rpm, Diag.torque, Diag.wear), F.text)
async def step_value(message: Message, state: FSMContext):
    cur = (await state.get_state()).split(":")[-1]
    val, err = validate(cur, message.text)
    if err:
        await message.answer(f"⚠️ {err}\nПопробуйте снова или /cancel.")
        return
    await state.update_data(**{cur: val})
    nxt = NEXT[cur]
    if nxt is None:
        data = await state.get_data()
        await state.clear()
        await run_diagnosis(message, data, message.from_user.id)
    else:
        await state.set_state(getattr(Diag, nxt))
        await message.answer(PROMPT[nxt], reply_markup=kb.cancel_kb())

@router.message(StateFilter(Diag.air, Diag.proc, Diag.rpm, Diag.torque, Diag.wear))
async def step_non_text(message: Message):
    await message.answer("⚠️ Введите числовое значение текстом.")

#  PRESETS 
@router.message(Command("scenarios"))
@router.callback_query(F.data == "m:preset")
async def presets(event, state: FSMContext):
    await state.clear()
    target = event.message if isinstance(event, CallbackQuery) else event
    if isinstance(event, CallbackQuery):
        await event.answer()
    await target.answer("⚡ <b>Быстрые сценарии</b> — готовые режимы работы:",
                        reply_markup=kb.presets_kb())

@router.callback_query(F.data.startswith("preset:"))
async def run_preset(cb: CallbackQuery, state: FSMContext):
    await state.clear()
    key = cb.data.split(":", 1)[1]
    if key not in PRESETS:
        await cb.answer("Неизвестный сценарий", show_alert=True)
        return
    await cb.answer()
    await run_diagnosis(cb.message, PRESETS[key][1], cb.from_user.id)

#  MODELS 
@router.message(Command("models"))
@router.callback_query(F.data == "m:models")
async def models(event):
    target = event.message if isinstance(event, CallbackQuery) else event
    if isinstance(event, CallbackQuery):
        await event.answer()
    if not ml.ready():
        await target.answer("⚠️ Модели не загружены.")
        return
    cur = await db.get_model(event.from_user.id) or ml.default_model()
    text = "🧠 <b>Выбор алгоритма</b>\nТекущий: <b>%s</b>\n\n%s" % (
        html.escape(cur),
        "\n".join(f"• {html.escape(n)} — {ml.metrics_for(n)}" for n in ml.MODELS))
    await target.answer(text, reply_markup=kb.models_kb(list(ml.MODELS), cur))

@router.callback_query(F.data.startswith("model:"))
async def set_model(cb: CallbackQuery):
    name = cb.data.split(":", 1)[1]
    if name not in ml.MODELS:
        await cb.answer("Нет такой модели", show_alert=True)
        return
    await db.set_model(cb.from_user.id, name)
    await db.audit(cb.from_user.id, "set_model")
    await cb.answer(f"✅ Модель: {name}")
    await cb.message.edit_text(
        f"🧠 Алгоритм переключён на <b>{html.escape(name)}</b>.\n{ml.metrics_for(name)}",
        reply_markup=kb.models_kb(list(ml.MODELS), name))

#  COMPARE / CHARTS / HISTORY 
@router.message(Command("compare"))
@router.callback_query(F.data == "m:compare")
async def compare(event):
    target = event.message if isinstance(event, CallbackQuery) else event
    if isinstance(event, CallbackQuery):
        await event.answer()
    df = ml.olap()
    if df is None:
        await target.answer("⚠️ OLAP-таблица не найдена.")
        return
    rows = ["<pre>Модель             Acc   F1   AUC"]
    for _, r in df.sort_values("F1-Score (macro)", ascending=False).iterrows():
        rows.append(f"{str(r['Model'])[:18]:<18} {r['Accuracy']:.3f} {r['F1-Score (macro)']:.3f} "
                    f"{r['ROC-AUC (ovr)']:.3f}")
    rows.append("</pre>")
    await target.answer("📊 <b>Сравнение моделей (OLAP)</b>\n" + "\n".join(rows),
                        reply_markup=kb.back_kb())

@router.message(Command("charts"))
@router.callback_query(F.data == "m:charts")
async def charts(event):
    target = event.message if isinstance(event, CallbackQuery) else event
    if isinstance(event, CallbackQuery):
        await event.answer()
    await target.answer("📈 <b>Чертежи исследования</b> — выберите лист:",
                        reply_markup=kb.charts_kb())

@router.callback_query(F.data.startswith("chart:"))
async def send_chart(cb: CallbackQuery):
    i = int(cb.data.split(":")[1])
    path = ml.chart_path(i)
    await cb.answer()
    if path is None:
        await cb.message.answer("⚠️ Файл графика не найден.")
        return
    await cb.message.answer_photo(FSInputFile(path), caption=f"📈 {ml.CHARTS[i][0]}",
                                  reply_markup=kb.back_kb())

@router.message(Command("history"))
@router.callback_query(F.data == "m:history")
async def history(event):
    target = event.message if isinstance(event, CallbackQuery) else event
    if isinstance(event, CallbackQuery):
        await event.answer()
    rows = await db.get_history(event.from_user.id, HISTORY_LIMIT)
    if not rows:
        await target.answer("🕘 История пуста.", reply_markup=kb.back_kb())
        return
    lines = ["🕘 <b>История</b> (расшифровано локально):", "<pre>"]
    for ts, payload in rows:
        if payload is None:
            lines.append(f"{ts}  [ошибка расшифровки]")
            continue
        d = json.loads(payload)
        lines.append(f"{ts}  {CODE[d['best']]}  {d['conf']*100:5.1f}%  {d['model'][:14]}")
    lines.append("</pre>")
    await target.answer("\n".join(lines), reply_markup=kb.back_kb())

#  SECURITY INFO 
SEC_TEXT = ("🔐 <b>Контур безопасности</b>\n"
            "• Секреты (токен, ключи) — в .env, вне репозитория.\n"
            "• Доступ — по заявке с подтверждением администратором.\n"
            "• История запросов — шифруется Fernet (AES) в SQLite.\n"
            "• Ввод — валидация диапазонов и типов, защита от инъекций.\n"
            "• SQL — только параметризованные запросы.\n"
            "• Антифлуд — ограничение частоты запросов.\n"
            "• Аудит — журнал действий без сырых значений.\n"
            "• Трафик — HTTPS/TLS до API Telegram.\n"
            "• Ошибки — без утечки стека пользователю.")

@router.message(Command("security"))
@router.callback_query(F.data == "m:sec")
async def security(event):
    target = event.message if isinstance(event, CallbackQuery) else event
    if isinstance(event, CallbackQuery):
        await event.answer()
    await target.answer(SEC_TEXT, reply_markup=kb.back_kb())

#  ADMIN 
def _is_admin(uid): return uid in ADMIN_IDS

@router.message(Command("admin"))
@router.callback_query(F.data == "m:admin")
async def admin(event):
    if not _is_admin(event.from_user.id):
        return
    target = event.message if isinstance(event, CallbackQuery) else event
    if isinstance(event, CallbackQuery):
        await event.answer()
    await target.answer("🛡 <b>Админ-панель</b>", reply_markup=kb.admin_kb())

@router.callback_query(F.data == "adm:pending")
async def adm_pending(cb: CallbackQuery):
    if not _is_admin(cb.from_user.id):
        await cb.answer("Нет прав", show_alert=True); return
    rows = await db.list_pending()
    await cb.answer()
    if not rows:
        await cb.message.edit_text("⏳ Заявок нет.", reply_markup=kb.admin_kb()); return
    from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton as Btn
    kb_rows = [[Btn(text=f"✅ {r['id']}", callback_data=f"appr:{r['id']}"),
                Btn(text=f"⛔ {r['id']}", callback_data=f"deny:{r['id']}")] for r in rows]
    kb_rows.append([Btn(text="⬅️ Назад", callback_data="m:admin")])
    await cb.message.edit_text("⏳ <b>Заявки на доступ</b>",
                               reply_markup=InlineKeyboardMarkup(inline_keyboard=kb_rows))

@router.callback_query(F.data.startswith("appr:"))
async def approve(cb: CallbackQuery, bot: Bot):
    if not _is_admin(cb.from_user.id):
        await cb.answer("Нет прав", show_alert=True); return
    uid = int(cb.data.split(":")[1])
    await db.set_status(uid, "approved")
    await db.audit(cb.from_user.id, f"approve:{uid}")
    await cb.message.edit_text(f"✅ Пользователь <code>{uid}</code> одобрен.")
    try:
        await bot.send_message(uid, "✅ Доступ разрешён. Нажмите /start")
    except Exception:
        pass
    await cb.answer("Одобрено")

@router.callback_query(F.data.startswith("deny:"))
async def deny(cb: CallbackQuery, bot: Bot):
    if not _is_admin(cb.from_user.id):
        await cb.answer("Нет прав", show_alert=True); return
    uid = int(cb.data.split(":")[1])
    await db.set_status(uid, "blocked")
    await db.audit(cb.from_user.id, f"deny:{uid}")
    await cb.message.edit_text(f"⛔ Пользователь <code>{uid}</code> отклонён.")
    try:
        await bot.send_message(uid, "🚫 В доступе отказано.")
    except Exception:
        pass
    await cb.answer("Отклонено")

@router.callback_query(F.data == "adm:users")
async def adm_users(cb: CallbackQuery):
    if not _is_admin(cb.from_user.id):
        await cb.answer("Нет прав", show_alert=True); return
    rows = await db.list_users()
    await cb.answer()
    from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton as Btn
    lines, kb_rows = ["👥 <b>Пользователи</b>"], []
    for r in rows[:15]:
        lines.append(f"<code>{r['id']}</code> {r['username'] or '—'} · {r['status']} · {r['role']}")
        if r["role"] != "admin":
            act = "block" if r["status"] == "approved" else "unblock"
            kb_rows.append([Btn(text=("🔒" if act == "block" else "🔓") + f" {r['id']}",
                                callback_data=f"{act}:{r['id']}")])
    kb_rows.append([Btn(text="⬅️ Назад", callback_data="m:admin")])
    await cb.message.edit_text("\n".join(lines),
                               reply_markup=InlineKeyboardMarkup(inline_keyboard=kb_rows))

@router.callback_query(F.data.startswith("block:"))
@router.callback_query(F.data.startswith("unblock:"))
async def toggle_block(cb: CallbackQuery):
    if not _is_admin(cb.from_user.id):
        await cb.answer("Нет прав", show_alert=True); return
    act, uid = cb.data.split(":")
    await db.set_status(int(uid), "blocked" if act == "block" else "approved")
    await db.audit(cb.from_user.id, f"{act}:{uid}")
    await cb.answer("Готово")
    await adm_users(cb)

@router.callback_query(F.data == "adm:audit")
async def adm_audit(cb: CallbackQuery):
    if not _is_admin(cb.from_user.id):
        await cb.answer("Нет прав", show_alert=True); return
    rows = await db.get_audit(20)
    await cb.answer()
    lines = ["📜 <b>Аудит (последние 20)</b>", "<pre>"]
    lines += [f"{r['ts']}  {r['user_id']}  {r['action']}" for r in rows]
    lines.append("</pre>")
    await cb.message.edit_text("\n".join(lines), reply_markup=kb.admin_kb())

#  ERRORS 
@router.errors()
async def on_error(event: ErrorEvent):
    log.exception("Ошибка: %s", event.exception)
    upd = event.update
    try:
        if upd.message:
            await upd.message.answer("⚠️ Внутренняя ошибка. Попробуйте позже.")
        elif upd.callback_query:
            await upd.callback_query.answer("⚠️ Ошибка", show_alert=True)
    except Exception:
        pass
    return True

#  MAIN 
async def main():
    if not BOT_TOKEN:
        raise SystemExit("Заполните BOT_TOKEN в .env (см. .env.example).")
    if not ADMIN_IDS:
        log.warning("ADMIN_IDS пуст — nadie не сможет подтверждать заявки.")
    await db.init()
    ml.load()
    log.info("Моделей загружено: %s", list(ml.MODELS))

    bot = Bot(BOT_TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher(storage=MemoryStorage())
    for obs in (dp.message, dp.callback_query):
        obs.outer_middleware(RateLimitMiddleware())
        obs.outer_middleware(AuthMiddleware())
        obs.outer_middleware(AuditMiddleware())
    dp.include_router(router)
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())