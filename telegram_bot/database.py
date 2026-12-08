"""SQLite: пользователи, зашифрованная история, аудит. Только параметризованные запросы."""
from datetime import datetime
import aiosqlite
from config import DB_PATH
from security import encrypt, decrypt

def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

async def init():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executescript("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY, username TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            role TEXT NOT NULL DEFAULT 'user',
            model TEXT, created_at TEXT);
        CREATE TABLE IF NOT EXISTS history(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL, ts TEXT NOT NULL, payload BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS audit(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL, user_id INTEGER, action TEXT NOT NULL);
        """)
        await db.commit()

async def _one(query, args=()):
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(query, args) as cur:
            row = await cur.fetchone()
            return dict(row) if row else None

async def _all(query, args=()):
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(query, args) as cur:
            return [dict(r) for r in await cur.fetchall()]

async def _exec(query, args=()):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(query, args)
        await db.commit()

async def get_user(uid): return await _one("SELECT * FROM users WHERE id=?", (uid,))

async def upsert_user(uid, username, status="pending", role="user"):
    await _exec("""INSERT INTO users(id,username,status,role,created_at) VALUES(?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET username=excluded.username""",
                (uid, username, status, role, _now()))

async def set_status(uid, status): await _exec("UPDATE users SET status=? WHERE id=?", (status, uid))
async def set_role(uid, role): await _exec("UPDATE users SET role=? WHERE id=?", (role, uid))
async def set_model(uid, model): await _exec("UPDATE users SET model=? WHERE id=?", (model, uid))
async def get_model(uid):
    r = await get_user(uid)
    return r["model"] if r else None
async def list_users(): return await _all("SELECT * FROM users ORDER BY created_at DESC LIMIT 30")
async def list_pending(): return await _all("SELECT * FROM users WHERE status='pending'")

async def add_history(uid, payload: str):
    await _exec("INSERT INTO history(user_id,ts,payload) VALUES(?,?,?)",
                (uid, _now(), encrypt(payload)))

async def get_history(uid, limit):
    rows = await _all("SELECT ts,payload FROM history WHERE user_id=? ORDER BY id DESC LIMIT ?",
                      (uid, limit))
    out = []
    for r in rows:
        try:
            out.append((r["ts"], decrypt(r["payload"])))
        except Exception:
            out.append((r["ts"], None))
    return out

async def audit(uid, action): await _exec("INSERT INTO audit(ts,user_id,action) VALUES(?,?,?)",
                                          (_now(), uid, action[:64]))
async def get_audit(limit): return await _all("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))