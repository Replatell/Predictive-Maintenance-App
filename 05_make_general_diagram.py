import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK = '#1a1d21'; ORANGE = '#e8590c'; PAPER = '#f1f2ee'; SURF = '#ffffff'

fig, ax = plt.subplots(figsize=(12, 8))
ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis('off')
fig.patch.set_facecolor(PAPER)

def box(x, y, w, h, text, fc=SURF, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                fc=fc, ec=INK, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, fontweight='bold' if bold else 'normal')

def arrow(p1, p2):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=14,
                                 color=INK, lw=1.4))

box(3.5, 7.1, 5.0, 0.7, 'Исходные данные:\npredictive_maintenance.csv (10 000 записей)', fc='#ffe8d9', bold=True)
box(1.0, 5.8, 4.6, 0.9, '01_eda_analysis.py:\nEDA, корреляции, графики PNG')
box(6.4, 5.8, 4.6, 0.9, '02_model_training.py:\nпредобработка, SMOTE, 5 моделей, OLAP')
box(2.0, 4.4, 8.0, 0.9, 'Артефакты: all_models.pkl, best_model.pkl, scaler.pkl,\nmodel_comparison_olap.csv/xlsx, 5 PNG-отчётов', fc='#f6f7f2')
box(1.0, 2.9, 4.6, 1.0, 'app.py — desktop-приложение\n(PySide6): Прогноз, Данные,\nМодели, Аналитика')
box(6.4, 2.9, 4.6, 1.0, 'telegram_bot/bot.py — чат-бот\n(aiogram 3): FSM-диалог, OLAP,\nграфики, история')
box(6.4, 1.6, 4.6, 0.9, 'Подсистема безопасности:\n.env, Fernet, доступ по заявкам,\nантифлуд, аудит (security.py, database.py)')
box(3.5, 0.3, 5.0, 0.7, 'Пользователи: инженер по обслуживанию,\nоператор, администратор', fc='#ffe8d9', bold=True)

arrow((6.0, 7.1), (3.3, 6.7)); arrow((6.0, 7.1), (8.7, 6.7))
arrow((3.3, 5.8), (5.0, 5.3)); arrow((8.7, 5.8), (7.0, 5.3))
arrow((5.0, 4.4), (3.3, 3.9)); arrow((7.0, 4.4), (8.7, 3.9))
arrow((8.7, 2.9), (8.7, 2.5))
arrow((3.3, 2.9), (5.0, 1.0)); arrow((8.7, 1.6), (7.0, 1.0))

plt.tight_layout()
plt.savefig('diagram_project_general.png', dpi=300, bbox_inches='tight')
print('✅ Сохранено: diagram_project_general.png')