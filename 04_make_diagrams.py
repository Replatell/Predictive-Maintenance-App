import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK = '#1a1d21'; ORANGE = '#e8590c'; PAPER = '#f1f2ee'; SURF = '#ffffff'

def new_fig():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis('off')
    fig.patch.set_facecolor(PAPER)
    return fig, ax

def box(ax, x, y, w, h, text, fc=SURF, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                fc=fc, ec=INK, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, fontweight='bold' if bold else 'normal')

def arrow(ax, p1, p2):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=14,
                                 color=INK, lw=1.4))

#  Рисунок 4.1 — структурная схема desktopприложения 
fig, ax = new_fig()
box(ax, 5.0, 6.2, 2.0, 0.6, 'Пользователь', fc='#ffe8d9', bold=True)
box(ax, 0.5, 3.6, 11.0, 2.2, '', fc='#f6f7f2')
ax.text(0.6, 5.45, 'Desktop-приложение «ЦЕХ·КОНТРОЛЬ» (PySide6)',
        fontsize=10, fontweight='bold')
pages = ['01 · Прогноз\nвердикт, вероятности,\nжурнал, сценарии',
         '02 · Данные\nпросмотр, фильтры,\nпоиск по ID',
         '03 · Модели\nOLAP-таблица,\nдиаграмма F1, экспорт',
         '04 · Аналитика\n5 листов графиков']
for i, t in enumerate(pages):
    box(ax, 0.9 + i * 2.7, 4.0, 2.3, 1.2, t, fs=8)
arts = ['ML-ядро:\nall_models.pkl,\nscaler.pkl (5 моделей)',
        'Данные:\npredictive_maintenance.csv\n(10 000 записей)',
        'OLAP-таблица:\nmodel_comparison_olap\n.csv / .xlsx',
        'Галерея графиков:\n5 PNG-файлов']
for i, t in enumerate(arts):
    box(ax, 0.7 + i * 2.85, 1.0, 2.5, 1.3, t, fs=8)
arrow(ax, (6.0, 6.2), (6.0, 5.85))
for i in range(4):
    arrow(ax, (2.05 + i * 2.7, 4.0), (1.95 + i * 2.85, 2.35))
plt.tight_layout(); plt.savefig('diagram_desktop_struct.png', dpi=300, bbox_inches='tight'); plt.close()

#  Рисунок 4.2 — функциональная схема desktopприложения 
fig, ax = new_fig()
chain = ['Ввод параметров: 6 каналов\nили быстрый сценарий',
         'Контроль ввода: диапазоны,\nтип числа, конечность',
         'Стандартизация признаков\n(StandardScaler из scaler.pkl)',
         'Классификация: выбранная модель\n(один из 5 алгоритмов)',
         'Вердикт, вероятности классов,\nуверенность, рекомендация']
for i, t in enumerate(chain):
    box(ax, 4.0, 6.0 - i * 1.05, 4.0, 0.8, t, fs=8.5)
    if i:
        arrow(ax, (6.0, 6.0 - (i - 1) * 1.05), (6.0, 6.8 - i * 1.05))
box(ax, 0.4, 5.0, 3.0, 0.8, 'Автопрогноз при\nизменении параметра', fs=8.5)
arrow(ax, (3.4, 5.4), (4.0, 5.4))
box(ax, 0.4, 1.8, 3.0, 0.8, 'Журнал диагностик:\nвремя, параметры, вердикт', fs=8.5)
arrow(ax, (4.0, 2.85), (3.4, 2.4))
box(ax, 8.6, 3.4, 3.0, 2.6, '', fc='#f6f7f2')
ax.text(8.7, 5.75, 'Служебные функции', fontsize=9, fontweight='bold')
for i, t in enumerate(['Выбор модели\nиз списка с метриками',
                       'Фильтры и поиск\nв архиве данных',
                       'Сортировка OLAP\nи экспорт CSV',
                       'Просмотр листов\nаналитики']):
    box(ax, 8.8, 5.0 - i * 0.62, 2.6, 0.55, t, fs=7.5)
plt.tight_layout(); plt.savefig('diagram_desktop_func.png', dpi=300, bbox_inches='tight'); plt.close()

#  Рисунок 4.7 — структурная схема чатбота 
fig, ax = new_fig()
top = ['Пользователь Telegram', 'Telegram API (HTTPS / TLS)', 'Диспетчер aiogram 3',
       'Внешние middleware:\nRateLimit → Auth → Audit',
       'Обработчики: команды, callback,\nFSM-диалог диагностики']
for i, t in enumerate(top):
    box(ax, 3.5, 6.2 - i * 0.95, 5.0, 0.7, t, fs=9,
        fc='#ffe8d9' if i == 0 else SURF)
    if i:
        arrow(ax, (6.0, 6.2 - (i - 1) * 0.95), (6.0, 6.9 - i * 0.95))
subs = ['ML-ядро:\nall_models.pkl,\nscaler.pkl',
        'SQLite:\nusers, history,\naudit',
        'Fernet:\nшифрование\nистории',
        'Артефакты:\nOLAP csv,\nPNG-графики']
for i, t in enumerate(subs):
    box(ax, 0.7 + i * 2.85, 0.8, 2.5, 1.3, t, fs=8)
    arrow(ax, (6.0, 2.4), (1.95 + i * 2.85, 2.15))
plt.tight_layout(); plt.savefig('diagram_bot.png', dpi=300, bbox_inches='tight'); plt.close()
print('✅ Схемы сохранены: diagram_desktop_struct.png, diagram_desktop_func.png, diagram_bot.png')