import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent                      # PredictiveMaintenanceApp/
load_dotenv(BASE_DIR / ".env")

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
ADMIN_IDS = {int(x) for x in os.getenv("ADMIN_IDS", "").replace(";", ",").split(",")
             if x.strip().isdigit()}
FERNET_KEY = os.getenv("FERNET_KEY", "").strip()

DB_PATH = BASE_DIR / "bot.db"
KEY_PATH = BASE_DIR / "secret.key"
LOG_PATH = BASE_DIR / "bot.log"
OLAP_PATH = MODEL_DIR / "model_comparison_olap.csv"

FEATURES = ['Type', 'Air temperature [K]', 'Process temperature [K]',
            'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
TYPE_MAP = {'L': 0, 'M': 1, 'H': 2}
RANGES = {'air': (290.0, 315.0), 'proc': (300.0, 320.0), 'rpm': (500, 3500),
          'torque': (0.0, 100.0), 'wear': (0, 300)}

RU = {'No Failure': 'ОТКАЗА НЕТ', 'Heat Dissipation Failure': 'ПЕРЕГРЕВ',
      'Power Failure': 'СБОЙ МОЩНОСТИ', 'Overstrain Failure': 'ПЕРЕГРУЗКА',
      'Tool Wear Failure': 'ИЗНОС ИНСТРУМЕНТА', 'Random Failures': 'СЛУЧАЙНЫЙ ОТКАЗ'}
CODE = {'No Failure': 'КЛ-00', 'Heat Dissipation Failure': 'КЛ-01',
        'Power Failure': 'КЛ-02', 'Overstrain Failure': 'КЛ-03',
        'Tool Wear Failure': 'КЛ-04', 'Random Failures': 'КЛ-05'}
RECOMMEND = {
    'No Failure': 'Станок в штатном режиме. Продолжайте плановое ТО.',
    'Heat Dissipation Failure': 'Проверьте контур охлаждения, снизьте температуру процесса и обороты.',
    'Power Failure': 'Мощность резания вне допуска. Скорректируйте момент или обороты.',
    'Overstrain Failure': 'Перегрузка узла. Замените инструмент или снизьте нагрузку.',
    'Tool Wear Failure': 'Критический износ. Требуется замена оснастки.',
    'Random Failures': 'Возможен случайный отказ. Назначьте внеплановую диагностику.'}

PRESETS = {
    'norm':   ('НОРМА',          {'type': 'L', 'air': 298.5, 'proc': 308.6, 'rpm': 1500, 'torque': 40.0, 'wear': 50}),
    'heat':   ('ПЕРЕГРЕВ',       {'type': 'M', 'air': 303.0, 'proc': 310.6, 'rpm': 1300, 'torque': 50.0, 'wear': 120}),
    'strain': ('ПЕРЕГРУЗКА',     {'type': 'L', 'air': 300.0, 'proc': 310.0, 'rpm': 1400, 'torque': 60.0, 'wear': 230}),
    'power':  ('ПИК МОЩНОСТИ',   {'type': 'M', 'air': 298.0, 'proc': 308.0, 'rpm': 1400, 'torque': 70.0, 'wear': 100}),
}

CHARTS = [('Распределения (EDA)', 'eda_plots.png'),
          ('Матрица корреляций', 'correlation_heatmap.png'),
          ('Сравнение моделей', 'model_comparison.png'),
          ('Матрица ошибок', 'confusion_matrix.png'),
          ('Важность признаков', 'feature_importances.png')]

HISTORY_LIMIT = 10