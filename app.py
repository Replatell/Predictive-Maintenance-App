import sys
import os
import numpy as np
import pandas as pd
import joblib

from PySide6.QtCore import (Qt, QTimer, QTime, QModelIndex, QAbstractTableModel,
                            QSortFilterProxyModel, QPointF, QRectF, Signal)
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QFont, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QDoubleSpinBox, QSpinBox, QFrame,
    QStackedWidget, QTableView, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView, QScrollArea, QLineEdit, QMessageBox, QFileDialog,
    QButtonGroup, QProgressBar, QCheckBox
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MONO = "Consolas"

FEATURES = ['Type', 'Air temperature [K]', 'Process temperature [K]',
            'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
TYPE_MAP = {'L': 0, 'M': 1, 'H': 2}

RU = {
    'No Failure': 'ОТКАЗА НЕТ',
    'Heat Dissipation Failure': 'ПЕРЕГРЕВ',
    'Power Failure': 'СБОЙ МОЩНОСТИ',
    'Overstrain Failure': 'ПЕРЕГРУЗКА',
    'Tool Wear Failure': 'ИЗНОС ИНСТРУМЕНТА',
    'Random Failures': 'СЛУЧАЙНЫЙ ОТКАЗ',
}
RECOMMEND = {
    'No Failure': 'Станок в штатном режиме. Продолжайте плановое ТО по регламенту.',
    'Heat Dissipation Failure': 'Недостаточный теплоотвод. Проверьте контур охлаждения, снизьте температуру процесса и обороты шпинделя.',
    'Power Failure': 'Мощность резания вне допуска. Скорректируйте крутящий момент или частоту вращения.',
    'Overstrain Failure': 'Перегрузка узла: момент × износ выше предела. Замените инструмент или снизьте нагрузку.',
    'Tool Wear Failure': 'Критический износ инструмента. Требуется немедленная замена оснастки.',
    'Random Failures': 'Возможен случайный отказ. Назначьте внеплановую диагностику узла.',
}
CODE = {
    'No Failure': 'КЛ-00', 'Heat Dissipation Failure': 'КЛ-01',
    'Power Failure': 'КЛ-02', 'Overstrain Failure': 'КЛ-03',
    'Tool Wear Failure': 'КЛ-04', 'Random Failures': 'КЛ-05',
}
COLORS = {
    'No Failure': '#0f8a4d',
    'Heat Dissipation Failure': '#d64545',
    'Power Failure': '#e8590c',
    'Overstrain Failure': '#b45309',
    'Tool Wear Failure': '#7048e8',
    'Random Failures': '#5f6b7a',
}
MODEL_NAMES = {
    'LogisticRegression': 'Logistic Regression',
    'DecisionTreeClassifier': 'Decision Tree',
    'RandomForestClassifier': 'Random Forest',
    'GradientBoostingClassifier': 'Gradient Boosting',
    'KNeighborsClassifier': 'KNN',
}

INK = '#1a1d21'; PAPER = '#f1f2ee'; SURF = '#ffffff'
ORANGE = '#e8590c'; BLUE = '#1c5d99'; MUTED = '#5c6672'
LINE = '#d8dbd2'; TRACK = '#eceee8'


class HazardStrip(QWidget):
    def __init__(self, h=8):
        super().__init__()
        self.setFixedHeight(h)

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(INK))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(ORANGE))
        for x in range(-h, w + h, 22):
            p.drawPolygon(QPolygonF([
                QPointF(x, h), QPointF(x + 10, h),
                QPointF(x + 10 + h, 0), QPointF(x + h, 0)]))
        p.end()


class GridBG(QWidget):
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(PAPER))
        r = self.rect()
        for i, x in enumerate(range(0, r.width(), 26)):
            p.setPen(QPen(QColor('#dde0d4' if i % 5 == 0 else '#e7e9e0'), 1))
            p.drawLine(x, 0, x, r.height())
        for i, y in enumerate(range(0, r.height(), 26)):
            p.setPen(QPen(QColor('#dde0d4' if i % 5 == 0 else '#e7e9e0'), 1))
            p.drawLine(0, y, r.width(), y)
        p.end()


class LedBar(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(18)
        self.value = 0.0
        self.color = QColor(MUTED)

    def set_state(self, value, color):
        self.value = max(0.0, min(1.0, value))
        self.color = QColor(color)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        n = 26
        gap = 3
        cw = (w - (n - 1) * gap) / n
        filled = int(round(self.value * n))
        for i in range(n):
            x = i * (cw + gap)
            p.fillRect(QRectF(x, 0, cw, h),
                       self.color if i < filled else QColor('#e4e6df'))
        p.setPen(QPen(QColor(INK), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(0, 0, w - 1, h - 1)
        p.end()


class F1Bars(QWidget):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.setMinimumHeight(40)

    def set_data(self, rows):
        self.rows = rows
        self.setMinimumHeight(max(40, len(rows) * 32 + 8))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        if not self.rows:
            p.setPen(QColor(MUTED))
            p.setFont(QFont(MONO, 10))
            p.drawText(self.rect(), Qt.AlignCenter, "НЕТ ДАННЫХ — ЗАПУСТИТЕ 02_model_training.py")
            p.end()
            return
        x0, x1 = 190, w - 80
        f = QFont(MONO, 9)
        fb = QFont(MONO, 9, QFont.Bold)
        for i, (name, val, best) in enumerate(self.rows):
            y = 6 + i * 32
            p.setFont(f)
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(0, y, 26, 22), Qt.AlignVCenter | Qt.AlignLeft, f"{i + 1:02d}")
            p.setPen(QColor(INK))
            p.setFont(fb if best else f)
            p.drawText(QRectF(30, y, x0 - 36, 22), Qt.AlignVCenter | Qt.AlignLeft, name)
            p.fillRect(QRectF(x0, y + 4, x1 - x0, 14), QColor(TRACK))
            p.setPen(QPen(QColor(INK), 1))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(x0, y + 4, x1 - x0, 14))
            p.fillRect(QRectF(x0 + 1, y + 5, max(0, (x1 - x0 - 2) * val), 12),
                       QColor(ORANGE if best else BLUE))
            p.setFont(fb)
            p.setPen(QColor(ORANGE if best else INK))
            p.drawText(QRectF(x1 + 8, y, 70, 22), Qt.AlignVCenter | Qt.AlignLeft, f"{val:.4f}")
        p.end()


class PandasModel(QAbstractTableModel):
    def __init__(self, df=None, highlight_row=None):
        super().__init__()
        self._df = df if df is not None else pd.DataFrame()
        self._highlight = highlight_row
        self._ft_col = self._col('Failure Type')
        self._tg_col = self._col('Target')

    def _col(self, name):
        return list(self._df.columns).index(name) if name in self._df.columns else None

    def set_df(self, df, highlight_row=None):
        self.beginResetModel()
        self._df = df
        self._highlight = highlight_row
        self._ft_col = self._col('Failure Type')
        self._tg_col = self._col('Target')
        self.endResetModel()

    def dataframe(self):
        return self._df

    def rowCount(self, parent=QModelIndex()):
        return len(self._df)

    def columnCount(self, parent=QModelIndex()):
        return len(self._df.columns)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        v = self._df.iloc[index.row(), index.column()]
        if role == Qt.DisplayRole:
            if isinstance(v, float):
                return f"{v:.4f}".rstrip('0').rstrip('.')
            return str(v)
        if role == Qt.TextAlignmentRole:
            if isinstance(v, (int, float, np.number)):
                return int(Qt.AlignRight | Qt.AlignVCenter)
            return int(Qt.AlignLeft | Qt.AlignVCenter)
        if role == Qt.ForegroundRole:
            if self._ft_col is not None and index.column() == self._ft_col:
                return QColor(COLORS.get(str(v), INK))
            if self._tg_col is not None and index.column() == self._tg_col and v == 1:
                return QColor('#d64545')
        if role == Qt.BackgroundRole and self._highlight is not None and index.row() == self._highlight:
            return QColor('#ffe8d9')
        if role == Qt.FontRole:
            if (self._highlight is not None and index.row() == self._highlight) or \
               (self._ft_col is not None and index.column() == self._ft_col):
                f = QFont(MONO, 9)
                f.setBold(True)
                return f
            return QFont(MONO, 9)
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return str(self._df.columns[section])
        return str(section + 1)

    def flags(self, index):
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable


def section(num, title):
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(10)
    n = QLabel(num)
    n.setFont(QFont(MONO, 10, QFont.Bold))
    n.setStyleSheet(f"color:{ORANGE};")
    t = QLabel(title)
    t.setStyleSheet("font-weight:800; font-size:13px; letter-spacing:1px;")
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setStyleSheet(f"color:{LINE};")
    h.addWidget(n)
    h.addWidget(t)
    h.addWidget(line, 1)
    return w


def card():
    f = QFrame()
    f.setObjectName("card")
    return f


class PredictPage(QWidget):
    DEFAULTS = ('L', 298.5, 308.6, 1500, 40.0, 50)
    model_changed = Signal(str)

    def __init__(self, models, scaler, model_name):
        super().__init__()
        self.models = models or {}
        self.scaler = scaler
        self.model_name = model_name if model_name in self.models else (
            list(self.models)[0] if self.models else None)
        self.model = self.models.get(self.model_name)
        self._prob_rows = {}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(140)
        self._timer.timeout.connect(lambda: self.run_predict(True))

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(14)

        sel = QHBoxLayout()
        sel.setSpacing(10)
        sl = QLabel("АЛГОРИТМ КЛАССИФИКАЦИИ:")
        sl.setStyleSheet("font-weight:800; font-size:12px; letter-spacing:1px;")
        self.model_combo = QComboBox()
        self.model_combo.addItems(list(self.models.keys()))
        if self.model_name:
            self.model_combo.setCurrentText(self.model_name)
        self.model_combo.setMinimumWidth(260)
        self.model_combo.setFont(QFont(MONO, 10, QFont.Bold))
        self.model_info = QLabel("")
        self.model_info.setObjectName("muted")
        self.model_info.setFont(QFont(MONO, 9))
        sel.addWidget(sl)
        sel.addWidget(self.model_combo)
        sel.addWidget(self.model_info, 1)
        root.addLayout(sel)

        root.addWidget(section("01", "РЕЗУЛЬТАТ ДИАГНОСТИКИ"))
        verdict = card()
        vh = QHBoxLayout(verdict)
        vh.setContentsMargins(0, 0, 0, 0)
        vh.setSpacing(0)
        self.stamp_edge = QFrame()
        self.stamp_edge.setFixedWidth(10)
        self.stamp_edge.setStyleSheet(f"background:{MUTED};")
        vh.addWidget(self.stamp_edge)

        left = QVBoxLayout()
        left.setContentsMargins(18, 14, 18, 14)
        left.setSpacing(4)
        self.code_chip = QLabel("КЛ-··")
        self.code_chip.setFont(QFont(MONO, 10, QFont.Bold))
        self.code_chip.setStyleSheet(f"color:{MUTED}; border:1px solid {INK}; padding:2px 8px;")
        self.code_chip.setFixedWidth(70)
        self.stamp = QLabel("ОЖИДАНИЕ")
        self.stamp.setStyleSheet(f"font-size:30px; font-weight:900; color:{INK}; letter-spacing:1px;")
        self.stamp_en = QLabel("—")
        self.stamp_en.setFont(QFont(MONO, 9))
        self.stamp_en.setStyleSheet(f"color:{MUTED};")
        left.addWidget(self.code_chip)
        left.addWidget(self.stamp)
        left.addWidget(self.stamp_en)
        vw = QWidget(); vw.setLayout(left)
        vh.addWidget(vw, 2)

        mid = QVBoxLayout()
        mid.setContentsMargins(8, 14, 18, 14)
        mid.setSpacing(6)
        self.rec = QLabel("Задайте параметры на панели ниже и запустите диагностику.")
        self.rec.setWordWrap(True)
        self.rec.setStyleSheet(f"color:{INK}; font-size:13px;")
        led_cap = QLabel("УВЕРЕННОСТЬ МОДЕЛИ")
        led_cap.setStyleSheet(f"color:{MUTED}; font-size:10px; font-weight:700; letter-spacing:1px;")
        self.led = LedBar()
        self.conf_lbl = QLabel("0.0 %")
        self.conf_lbl.setFont(QFont(MONO, 20, QFont.Bold))
        self.conf_lbl.setStyleSheet(f"color:{INK};")
        row = QHBoxLayout()
        row.addWidget(self.led, 1)
        row.addWidget(self.conf_lbl)
        mid.addWidget(self.rec, 1)
        mid.addWidget(led_cap)
        mid.addLayout(row)
        mw = QWidget(); mw.setLayout(mid)
        vh.addWidget(mw, 3)
        root.addWidget(verdict)

        root.addWidget(section("02", "ПАНЕЛЬ ПАРАМЕТРОВ · 6 КАНАЛОВ"))
        bench = card()
        bg = QGridLayout(bench)
        bg.setContentsMargins(14, 12, 14, 12)
        bg.setHorizontalSpacing(14)
        bg.setVerticalSpacing(12)

        self.type_combo = QComboBox()
        self.type_combo.addItems(['L', 'M', 'H'])
        self.type_combo.setFont(QFont(MONO, 14, QFont.Bold))
        self.type_combo.setMinimumHeight(44)
        bg.addWidget(self._channel("КАНАЛ A · ТИП СТАНКА", self.type_combo), 0, 0)

        self.air = self._spin(290.0, 315.0, 298.5, 0.1, " K")
        bg.addWidget(self._channel("КАНАЛ B · T ВОЗДУХА", self.air), 0, 1)
        self.proc = self._spin(300.0, 320.0, 308.6, 0.1, " K")
        bg.addWidget(self._channel("КАНАЛ C · T ПРОЦЕССА", self.proc), 0, 2)
        self.rpm = self._spin(500, 3500, 1500, 10, " об/мин", intg=True)
        bg.addWidget(self._channel("КАНАЛ D · ОБОРОТЫ", self.rpm), 1, 0)
        self.torque = self._spin(0.0, 100.0, 40.0, 0.5, " Н·м")
        bg.addWidget(self._channel("КАНАЛ E · МОМЕНТ", self.torque), 1, 1)
        self.wear = self._spin(0, 300, 50, 1, " мин", intg=True)
        bg.addWidget(self._channel("КАНАЛ F · ИЗНОС", self.wear), 1, 2)
        root.addWidget(bench)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        presets = [
            ("НОРМА", ('L', 298.5, 308.6, 1500, 40.0, 50)),
            ("ПЕРЕГРЕВ", ('M', 303.0, 310.6, 1300, 50.0, 120)),
            ("ПЕРЕГРУЗКА", ('L', 300.0, 310.0, 1400, 60.0, 230)),
            ("ПИК МОЩНОСТИ", ('M', 298.0, 308.0, 1400, 70.0, 100)),
        ]
        for name, vals in presets:
            b = QPushButton(name)
            b.setObjectName("key")
            b.clicked.connect(lambda checked=False, v=vals: self.apply_values(v))
            ctrl.addWidget(b)
        reset = QPushButton("СБРОС")
        reset.setObjectName("key")
        reset.clicked.connect(lambda: self.apply_values(self.DEFAULTS))
        ctrl.addWidget(reset)
        ctrl.addStretch()
        self.auto = QCheckBox("АВТОПРОГНОЗ")
        self.auto.setChecked(True)
        self.auto.setFont(QFont(MONO, 9, QFont.Bold))
        ctrl.addWidget(self.auto)
        self.run_btn = QPushButton("▶  ЗАПУСТИТЬ ДИАГНОСТИКУ")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(lambda: self.run_predict(True))
        ctrl.addWidget(self.run_btn)
        root.addLayout(ctrl)

        bottom = QHBoxLayout()
        bottom.setSpacing(14)

        probs_card = card()
        pv = QVBoxLayout(probs_card)
        pv.setContentsMargins(14, 12, 14, 12)
        pv.setSpacing(8)
        pv.addWidget(section("03", "ВЕДОМОСТЬ ВЕРОЯТНОСТЕЙ"))
        self.probs_box = QVBoxLayout()
        self.probs_box.setSpacing(6)
        pv.addLayout(self.probs_box)
        pv.addStretch()
        bottom.addWidget(probs_card, 5)

        hist_card = card()
        hv = QVBoxLayout(hist_card)
        hv.setContentsMargins(14, 12, 14, 12)
        hv.setSpacing(8)
        hv.addWidget(section("04", "ЖУРНАЛ ДИАГНОСТИК"))
        self.hist = QTableWidget(0, 7)
        self.hist.setHorizontalHeaderLabels(["ВРЕМЯ", "ТИП", "ОБ/МИН", "Н·М", "ИЗНОС", "ВЕРДИКТ", "УВЕР."])
        self.hist.verticalHeader().setVisible(False)
        self.hist.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.hist.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.hist.setShowGrid(False)
        self.hist.setAlternatingRowColors(True)
        hh = self.hist.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Stretch)
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.hist.setFont(QFont(MONO, 9))
        hv.addWidget(self.hist, 1)
        bottom.addWidget(hist_card, 6)
        root.addLayout(bottom, 1)

        self.type_combo.currentIndexChanged.connect(self._changed)
        for sp in (self.air, self.proc, self.rpm, self.torque, self.wear):
            sp.valueChanged.connect(self._changed)
        self.model_combo.currentTextChanged.connect(self._on_model_switch)
        self._refresh_model_info()
        self.run_predict(False)

    def _spin(self, lo, hi, val, step, suffix, intg=False):
        s = QSpinBox() if intg else QDoubleSpinBox()
        s.setRange(lo, hi)
        if not intg:
            s.setDecimals(1)
        s.setSingleStep(step)
        s.setValue(val)
        s.setSuffix(suffix)
        s.setFont(QFont(MONO, 15, QFont.Bold))
        s.setFixedHeight(44)
        return s

    def _channel(self, title, widget, hint=None, lo=None, hi=None):
        f = QFrame()
        f.setObjectName("channel")
        v = QVBoxLayout(f)
        v.setContentsMargins(12, 10, 12, 12)
        v.setSpacing(8)
        t = QLabel(title)
        t.setStyleSheet(f"color:{MUTED}; font-size:10px; font-weight:800; letter-spacing:1px;")
        v.addWidget(t)
        v.addWidget(widget)
        v.addStretch(1)
        return f

    def _changed(self):
        if self.auto.isChecked():
            self._timer.start()

    def apply_values(self, vals):
        t, air, proc, rpm, torque, wear = vals
        widgets = [self.type_combo, self.air, self.proc, self.rpm, self.torque, self.wear]
        for w in widgets:
            w.blockSignals(True)
        self.type_combo.setCurrentText(t)
        self.air.setValue(air); self.proc.setValue(proc)
        self.rpm.setValue(rpm); self.torque.setValue(torque); self.wear.setValue(wear)
        for w in widgets:
            w.blockSignals(False)
        self.run_predict(True)

    def _on_model_switch(self, name):
        if name not in self.models:
            return
        self.model_name = name
        self.model = self.models[name]
        self._refresh_model_info()
        self.model_changed.emit(name)
        self.run_predict(False)

    def _refresh_model_info(self):
        if not self.models:
            self.model_info.setText("модели не загружены — выполните 02_model_training.py")
            return
        if len(self.models) == 1:
            self.model_info.setText("доступна только лучшая модель — перезапустите 02_model_training.py")
            return
        try:
            df = pd.read_csv(os.path.join(BASE_DIR, 'model_comparison_olap.csv'),
                             sep=None, engine='python')
            r = df[df['Model'] == self.model_name]
            if len(r):
                r = r.iloc[0]
                self.model_info.setText(
                    f"Accuracy {r['Accuracy']:.4f} · F1 {r['F1-Score (macro)']:.4f} "
                    f"· ROC-AUC {r['ROC-AUC (ovr)']:.4f}")
                return
        except Exception:
            pass
        self.model_info.setText(type(self.model).__name__ if self.model else "")

    def _build_prob_rows(self, classes):
        while self.probs_box.count():
            it = self.probs_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self._prob_rows = {}
        for cls in classes:
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(8)
            code = QLabel(CODE.get(cls, '··'))
            code.setFont(QFont(MONO, 8, QFont.Bold))
            code.setStyleSheet(f"color:{COLORS.get(cls, MUTED)};")
            code.setFixedWidth(44)
            name = QLabel(RU.get(cls, cls))
            name.setStyleSheet("font-size:11px; font-weight:700;")
            name.setFixedWidth(150)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(0)
            bar.setFixedHeight(16)
            bar.setTextVisible(False)
            bar.setStyleSheet(
                f"QProgressBar{{background:{TRACK};border:1px solid {INK};}}"
                f"QProgressBar::chunk{{background:{COLORS.get(cls, BLUE)};}}")
            pct = QLabel("0.0%")
            pct.setFont(QFont(MONO, 9, QFont.Bold))
            pct.setFixedWidth(58)
            pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            h.addWidget(code); h.addWidget(name); h.addWidget(bar, 1); h.addWidget(pct)
            self.probs_box.addWidget(row)
            self._prob_rows[cls] = (bar, pct, name)

    def run_predict(self, record):
        if self.model is None or self.scaler is None:
            self.stamp.setText("НЕТ МОДЕЛИ")
            self.stamp.setStyleSheet(f"font-size:30px; font-weight:900; color:#d64545;")
            self.stamp_en.setText("best_model.pkl / scaler.pkl не загружены")
            self.rec.setText("Сначала выполните обучение: python 02_model_training.py")
            if record:
                QMessageBox.warning(self, "Модель не загружена",
                                    "Запустите 02_model_training.py и перезапустите приложение.")
            return

        row = [TYPE_MAP[self.type_combo.currentText()],
               self.air.value(), self.proc.value(),
               self.rpm.value(), self.torque.value(), self.wear.value()]
        X = pd.DataFrame([row], columns=FEATURES)
        Xs = self.scaler.transform(X)
        proba = self.model.predict_proba(Xs)[0]
        classes = list(self.model.classes_)
        if set(self._prob_rows.keys()) != set(classes):
            self._build_prob_rows(classes)
        best_i = int(np.argmax(proba))
        best = classes[best_i]
        p = float(proba[best_i])
        col = COLORS.get(best, MUTED)

        self.stamp.setText(RU.get(best, best))
        self.stamp.setStyleSheet(f"font-size:30px; font-weight:900; color:{col}; letter-spacing:1px;")
        self.stamp_edge.setStyleSheet(f"background:{col};")
        self.code_chip.setText(CODE.get(best, 'КЛ-··'))
        self.code_chip.setStyleSheet(f"color:{col}; border:1px solid {col}; padding:2px 8px;")
        self.stamp_en.setText(f"{best} · {self.model_name}")
        self.conf_lbl.setText(f"{p * 100:.1f} %")
        self.conf_lbl.setStyleSheet(f"color:{col};")
        self.led.set_state(p, col)
        self.rec.setText(RECOMMEND.get(best, ""))

        for cls, (bar, pct, name) in self._prob_rows.items():
            v = float(proba[classes.index(cls)])
            bar.setValue(int(v * 1000))
            pct.setText(f"{v * 100:.1f}%")
            f = QFont("Segoe UI", 9)
            f.setBold(cls == best)
            name.setFont(f)

        if record:
            self.hist.insertRow(0)
            vals = [QTime.currentTime().toString("HH:mm:ss"),
                    self.type_combo.currentText(), str(self.rpm.value()),
                    f"{self.torque.value():.1f}", str(self.wear.value()),
                    RU.get(best, best), f"{p * 100:.1f}%"]
            for c, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                it.setFont(QFont(MONO, 9))
                if c == 5:
                    it.setForeground(QColor(col))
                    it.setFont(QFont(MONO, 9, QFont.Bold))
                self.hist.setItem(0, c, it)
            self.hist.setRowHeight(0, 26)
            while self.hist.rowCount() > 40:
                self.hist.removeRow(self.hist.rowCount() - 1)


class DataPage(QWidget):
    def __init__(self, df):
        super().__init__()
        self.df = df
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(12)
        lay.addWidget(section("02", "АРХИВ НАБЛЮДЕНИЙ"))

        bar = QHBoxLayout()
        bar.setSpacing(10)
        bar.addWidget(QLabel("ОТКАЗ:"))
        self.ft = QComboBox()
        items = ["Все"]
        if not df.empty and 'Failure Type' in df.columns:
            items += sorted(df['Failure Type'].unique().tolist())
        self.ft.addItems(items)
        self.ft.setMinimumWidth(230)
        bar.addWidget(self.ft)
        bar.addWidget(QLabel("ТИП:"))
        self.tp = QComboBox()
        self.tp.addItems(["Все", "L", "M", "H"])
        bar.addWidget(self.tp)
        bar.addWidget(QLabel("ПОИСК ID:"))
        self.search = QLineEdit()
        self.search.setPlaceholderText("например L47181")
        self.search.setMaximumWidth(200)
        bar.addWidget(self.search)
        bar.addStretch()
        self.count = QLabel("")
        self.count.setFont(QFont(MONO, 10, QFont.Bold))
        self.count.setStyleSheet(f"color:{BLUE};")
        bar.addWidget(self.count)
        lay.addLayout(bar)

        self.pmodel = PandasModel(df)
        proxy = QSortFilterProxyModel()
        proxy.setSourceModel(self.pmodel)
        self.table = QTableView()
        self.table.setModel(proxy)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table, 1)

        self.ft.currentTextChanged.connect(self.apply_filter)
        self.tp.currentTextChanged.connect(self.apply_filter)
        self.search.textChanged.connect(self.apply_filter)
        self.count.setText(f"ЗАПИСЕЙ: {len(df)}")

    def apply_filter(self):
        if self.df.empty:
            return
        d = self.df
        ft = self.ft.currentText()
        if ft != "Все":
            d = d[d['Failure Type'] == ft]
        tp = self.tp.currentText()
        if tp != "Все":
            d = d[d['Type'] == tp]
        q = self.search.text().strip()
        if q:
            d = d[d['Product ID'].str.contains(q, case=False, na=False)]
        self.pmodel.set_df(d.reset_index(drop=True))
        self.count.setText(f"ЗАПИСЕЙ: {len(d)}")


class ModelsPage(QWidget):
    def __init__(self, olap_path, best_name):
        super().__init__()
        self.olap_path = olap_path
        self.best_name = best_name
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(12)
        lay.addWidget(section("03", "ИСПЫТАНИЯ МОДЕЛЕЙ · OLAP"))

        top = QHBoxLayout()
        top.setSpacing(10)
        self.best_lbl = QLabel(f"ЛИДЕР ИСПЫТАНИЙ: {best_name}")
        self.best_lbl.setFont(QFont(MONO, 10, QFont.Bold))
        self.best_lbl.setStyleSheet(f"color:{ORANGE}; border:2px solid {ORANGE}; padding:4px 10px;")
        top.addWidget(self.best_lbl)
        top.addStretch()
        rb = QPushButton("ОБНОВИТЬ")
        rb.setObjectName("key")
        rb.clicked.connect(self.reload)
        eb = QPushButton("ЭКСПОРТ CSV")
        eb.setObjectName("key")
        eb.clicked.connect(self.export)
        top.addWidget(rb)
        top.addWidget(eb)
        lay.addLayout(top)

        chart_card = card()
        cv = QVBoxLayout(chart_card)
        cv.setContentsMargins(14, 12, 14, 12)
        cv.addWidget(section("F1", "ДИАГРАММА F1-MACRO"))
        self.bars = F1Bars()
        cv.addWidget(self.bars)
        lay.addWidget(chart_card)

        self.pmodel = PandasModel()
        proxy = QSortFilterProxyModel()
        proxy.setSourceModel(self.pmodel)
        self.table = QTableView()
        self.table.setModel(proxy)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        lay.addWidget(self.table, 1)
        self.reload()

    def reload(self):
        if os.path.exists(self.olap_path):
            df = pd.read_csv(self.olap_path, sep=None, engine='python')
            best_row = None
            rows = []
            if 'F1-Score (macro)' in df.columns and len(df):
                best_row = int(df['F1-Score (macro)'].idxmax())
                self.best_lbl.setText(f"ЛИДЕР ИСПЫТАНИЙ: {df.iloc[best_row]['Model']}")
                ordered = df.sort_values('F1-Score (macro)', ascending=False)
                for i, r in ordered.iterrows():
                    rows.append((str(r['Model']), float(r['F1-Score (macro)']), i == best_row))
            self.pmodel.set_df(df, highlight_row=best_row)
            self.bars.set_data(rows)
        else:
            self.best_lbl.setText("НЕТ ПРОТОКОЛА — ЗАПУСТИТЕ 02_model_training.py")
            self.bars.set_data([])

    def export(self):
        if self.pmodel.dataframe().empty:
            QMessageBox.information(self, "Экспорт", "Таблица пуста — сначала обновите протокол.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт протокола", os.path.join(BASE_DIR, "model_comparison_export.csv"),
            "CSV (*.csv)")
        if path:
            self.pmodel.dataframe().to_csv(path, index=False, sep=';')
            QMessageBox.information(self, "Экспорт", "Протокол сохранён.")


class AnalyticsPage(QWidget):
    CHARTS = [
        ("РАСПРЕДЕЛЕНИЯ", "eda_plots.png"),
        ("КОРРЕЛЯЦИИ", "correlation_heatmap.png"),
        ("СРАВНЕНИЕ", "model_comparison.png"),
        ("МАТРИЦА ОШИБОК", "confusion_matrix.png"),
        ("ВАЖНОСТЬ ПРИЗНАКОВ", "feature_importances.png"),
    ]

    def __init__(self):
        super().__init__()
        self._pix = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(12)
        lay.addWidget(section("04", "ЧЕРТЕЖИ ИССЛЕДОВАНИЯ"))

        tabs = QHBoxLayout()
        tabs.setSpacing(6)
        self.group = QButtonGroup(self)
        for i, (name, _) in enumerate(self.CHARTS):
            b = QPushButton(f"Л{i + 1:02d} · {name}")
            b.setObjectName("sheet_tab")
            b.setCheckable(True)
            self.group.addButton(b, i)
            tabs.addWidget(b)
        tabs.addStretch()
        lay.addLayout(tabs)
        self.group.button(0).setChecked(True)

        self.sheet = QFrame()
        self.sheet.setObjectName("sheet")
        sv = QVBoxLayout(self.sheet)
        sv.setContentsMargins(2, 2, 2, 2)
        sv.setSpacing(0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.setContentsMargins(10, 10, 10, 10)
        self.img = QLabel()
        self.img.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        self.img.setStyleSheet(f"color:{MUTED}; font-family:{MONO};")
        il.addWidget(self.img)
        il.addStretch()
        self.scroll.setWidget(inner)
        sv.addWidget(self.scroll, 1)

        cap = QFrame()
        cap.setObjectName("sheet_cap")
        ch = QHBoxLayout(cap)
        ch.setContentsMargins(10, 6, 10, 6)
        self.cap_left = QLabel("ЛИСТ 01")
        self.cap_left.setFont(QFont(MONO, 9, QFont.Bold))
        self.cap_right = QLabel("")
        self.cap_right.setFont(QFont(MONO, 9))
        self.cap_right.setStyleSheet(f"color:{MUTED};")
        ch.addWidget(self.cap_left)
        ch.addStretch()
        ch.addWidget(self.cap_right)
        sv.addWidget(cap)
        lay.addWidget(self.sheet, 1)

        self.group.idClicked.connect(self.load_chart)
        self.load_chart(0)

    def load_chart(self, i):
        name, fname = self.CHARTS[i]
        self.cap_left.setText(f"ЛИСТ {i + 1:02d}")
        self.cap_right.setText(f"{name} · {fname} · МАСШТАБ АВТО")
        path = os.path.join(BASE_DIR, fname)
        if os.path.exists(path):
            self._pix = QPixmap(path)
            self.img.setText("")
        else:
            self._pix = None
            self.img.setText("ЧЕРТЁЖ НЕ НАЙДЕН\nзапустите 01_eda_analysis.py и 02_model_training.py")
        self.rescale()

    def rescale(self):
        if self._pix is not None:
            w = self.scroll.viewport().width() - 24
            if w > 100:
                self.img.setPixmap(self._pix.scaledToWidth(w, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.rescale()


class MainWindow(QMainWindow):
    def _pick_default_model(self):
        if not self.models:
            return "НЕ ЗАГРУЖЕНА"
        try:
            df = pd.read_csv(os.path.join(BASE_DIR, 'model_comparison_olap.csv'),
                             sep=None, engine='python')
            best = df.loc[df['F1-Score (macro)'].idxmax(), 'Model']
            if best in self.models:
                return best
        except Exception:
            pass
        return list(self.models.keys())[0]

    def _on_model_changed(self, name):
        self.model_name = name
        self.ml.setText(f"МОДЕЛЬ: {name.upper()}")

    def __init__(self):
        super().__init__()
        self.setWindowTitle("ЦЕХ·КОНТРОЛЬ · пульт классификации отказов оборудования")
        self.resize(1320, 860)
        self.setMinimumSize(1180, 760)

        self.models = {}
        self.scaler = None
        try:
            self.scaler = joblib.load(os.path.join(BASE_DIR, 'scaler.pkl'))
        except Exception:
            pass
        try:
            self.models = joblib.load(os.path.join(BASE_DIR, 'all_models.pkl'))
        except Exception:
            self.models = {}
        if not self.models:
            try:
                m = joblib.load(os.path.join(BASE_DIR, 'best_model.pkl'))
                self.models = {MODEL_NAMES.get(type(m).__name__, type(m).__name__): m}
            except Exception:
                self.models = {}
        self.model_name = self._pick_default_model()
        try:
            self.df = pd.read_csv(os.path.join(BASE_DIR, 'predictive_maintenance.csv'))
        except Exception:
            self.df = pd.DataFrame()

        central = GridBG()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        top = QFrame()
        top.setObjectName("topbar")
        top.setFixedHeight(62)
        th = QHBoxLayout(top)
        th.setContentsMargins(20, 0, 20, 0)
        th.setSpacing(6)
        brand = QLabel("ЦЕХ·КОНТРОЛЬ")
        brand.setObjectName("brand")
        brand.setStyleSheet("background: transparent;")
        th.addWidget(brand)
        th.addSpacing(26)

        self.stack = QStackedWidget()
        group = QButtonGroup(self)
        self.predict_page = PredictPage(self.models, self.scaler, self.model_name)
        self.predict_page.model_changed.connect(self._on_model_changed)
        pages = [
            ("01 · ПРОГНОЗ", self.predict_page),
            ("02 · ДАННЫЕ", DataPage(self.df)),
            ("03 · МОДЕЛИ", ModelsPage(os.path.join(BASE_DIR, 'model_comparison_olap.csv'), self.model_name)),
            ("04 · АНАЛИТИКА", AnalyticsPage()),
        ]
        for i, (name, page) in enumerate(pages):
            b = QPushButton(name)
            b.setObjectName("nav")
            b.setCheckable(True)
            group.addButton(b, i)
            th.addWidget(b)
            self.stack.addWidget(page)
        group.idClicked.connect(self.stack.setCurrentIndex)
        group.button(0).setChecked(True)
        th.addStretch()

        def led(color):
            d = QLabel()
            d.setFixedSize(10, 10)
            d.setStyleSheet(f"background:{color}; border-radius:5px;")
            return d

        m_ok = bool(self.models)
        th.addWidget(led('#0f8a4d' if m_ok else '#d64545'))
        self.ml = QLabel(f"МОДЕЛЬ: {self.model_name.upper()}")
        self.ml.setObjectName("status")
        self.ml.setFont(QFont(MONO, 8, QFont.Bold))
        th.addWidget(self.ml)
        th.addSpacing(14)
        th.addWidget(led('#0f8a4d' if len(self.df) else '#d64545'))
        dl = QLabel(f"БАЗА: {len(self.df)}")
        dl.setObjectName("status")
        dl.setFont(QFont(MONO, 8, QFont.Bold))
        th.addWidget(dl)
        th.addSpacing(14)
        self.clock = QLabel("")
        self.clock.setObjectName("clock")
        self.clock.setFont(QFont(MONO, 12, QFont.Bold))
        th.addWidget(self.clock)
        timer = QTimer(self)
        timer.timeout.connect(lambda: self.clock.setText(QTime.currentTime().toString("HH:mm:ss")))
        timer.start(1000)
        self.clock.setText(QTime.currentTime().toString("HH:mm:ss"))

        root.addWidget(top)
        root.addWidget(HazardStrip(8))
        root.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        if not m_ok:
            QMessageBox.warning(self, "Модель не загружена",
                                "best_model.pkl / scaler.pkl не найдены.\n"
                                "Запустите 02_model_training.py — прогноз будет недоступен до этого.")


STYLE = f"""
QWidget {{ background:{PAPER}; color:{INK}; font-family:'Segoe UI'; font-size:13px; }}
QFrame#topbar {{ background:{INK}; }}
QFrame#topbar QLabel {{ background:transparent; color:{PAPER}; }}
QLabel#brand {{ font-size:19px; font-weight:900; letter-spacing:2px; color:{PAPER}; }}
QLabel#status {{ color:#c9cfd6; }}
QLabel#clock {{ color:{ORANGE}; }}
QLabel#muted {{ color:{MUTED}; font-size:12px; }}
QPushButton#nav {{ background:transparent; color:#b9c0c9; border:none;
    border-bottom:3px solid transparent; padding:10px 16px; font-weight:800; font-size:12px; letter-spacing:1px; }}
QPushButton#nav:hover {{ color:#ffffff; background:#23272d; }}
QPushButton#nav:checked {{ color:#ffffff; border-bottom:3px solid {ORANGE}; background:#23272d; }}
QFrame#card {{ background:{SURF}; border:2px solid {INK}; }}
QFrame#channel {{ background:{SURF}; border:1px solid {LINE}; }}
QFrame#sheet {{ background:{SURF}; border:2px solid {INK}; }}
QFrame#sheet_cap {{ background:{PAPER}; border-top:2px solid {INK}; }}
QPushButton#primary {{ background:{ORANGE}; color:{INK}; border:2px solid {INK};
    font-weight:900; padding:10px 20px; font-size:13px; letter-spacing:1px; }}
QPushButton#primary:hover {{ background:#ff6a1a; }}
QPushButton#primary:pressed {{ background:#c94b08; color:{PAPER}; }}
QPushButton#key {{ background:{SURF}; border:2px solid {INK}; padding:8px 14px;
    font-weight:800; font-size:11px; letter-spacing:1px; }}
QPushButton#key:hover {{ background:#ffe8d9; }}
QPushButton#key:pressed {{ background:{INK}; color:{PAPER}; }}
QPushButton#sheet_tab {{ background:{SURF}; border:2px solid {INK}; padding:7px 12px;
    font-weight:800; font-size:10px; letter-spacing:1px; }}
QPushButton#sheet_tab:hover {{ background:#ffe8d9; }}
QPushButton#sheet_tab:checked {{ background:{INK}; color:{PAPER}; }}
QComboBox, QLineEdit {{ background:{SURF}; border:2px solid {INK}; padding:6px 8px; }}
QComboBox:focus, QLineEdit:focus {{ border-color:{ORANGE}; }}
QComboBox QAbstractItemView {{ background:{SURF}; color:{INK};
    selection-background-color:{ORANGE}; selection-color:{INK}; border:2px solid {INK}; }}
QDoubleSpinBox, QSpinBox {{ background:{SURF}; border:2px solid {INK}; padding:4px 6px;
    selection-background-color:{ORANGE}; selection-color:{INK}; }}
QDoubleSpinBox:focus, QSpinBox:focus {{ border-color:{ORANGE}; }}
QCheckBox {{ background:transparent; spacing:8px; }}
QCheckBox::indicator {{ width:16px; height:16px; border:2px solid {INK}; background:{SURF}; }}
QCheckBox::indicator:checked {{ background:{ORANGE}; }}
QTableView, QTableWidget {{ background:{SURF}; alternate-background-color:#f6f7f2;
    gridline-color:#e0e2d8; border:2px solid {INK};
    selection-background-color:{BLUE}; selection-color:#ffffff; }}
QHeaderView::section {{ background:{INK}; color:{PAPER}; padding:7px 8px;
    border:none; border-right:1px solid #3a3f45; font-weight:700; font-size:11px; }}
QTableCornerButton::section {{ background:{INK}; border:none; }}
QProgressBar {{ background:{TRACK}; border:1px solid {INK}; }}
QScrollArea {{ background:transparent; border:none; }}
QScrollBar:vertical {{ background:#e6e8e0; width:12px; margin:0; }}
QScrollBar::handle:vertical {{ background:{MUTED}; min-height:30px; border:2px solid #e6e8e0; }}
QScrollBar::handle:vertical:hover {{ background:{ORANGE}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background:transparent; }}
QScrollBar:horizontal {{ background:#e6e8e0; height:12px; margin:0; }}
QScrollBar::handle:horizontal {{ background:{MUTED}; min-width:30px; border:2px solid #e6e8e0; }}
QScrollBar::handle:horizontal:hover {{ background:{ORANGE}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width:0; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background:transparent; }}
QMessageBox {{ background:{SURF}; }}
QMessageBox QPushButton {{ background:{SURF}; border:2px solid {INK}; padding:6px 16px; font-weight:700; }}
QMessageBox QPushButton:hover {{ background:#ffe8d9; }}
"""

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())