import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder


# 1. УМНЫЙ ПОИСК ФАЙЛА (Решение проблемы)
# Получаем абсолютный путь к папке, где лежит этот скрипт .py
script_dir = os.path.dirname(os.path.abspath(__file__))

# Формируем полный путь к файлу CSV
file_name = 'predictive_maintenance.csv'
file_path = os.path.join(script_dir, file_name)

print(f" Ищем файл по пути: {file_path}")

# Проверяем, существует ли файл
if not os.path.exists(file_path):
    print(f"\n ОШИБКА: Файл '{file_name}' не найден!")
    print(f" В папке со скриптом находятся только эти файлы: {os.listdir(script_dir)}")
    print(" Проверь, что файл называется точно 'predictive_maintenance.csv' (без скрытого .txt или .csv.csv на конце)")
else:
    print(f" Файл успешно найден! Начинаем загрузку...\n")
    

    # 2. ЗАГРУЗКА И АНАЛИЗ ДАННЫХ
    df = pd.read_csv(file_path)

    print(" Первые 5 строк данных:")
    print(df.head())

    print("\n Общая информация о данных:")
    print(df.info())

    print("\n Проверка на пропущенные значения:")
    print(df.isnull().sum())

    print("\n Проверка на дубликаты:")
    print(f"Количество дубликатов: {df.duplicated().sum()}")


    # 3. АНАЛИЗ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ
    print("\n Распределение целевой переменной (Target):")
    print(df['Target'].value_counts(normalize=True) * 100)

    print("\n Распределение типов отказов (Failure Type):")
    print(df['Failure Type'].value_counts())



    # 4. ВИЗУАЛИЗАЦИЯ (исправленная версия)
    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.rcParams['figure.figsize'] = (20, 12)
    plt.rcParams['font.size'] = 12

    fig = plt.figure(figsize=(20, 12))

    # Создаём сетку 2x2 с настройками отступов
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.30, top=0.88, bottom=0.05)

    # 4.1. Баланс классов (Target) 
    ax1 = fig.add_subplot(gs[0, 0])
    sns.countplot(x='Target', data=df, ax=ax1, palette='Set2', edgecolor='black')
    ax1.set_title('Распределение целевой переменной\n(0 = Нет отказа, 1 = Отказ)', 
                fontsize=14, pad=15)
    ax1.set_ylabel('Количество записей', fontsize=12)
    ax1.set_xlabel('Target', fontsize=12)
    for p in ax1.patches:
        ax1.annotate(f'{int(p.get_height())}', 
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    # 4.2. Распределение типов отказов (только для Target  1) 
    ax2 = fig.add_subplot(gs[0, 1])
    failures_df = df[df['Target'] == 1]
    order = failures_df['Failure Type'].value_counts().index
    sns.countplot(y='Failure Type', data=failures_df, ax=ax2, 
                palette='Set2', order=order, edgecolor='black')
    ax2.set_title('Распределение типов отказов\n(только для Target = 1)', 
                fontsize=14, pad=15)
    ax2.set_xlabel('Количество записей', fontsize=12)
    ax2.set_ylabel('')

    # 4.3. Boxplot: Износ инструмента 
    ax3 = fig.add_subplot(gs[1, 0])
    sns.boxplot(x='Target', y='Tool wear [min]', data=df, ax=ax3, 
                palette='Set2', width=0.5)
    ax3.set_title('Износ инструмента (Tool wear) vs Target', 
                fontsize=14, pad=15)
    ax3.set_ylabel('Tool wear [min]', fontsize=12)
    ax3.set_xlabel('Target', fontsize=12)

    # 4.4. Boxplot: Крутящий момент 
    ax4 = fig.add_subplot(gs[1, 1])
    sns.boxplot(x='Target', y='Torque [Nm]', data=df, ax=ax4, 
                palette='Set2', width=0.5)
    ax4.set_title('Крутящий момент (Torque) vs Target', 
                fontsize=14, pad=15)
    ax4.set_ylabel('Torque [Nm]', fontsize=12)
    ax4.set_xlabel('Target', fontsize=12)

    # Общий заголовок — теперь он точно будет виден
    fig.suptitle('Исследовательский анализ данных (EDA)', 
                fontsize=18, fontweight='bold', y=0.95)

    # Сохраняем графики
    plot_path = os.path.join(script_dir, 'eda_plots.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\n Графики сохранены в: {plot_path}")
    plt.show()


    # 5. КОРРЕЛЯЦИОННЫЙ АНАЛИЗ
    print("\n Построение матрицы корреляций...")
    df_corr = df.copy()

    # Кодируем Type (L1, M2, H3)
    type_mapping = {'L': 1, 'M': 2, 'H': 3}
    df_corr['Type_encoded'] = df_corr['Type'].map(type_mapping)

    # Кодируем Failure Type
    le = LabelEncoder()
    df_corr['Failure_Type_encoded'] = le.fit_transform(df_corr['Failure Type'])

    cols_for_corr = [
        'Type_encoded', 'Air temperature [K]', 'Process temperature [K]', 
        'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]', 
        'Failure_Type_encoded', 'Target'
    ]

    corr_matrix = df_corr[cols_for_corr].corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Матрица корреляций признаков (Heatmap)')
    plt.tight_layout()
    
    heatmap_path = os.path.join(script_dir, 'correlation_heatmap.png')
    plt.savefig(heatmap_path, dpi=300)
    print(f" Тепловая карта сохранена в: {heatmap_path}")
    plt.show()

    print("\n Корреляция признаков с целевой переменной (Target):")
    corr_with_target = corr_matrix['Target'].drop('Target').sort_values(ascending=False)
    print(corr_with_target)