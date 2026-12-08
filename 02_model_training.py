import os
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from imblearn.over_sampling import SMOTE

# Настройка стиля
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


# 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, 'predictive_maintenance.csv')

print(" Загрузка данных...")
df = pd.read_csv(file_path)
print(f" Исходный размер: {df.shape}")

# Удаляем неинформативные колонки
df_clean = df.drop(columns=['UDI', 'Product ID'])

# Кодируем Type (L0, M1, H2)
type_mapping = {'L': 0, 'M': 1, 'H': 2}
df_clean['Type'] = df_clean['Type'].map(type_mapping)

# Целевая переменная — Failure Type (мультиклассовая классификация)
# Это интереснее для курсовой, чем просто Target 0/1
y = df_clean['Failure Type']
X = df_clean.drop(columns=['Failure Type', 'Target'])  # Target тоже убираем, т.к. он дублирует Failure Type

print(f"\n Признаки (X): {X.columns.tolist()}")
print(f" Целевая переменная (y): {y.name}")
print(f" Распределение классов:\n{y.value_counts()}")


# 2. РАЗДЕЛЕНИЕ НА TRAIN/TEST
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n Train: {X_train.shape}, Test: {X_test.shape}")


# 3. МАСШТАБИРОВАНИЕ ПРИЗНАКОВ
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 4. БАЛАНСИРОВКА КЛАССОВ (SMOTE)
print("\n Применяем SMOTE для балансировки классов...")
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
print(f" Размер после SMOTE: {X_train_balanced.shape}")
print(f" Распределение после SMOTE:\n{pd.Series(y_train_balanced).value_counts()}")


# 5. ОБУЧЕНИЕ МОДЕЛЕЙ
print("\n Обучение моделей...")

models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000, random_state=42
    ),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest': RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight='balanced'
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=100, random_state=42
    ),
    'KNN': KNeighborsClassifier(n_neighbors=5)
}

results = []

for name, model in models.items():
    print(f"\n Обучаем: {name}")
    
    # Обучение
    model.fit(X_train_balanced, y_train_balanced)
    
    # Предсказания
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)
    
    # Метрики
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    
    # ROCAUC для мультикласса (ovr — one vs rest)
    try:
        roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='macro')
    except:
        roc_auc = np.nan
    
    # Кроссвалидация
    cv_scores = cross_val_score(model, X_train_balanced, y_train_balanced, cv=5, scoring='accuracy')
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    
    results.append({
        'Model': name,
        'Accuracy': round(acc, 4),
        'Precision (macro)': round(prec, 4),
        'Recall (macro)': round(rec, 4),
        'F1-Score (macro)': round(f1, 4),
        'ROC-AUC (ovr)': round(roc_auc, 4),
        'CV Accuracy (mean)': round(cv_mean, 4),
        'CV Accuracy (std)': round(cv_std, 4)
    })
    
    print(f"    Accuracy: {acc:.4f}, F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")


joblib.dump(models, os.path.join(script_dir, 'all_models.pkl'))
print("💾 Все модели сохранены:", list(models.keys()))


# 6. OLAPТАБЛИЦА СРАВНЕНИЯ МОДЕЛЕЙ
print("\n OLAP-таблица сравнения моделей:")
df_results = pd.DataFrame(results)
print(df_results.to_string(index=False))

# Сохраняем OLAPтаблицу в CSV и Excel
olap_path_csv = os.path.join(script_dir, 'model_comparison_olap.csv')
olap_path_excel = os.path.join(script_dir, 'model_comparison_olap.xlsx')
df_results.to_csv(olap_path_csv, index=False, sep=';')
df_results.to_excel(olap_path_excel, index=False)
print(f"\n OLAP-таблица сохранена:\n   - {olap_path_csv}\n   - {olap_path_excel}")


# 7. ВИЗУАЛИЗАЦИЯ СРАВНЕНИЯ МОДЕЛЕЙ
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 7.1. Bar chart сравнения по Accuracy и F1
metrics_to_plot = ['Accuracy', 'F1-Score (macro)', 'ROC-AUC (ovr)']
x = np.arange(len(models))
width = 0.25

for i, metric in enumerate(metrics_to_plot):
    values = [r[metric] for r in results]
    axes[0].bar(x + i*width, values, width, label=metric)

axes[0].set_xlabel('Модель')
axes[0].set_ylabel('Значение метрики')
axes[0].set_title('Сравнение моделей по ключевым метрикам')
axes[0].set_xticks(x + width)
axes[0].set_xticklabels([r['Model'] for r in results], rotation=45, ha='right')
axes[0].legend()
axes[0].set_ylim(0, 1.1)

# 7.2. Boxplot кроссвалидации
cv_data = []
model_names = []
for name, model in models.items():
    scores = cross_val_score(model, X_train_balanced, y_train_balanced, cv=5, scoring='accuracy')
    cv_data.append(scores)
    model_names.append(name[:12])  # сокращаем длинные названия

bp = axes[1].boxplot(cv_data, patch_artist=True)
colors = sns.color_palette('Set2', len(models))
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
axes[1].set_xticklabels(model_names, rotation=45, ha='right')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Распределение Accuracy при кросс-валидации (5-fold)')


# 8. CONFUSION MATRIX ДЛЯ ЛУЧШЕЙ МОДЕЛИ
best_model_name = max(results, key=lambda x: x['F1-Score (macro)'])['Model']
best_model = models[best_model_name]

print(f"\n Лучшая модель: {best_model_name}")

y_pred_best = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_best, labels=best_model.classes_)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=best_model.classes_,
            yticklabels=best_model.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title(f'Confusion Matrix — {best_model_name}')
plt.tight_layout()
cm_path = os.path.join(script_dir, 'confusion_matrix.png')
plt.savefig(cm_path, dpi=300, bbox_inches='tight')
print(f" Confusion Matrix сохранена: {cm_path}")
plt.show()


# 9. FEATURE IMPORTANCES (для Random Forest)
if 'Random Forest' in models:
    rf_model = models['Random Forest']
    importances = rf_model.feature_importances_
    feature_names = X.columns
    
    fi_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=True)
    
    plt.figure(figsize=(10, 6))
    plt.barh(fi_df['Feature'], fi_df['Importance'], color='steelblue')
    plt.xlabel('Важность признака')
    plt.title('Важность признаков (Random Forest)')
    plt.tight_layout()
    fi_path = os.path.join(script_dir, 'feature_importances.png')
    plt.savefig(fi_path, dpi=300, bbox_inches='tight')
    print(f" Feature Importances сохранены: {fi_path}")
    plt.show()


# 10. СОХРАНЕНИЕ ЛУЧШЕЙ МОДЕЛИ
best_model_obj = models[best_model_name]
model_path = os.path.join(script_dir, 'best_model.pkl')
scaler_path = os.path.join(script_dir, 'scaler.pkl')
le_path = os.path.join(script_dir, 'label_encoder.pkl')

joblib.dump(best_model_obj, model_path)
joblib.dump(models, os.path.join(script_dir, 'all_models.pkl'))   # ← все 5 моделей
joblib.dump(scaler, scaler_path)

# Сохраняем LabelEncoder для y
le = LabelEncoder()
le.fit(y)
joblib.dump(le, le_path)

print(f"\n Сохранено:")
print(f"   - Модель: {model_path}")
print(f"   - Scaler: {scaler_path}")
print(f"   - LabelEncoder: {le_path}")


# 11. ПОДРОБНЫЙ ОТЧЁТ ПО ЛУЧШЕЙ МОДЕЛИ
print("\n" + "="*60)
print(f" ПОДРОБНЫЙ ОТЧЁТ: {best_model_name}")
print("="*60)
print(classification_report(y_test, y_pred_best, target_names=best_model.classes_))