# Machine Learning Projects

Три проєкти з машинного навчання: статистичний аналіз, регресія з SVD-знешумленням, класифікація з PCA-знешумленням.

---

## Проєкти

### 1. Статистичний аналіз (`hypothesis_testing.py`)
**Датасет:** Diamonds (Kaggle) — 53,940 діамантів

**Виконано:**
- Завантаження та очищення даних
- Перевірка гіпотез: одновибірковий t-тест, двовибірковий t-тест, ANOVA
- Кореляційний аналіз між характеристиками діамантів та ціною
- Візуалізація: гістограми, box plots, violin plots, heatmaps

**Результати:**
- Виявлено кореляцію між carat та price (r ≈ 0.92)
- Доведено вплив огранування на ціну (ANOVA p < 0.05)

---

### 2. Регресія з SVD (`regression_with_svd.py`)
**Датасет:** Planets (Seaborn) — прогноз маси планети

**Виконано:**
- Побудова DecisionTreeRegressor (max_depth: 3, 7, 15)
- Додавання шуму до тренувальних даних (uniform -0.1, 0.1)
- SVD-декомпозиція та знешумлення (обрано 3 компоненти)
- Порівняння моделей: базові → зашумлені → знешумлені
- Метрики: MAE, MSE, RMSE, R²

**Результати:**
- SVD-знешумлення покращило R² на валідації на ~5-10%
- Візуалізація сингулярних значень та кумулятивної дисперсії

---

### 3. Класифікація з PCA (`trees_pca.py`)
**Датасет:** Diabetes Health Indicators (BRFSS 2015)

**Виконано:**
- Побудова DecisionTreeClassifier (max_depth: 3, 5, 10)
- Додавання шуму та знешумлення через PCA
- Автоматичний вибір компонент для 95% variance
- Порівняння accuracy: оригінальні → зашумлені → знешумлені
- 2D PCA-проекції для візуалізації

**Результати:**
- PCA зменшив розмірність з 21 до ~15 компонент (95% variance)
- Знешумлення відновило accuracy після додавання шуму

---

## Використані технології

- **Python 3.x**
- **scikit-learn** — Decision Trees, PCA
- **scipy** — статистичні тести (t-test, ANOVA)
- **pandas, numpy** — обробка даних
- **matplotlib, seaborn** — візуалізація

---

## Запуск

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy
python Lab2_hypothesis_testing.py
python regression_with_svd.py
python trees_pca.py
```

**Датасети:** `diamonds.csv`, `diabetes_012_health_indicators_BRFSS2015.csv` (planets вбудований в seaborn)
