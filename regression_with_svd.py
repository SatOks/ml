"""
Дерева рішень та SVD
Датасет: planets, предикуюча колонка: 'mass'
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')


sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

print("="*80)
print("ЛАБОРАТОРНА РОБОТА №3: ДЕРЕВА РІШЕНЬ ТА SVD")
print("Датасет: planets | Цільова змінна: mass")
print("="*80)

# ЧАСТИНА 1: ПІДГОТОВКА ДАНИХ

print("\n" + "="*80)
print("ЧАСТИНА 1: ПІДГОТОВКА ДАНИХ")
print("="*80)

print("\n1.1. Завантаження датасету 'planets'...")
planets = sns.load_dataset('planets')
print(f"   Розмір датасету: {planets.shape}")
print(f"   Колонки: {list(planets.columns)}")
print(f"\n   Перші 5 рядків:")
print(planets.head())

print(f"\n1.2. Перевірка на NaN значення:")
print(planets.isnull().sum())
print(f"   Загальна кількість NaN: {planets.isnull().sum().sum()}")

# Заповнення NaN значень середніми для всіх числових колонок
print(f"\n1.3. Обробка NaN значень:")
print(f"   Стратегія: заповнення середніми (mean) для всіх числових ознак")
planets_clean = planets.copy()

numeric_cols = planets_clean.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if planets_clean[col].isnull().sum() > 0:
        mean_val = planets_clean[col].mean()
        nan_count = planets_clean[col].isnull().sum()
        planets_clean[col].fillna(mean_val, inplace=True)
        print(f"   Заповнено {nan_count} NaN у '{col}' середнім: {mean_val:.2f}")

# Видалення нечислових колонок
print(f"\n1.4. Вибір числових ознак...")
numeric_features = planets_clean.select_dtypes(include=[np.number]).columns.tolist()
if 'number' in numeric_features:
    numeric_features.remove('number')  # Видаляємо порядковий номер, якщо є
print(f"   Числові ознаки: {numeric_features}")

planets_numeric = planets_clean[numeric_features].copy()
print(f"   Розмір після очищення: {planets_numeric.shape}")


print(f"\n1.5. Розділення на ознаки (X) та цільову змінну (y)...")
y = planets_numeric['mass'].values
X = planets_numeric.drop('mass', axis=1).values
feature_names = planets_numeric.drop('mass', axis=1).columns.tolist()
print(f"   X shape: {X.shape}")
print(f"   y shape: {y.shape}")
print(f"   Назви ознак: {feature_names}")


print(f"\n1.6. Розділення на train/val/test (70/15/15)...")
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42)  # 0.176 * 0.85 ≈ 0.15

print(f"   Train: {X_train.shape[0]} зразків ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"   Val:   {X_val.shape[0]} зразків ({X_val.shape[0]/len(X)*100:.1f}%)")
print(f"   Test:  {X_test.shape[0]} зразків ({X_test.shape[0]/len(X)*100:.1f}%)")

# Нормалізація даних (Z-score без модуля)
print(f"\n1.7. Нормалізація даних (Z-score)...")
mean_train = X_train.mean(axis=0)
std_train = X_train.std(axis=0)

# Уникнення ділення на нуль
std_train[std_train == 0] = 1

X_train_norm = (X_train - mean_train) / std_train
X_val_norm = (X_val - mean_train) / std_train
X_test_norm = (X_test - mean_train) / std_train

print(f"   Mean train: {mean_train}")
print(f"   Std train:  {std_train}")
print(f"   Train normalized: mean={X_train_norm.mean():.4f}, std={X_train_norm.std():.4f}")

# ЧАСТИНА 2: БАЗОВІ ДЕРЕВА РІШЕНЬ

print("\n" + "="*80)
print("ЧАСТИНА 2: БАЗОВІ ДЕРЕВА РІШЕНЬ")
print("="*80)

depths = [3, 7, 15]
trees_base = {}
results_base = []

for depth in depths:
    print(f"\n2.{depths.index(depth)+1}. Дерево рішень з max_depth={depth}")
    
    
    tree = DecisionTreeRegressor(max_depth=depth, random_state=42)
    tree.fit(X_train_norm, y_train)
    trees_base[depth] = tree
    
    y_train_pred = tree.predict(X_train_norm)
    y_val_pred = tree.predict(X_val_norm)
    
    mae_train = mean_absolute_error(y_train, y_train_pred)
    mse_train = mean_squared_error(y_train, y_train_pred)
    rmse_train = np.sqrt(mse_train)
    r2_train = r2_score(y_train, y_train_pred)
    
    # Метрики для val
    mae_val = mean_absolute_error(y_val, y_val_pred)
    mse_val = mean_squared_error(y_val, y_val_pred)
    rmse_val = np.sqrt(mse_val)
    r2_val = r2_score(y_val, y_val_pred)
    
    results_base.append({
        'depth': depth,
        'mae_train': mae_train, 'mse_train': mse_train, 'rmse_train': rmse_train, 'r2_train': r2_train,
        'mae_val': mae_val, 'mse_val': mse_val, 'rmse_val': rmse_val, 'r2_val': r2_val
    })
    
    print(f"   TRAIN - MAE: {mae_train:.4f}, MSE: {mse_train:.4f}, RMSE: {rmse_train:.4f}, R²: {r2_train:.4f}")
    print(f"   VAL   - MAE: {mae_val:.4f}, MSE: {mse_val:.4f}, RMSE: {rmse_val:.4f}, R²: {r2_val:.4f}")

# Візуалізація дерев
print("\n2.4. Візуалізація дерев рішень...")
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for idx, depth in enumerate(depths):
    plot_tree(trees_base[depth], ax=axes[idx], feature_names=feature_names, 
              filled=True, rounded=True, fontsize=8, max_depth=3)
    axes[idx].set_title(f'Дерево рішень (max_depth={depth})', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('d:/Uni/3Kyrs/ML/Labs/lab3_part2_trees_base.png', dpi=150, bbox_inches='tight')
print("   Збережено: lab3_part2_trees_base.png")


df_base = pd.DataFrame(results_base)
print("\n2.5. Порівняльна таблиця метрик:")
print(df_base.to_string(index=False))

# Графік порівняння
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
metrics = ['mae', 'mse', 'rmse', 'r2']
titles = ['MAE', 'MSE', 'RMSE', 'R²']

for idx, (metric, title) in enumerate(zip(metrics, titles)):
    ax = axes[idx // 2, idx % 2]
    x = np.arange(len(depths))
    width = 0.35
    ax.bar(x - width/2, df_base[f'{metric}_train'], width, label='Train', alpha=0.8)
    ax.bar(x + width/2, df_base[f'{metric}_val'], width, label='Validation', alpha=0.8)
    ax.set_xlabel('Max Depth')
    ax.set_ylabel(title)
    ax.set_title(f'{title} для базових дерев')
    ax.set_xticks(x)
    ax.set_xticklabels(depths)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('d:/Uni/3Kyrs/ML/Labs/lab3_part2_metrics_comparison.png', dpi=150, bbox_inches='tight')
print("   Збережено: lab3_part2_metrics_comparison.png")

# ЧАСТИНА 3: ЗАШУМЛЕННЯ ДАНИХ

print("\n" + "="*80)
print("ЧАСТИНА 3: ЗАШУМЛЕННЯ ДАНИХ")
print("="*80)

print("\n3.1. Додавання шуму до тренувальних даних...")
print("   Шум: uniform(-0.1, 0.1) для кожної ознаки")

# Генерація шуму
np.random.seed(42)
noise = np.random.uniform(-0.1, 0.1, size=X_train_norm.shape)
X_train_noisy = X_train_norm + noise

print(f"   Діапазон шуму: [{noise.min():.4f}, {noise.max():.4f}]")
print(f"   Середнє шуму: {noise.mean():.4f}")
print(f"   Std шуму: {noise.std():.4f}")

# Побудова дерев на зашумлених даних
print("\n3.2. Побудова дерев на зашумлених даних...")
trees_noisy = {}
results_noisy = []

for depth in depths:
    print(f"\n   3.2.{depths.index(depth)+1}. Дерево з max_depth={depth} (зашумлені дані)")
    
    tree = DecisionTreeRegressor(max_depth=depth, random_state=42)
    tree.fit(X_train_noisy, y_train)
    trees_noisy[depth] = tree
    
    y_train_pred = tree.predict(X_train_noisy)
    y_val_pred = tree.predict(X_val_norm)
    
    mae_train = mean_absolute_error(y_train, y_train_pred)
    mse_train = mean_squared_error(y_train, y_train_pred)
    rmse_train = np.sqrt(mse_train)
    r2_train = r2_score(y_train, y_train_pred)
    
    mae_val = mean_absolute_error(y_val, y_val_pred)
    mse_val = mean_squared_error(y_val, y_val_pred)
    rmse_val = np.sqrt(mse_val)
    r2_val = r2_score(y_val, y_val_pred)
    
    results_noisy.append({
        'depth': depth,
        'mae_train': mae_train, 'mse_train': mse_train, 'rmse_train': rmse_train, 'r2_train': r2_train,
        'mae_val': mae_val, 'mse_val': mse_val, 'rmse_val': rmse_val, 'r2_val': r2_val
    })
    
    print(f"      TRAIN - MAE: {mae_train:.4f}, MSE: {mse_train:.4f}, RMSE: {rmse_train:.4f}, R²: {r2_train:.4f}")
    print(f"      VAL   - MAE: {mae_val:.4f}, MSE: {mse_val:.4f}, RMSE: {rmse_val:.4f}, R²: {r2_val:.4f}")

# Візуалізація зашумлених дерев
print("\n3.3. Візуалізація дерев на зашумлених даних...")
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for idx, depth in enumerate(depths):
    plot_tree(trees_noisy[depth], ax=axes[idx], feature_names=feature_names, 
              filled=True, rounded=True, fontsize=8, max_depth=3)
    axes[idx].set_title(f'Дерево на зашумлених даних (max_depth={depth})', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('d:/Uni/3Kyrs/ML/Labs/lab3_part3_trees_noisy.png', dpi=150, bbox_inches='tight')
print("   Збережено: lab3_part3_trees_noisy.png")

# Порівняння метрик
df_noisy = pd.DataFrame(results_noisy)
print("\n3.4. Порівняльна таблиця метрик (зашумлені дані):")
print(df_noisy.to_string(index=False))

# Порівняння базових та зашумлених моделей
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for idx, (metric, title) in enumerate(zip(metrics, titles)):
    ax = axes[idx // 2, idx % 2]
    x = np.arange(len(depths))
    width = 0.35
    ax.plot(x, df_base[f'{metric}_val'], 'o-', label='Базові (Val)', linewidth=2, markersize=8)
    ax.plot(x, df_noisy[f'{metric}_val'], 's-', label='Зашумлені (Val)', linewidth=2, markersize=8)
    ax.set_xlabel('Max Depth')
    ax.set_ylabel(title)
    ax.set_title(f'{title}: Базові vs Зашумлені')
    ax.set_xticks(x)
    ax.set_xticklabels(depths)
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('d:/Uni/3Kyrs/ML/Labs/lab3_part3_comparison.png', dpi=150, bbox_inches='tight')
print("   Збережено: lab3_part3_comparison.png")


# ЧАСТИНА 4: SVD ЗНЕШУМЛЕННЯ

print("\n" + "="*80)
print("ЧАСТИНА 4: SVD ЗНЕШУМЛЕННЯ")
print("="*80)

print("\n4.1. Обчислення SVD на оригінальних тренувальних даних...")
U_orig, S_orig, Vt_orig = np.linalg.svd(X_train_norm, full_matrices=False)
print(f"   U shape: {U_orig.shape}")
print(f"   S shape: {S_orig.shape}")
print(f"   Vt shape: {Vt_orig.shape}")
print(f"   Сингулярні значення (перші 5): {S_orig[:5]}")

print("\n4.2. Обчислення SVD на зашумлених тренувальних даних...")
U_noisy, S_noisy, Vt_noisy = np.linalg.svd(X_train_noisy, full_matrices=False)
print(f"   U shape: {U_noisy.shape}")
print(f"   S shape: {S_noisy.shape}")
print(f"   Vt shape: {Vt_noisy.shape}")
print(f"   Сингулярні значення (перші 5): {S_noisy[:5]}")

# Реконструкція з різною кількістю компонент
print("\n4.3. Реконструкція зашумлених даних через SVD...")
n_components_list = [2, 3, 4, 5]
reconstructed_data = {}

for n_comp in n_components_list:
    # Обнулення малих сингулярних значень
    S_filtered = S_noisy.copy()
    S_filtered[n_comp:] = 0
    
    # Реконструкція
    Sigma_filtered = np.zeros((U_noisy.shape[1], Vt_noisy.shape[0]))
    Sigma_filtered[:len(S_filtered), :len(S_filtered)] = np.diag(S_filtered)
    X_reconstructed = U_noisy @ Sigma_filtered @ Vt_noisy
    
    reconstructed_data[n_comp] = X_reconstructed
    
    # Обчислення помилки реконструкції
    reconstruction_error = np.mean((X_train_norm - X_reconstructed) ** 2)
    print(f"   n_components={n_comp}: Помилка реконструкції (MSE) = {reconstruction_error:.6f}")

# Вибір оптимальної кількості компонент
best_n_comp = 3  
X_train_denoised = reconstructed_data[best_n_comp]
print(f"\n   Обрано {best_n_comp} компонент для знешумлення")

# Візуалізація сингулярних значень
print("\n4.4. Візуалізація сингулярних значень...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(range(1, len(S_orig)+1), S_orig, 'o-', label='Оригінальні дані', linewidth=2)
axes[0].plot(range(1, len(S_noisy)+1), S_noisy, 's-', label='Зашумлені дані', linewidth=2)
axes[0].set_xlabel('Індекс компоненти')
axes[0].set_ylabel('Сингулярне значення')
axes[0].set_title('Сингулярні значення SVD')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Кумулятивна сума пояснюваної дисперсії
explained_var_orig = (S_orig ** 2) / np.sum(S_orig ** 2)
explained_var_noisy = (S_noisy ** 2) / np.sum(S_noisy ** 2)
cum_var_orig = np.cumsum(explained_var_orig)
cum_var_noisy = np.cumsum(explained_var_noisy)

axes[1].plot(range(1, len(cum_var_orig)+1), cum_var_orig, 'o-', label='Оригінальні дані', linewidth=2)
axes[1].plot(range(1, len(cum_var_noisy)+1), cum_var_noisy, 's-', label='Зашумлені дані', linewidth=2)
axes[1].axhline(y=0.95, color='r', linestyle='--', label='95% дисперсії')
axes[1].set_xlabel('Кількість компонент')
axes[1].set_ylabel('Кумулятивна пояснювана дисперсія')
axes[1].set_title('Кумулятивна дисперсія')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('d:/Uni/3Kyrs/ML/Labs/lab3_part4_svd_analysis.png', dpi=150, bbox_inches='tight')
print("   Збережено: lab3_part4_svd_analysis.png")

# Візуалізація даних (перші 2 компоненти PCA)
print("\n4.5. Візуалізація оригінальних, зашумлених та знешумлених даних...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

datasets = [
    (X_train_norm, 'Оригінальні дані'),
    (X_train_noisy, 'Зашумлені дані'),
    (X_train_denoised, f'Знешумлені дані ({best_n_comp} компонент)')
]

for idx, (data, title) in enumerate(datasets):
    # PCA для візуалізації (2 компоненти)
    pca_vis = PCA(n_components=2)
    data_2d = pca_vis.fit_transform(data)
    
    scatter = axes[idx].scatter(data_2d[:, 0], data_2d[:, 1], c=y_train, 
                                 cmap='viridis', alpha=0.6, s=30)
    axes[idx].set_xlabel('PC1')
    axes[idx].set_ylabel('PC2')
    axes[idx].set_title(title, fontweight='bold')
    axes[idx].grid(alpha=0.3)
    plt.colorbar(scatter, ax=axes[idx], label='mass')

plt.tight_layout()
plt.savefig('d:/Uni/3Kyrs/ML/Labs/lab3_part4_data_visualization.png', dpi=150, bbox_inches='tight')
print("   Збережено: lab3_part4_data_visualization.png")

# Порівняння помилок реконструкції для різних компонент
fig, ax = plt.subplots(figsize=(10, 6))
reconstruction_errors = []
for n_comp in range(1, len(S_noisy) + 1):
    S_filtered = S_noisy.copy()
    S_filtered[n_comp:] = 0
    Sigma_filtered = np.zeros((U_noisy.shape[1], Vt_noisy.shape[0]))
    Sigma_filtered[:len(S_filtered), :len(S_filtered)] = np.diag(S_filtered)
    X_reconstructed = U_noisy @ Sigma_filtered @ Vt_noisy
    error = np.mean((X_train_norm - X_reconstructed) ** 2)
    reconstruction_errors.append(error)

ax.plot(range(1, len(reconstruction_errors) + 1), reconstruction_errors, 'o-', linewidth=2, markersize=6)
ax.axvline(x=best_n_comp, color='r', linestyle='--', label=f'Обрано {best_n_comp} компонент')
ax.set_xlabel('Кількість компонент')
ax.set_ylabel('MSE реконструкції')
ax.set_title('Помилка реконструкції vs Кількість компонент SVD')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('d:/Uni/3Kyrs/ML/Labs/lab3_part4_reconstruction_error.png', dpi=150, bbox_inches='tight')
print("   Збережено: lab3_part4_reconstruction_error.png")

# ЧАСТИНА 5: ДЕРЕВА НА ЗНЕШУМЛЕНИХ ДАНИХ

print("\n" + "="*80)
print("ЧАСТИНА 5: ДЕРЕВА НА ЗНЕШУМЛЕНИХ ДАНИХ")
print("="*80)

print("\n5.1. Побудова дерев на зашумлених та знешумлених даних...")
trees_denoised = {}
results_denoised = []

for depth in depths:
    print(f"\n   5.1.{depths.index(depth)+1}. Дерево з max_depth={depth} (знешумлені дані)")
    
    tree = DecisionTreeRegressor(max_depth=depth, random_state=42)
    tree.fit(X_train_denoised, y_train)
    trees_denoised[depth] = tree
    
    y_train_pred = tree.predict(X_train_denoised)
    y_val_pred = tree.predict(X_val_norm)
    y_test_pred = tree.predict(X_test_norm)
    
    # Метрики
    mae_train = mean_absolute_error(y_train, y_train_pred)
    mse_train = mean_squared_error(y_train, y_train_pred)
    rmse_train = np.sqrt(mse_train)
    r2_train = r2_score(y_train, y_train_pred)
    
    mae_val = mean_absolute_error(y_val, y_val_pred)
    mse_val = mean_squared_error(y_val, y_val_pred)
    rmse_val = np.sqrt(mse_val)
    r2_val = r2_score(y_val, y_val_pred)
    
    mae_test = mean_absolute_error(y_test, y_test_pred)
    mse_test = mean_squared_error(y_test, y_test_pred)
    rmse_test = np.sqrt(mse_test)
    r2_test = r2_score(y_test, y_test_pred)
    
    results_denoised.append({
        'depth': depth,
        'mae_train': mae_train, 'mse_train': mse_train, 'rmse_train': rmse_train, 'r2_train': r2_train,
        'mae_val': mae_val, 'mse_val': mse_val, 'rmse_val': rmse_val, 'r2_val': r2_val,
        'mae_test': mae_test, 'mse_test': mse_test, 'rmse_test': rmse_test, 'r2_test': r2_test
    })
    
    print(f"      TRAIN - MAE: {mae_train:.4f}, MSE: {mse_train:.4f}, RMSE: {rmse_train:.4f}, R²: {r2_train:.4f}")
    print(f"      VAL   - MAE: {mae_val:.4f}, MSE: {mse_val:.4f}, RMSE: {rmse_val:.4f}, R²: {r2_val:.4f}")
    print(f"      TEST  - MAE: {mae_test:.4f}, MSE: {mse_test:.4f}, RMSE: {rmse_test:.4f}, R²: {r2_test:.4f}")

print("\n5.2. Візуалізація дерев на знешумлених даних...")
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for idx, depth in enumerate(depths):
    plot_tree(trees_denoised[depth], ax=axes[idx], feature_names=feature_names, 
              filled=True, rounded=True, fontsize=8, max_depth=3)
    axes[idx].set_title(f'Дерево на знешумлених даних (max_depth={depth})', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('d:/Uni/3Kyrs/ML/Labs/lab3_part5_trees_denoised.png', dpi=150, bbox_inches='tight')
print("   Збережено: lab3_part5_trees_denoised.png")

df_denoised = pd.DataFrame(results_denoised)
print("\n5.3. Порівняльна таблиця метрик (знешумлені дані):")
print(df_denoised.to_string(index=False))

# Фінальне порівняння всіх моделей
print("\n5.4. Фінальне порівняння: Базові vs Зашумлені vs Знешумлені...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx, (metric, title) in enumerate(zip(metrics, titles)):
    ax = axes[idx // 2, idx % 2]
    x = np.arange(len(depths))
    
    ax.plot(x, df_base[f'{metric}_val'], 'o-', label='Базові (Val)', linewidth=2, markersize=8)
    ax.plot(x, df_noisy[f'{metric}_val'], 's-', label='Зашумлені (Val)', linewidth=2, markersize=8)
    ax.plot(x, df_denoised[f'{metric}_val'], '^-', label='Знешумлені (Val)', linewidth=2, markersize=8)
    
    ax.set_xlabel('Max Depth')
    ax.set_ylabel(title)
    ax.set_title(f'{title}: Порівняння всіх моделей')
    ax.set_xticks(x)
    ax.set_xticklabels(depths)
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('d:/Uni/3Kyrs/ML/Labs/lab3_part5_final_comparison.png', dpi=150, bbox_inches='tight')
print("   Збережено: lab3_part5_final_comparison.png")

# Тестова вибірка - порівняння найкращих моделей
print("\n5.5. Результати на тестовій вибірці...")
best_depth = 7  # Можна обрати на основі валідаційних результатів

models_test = {
    'Базова': trees_base[best_depth],
    'Зашумлена': trees_noisy[best_depth],
    'Знешумлена': trees_denoised[best_depth]
}

test_results = []
for name, model in models_test.items():
    if name == 'Зашумлена':
        y_pred = model.predict(X_test_norm)
    else:
        y_pred = model.predict(X_test_norm)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    test_results.append({
        'Модель': name,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R²': r2
    })
    
    print(f"   {name:12s} - MAE: {mae:.4f}, MSE: {mse:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")

df_test = pd.DataFrame(test_results)

# Візуалізація тестових результатів
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(df_test))
width = 0.2

for idx, metric in enumerate(['MAE', 'MSE', 'RMSE']):
    ax.bar(x + idx*width, df_test[metric], width, label=metric, alpha=0.8)

ax.set_xlabel('Модель')
ax.set_ylabel('Значення метрики')
ax.set_title(f'Порівняння моделей на тестовій вибірці (max_depth={best_depth})')
ax.set_xticks(x + width)
ax.set_xticklabels(df_test['Модель'])
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('d:/Uni/3Kyrs/ML/Labs/lab3_part5_test_results.png', dpi=150, bbox_inches='tight')
print("   Збережено: lab3_part5_test_results.png")
