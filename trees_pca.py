"""
Дерева рішень та PCA
Датасет: Diabetes Health Indicators Dataset
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')


plt.rcParams['figure.figsize'] = (15, 10)
sns.set_style('whitegrid')

# ЧАСТИНА 1: ПІДГОТОВКА ДАНИХ

print("="*80)
print("ЧАСТИНА 1: ПІДГОТОВКА ДАНИХ")
print("="*80)


print("\n1. Завантаження датасету...")
df = pd.read_csv('diabetes_012_health_indicators_BRFSS2015.csv')
print(f"   Розмір датасету: {df.shape}")
print(f"   Кількість записів: {df.shape[0]}")
print(f"   Кількість ознак: {df.shape[1]}")

print("\n   Перші 5 рядків:")
print(df.head())
print("\n   Інформація про датасет:")
print(df.info())
print("\n   Статистика:")
print(df.describe())

print("\n2. Перевірка NaN значень...")
nan_count = df.isnull().sum()
print(f"   Кількість NaN значень в кожній колонці:")
print(nan_count)
total_nan = nan_count.sum()
print(f"   Загальна кількість NaN: {total_nan}")

if total_nan > 0:
    print("\n   ОБРОБКА NaN: Заповнення середнім значенням")
    print("   Обґрунтування: Видалення рядків може призвести до втрати інформації")
    df.fillna(df.mean(), inplace=True)
else:
    print("   ✓ NaN значень не знайдено - обробка не потрібна")

print("\n3. Розділення на ознаки (X) та цільову змінну (y)...")
X = df.drop('Diabetes_012', axis=1).values
y = df['Diabetes_012'].values
feature_names = df.drop('Diabetes_012', axis=1).columns.tolist()
print(f"   Розмір X: {X.shape}")
print(f"   Розмір y: {y.shape}")
print(f"   Розподіл класів:")
unique, counts = np.unique(y, return_counts=True)
for u, c in zip(unique, counts):
    print(f"      Клас {u}: {c} ({c/len(y)*100:.2f}%)")

print("\n4. Розділення на train/val/test (70%/15%/15%)...")
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)

print(f"   Train: {X_train.shape[0]} ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"   Val:   {X_val.shape[0]} ({X_val.shape[0]/len(X)*100:.1f}%)")
print(f"   Test:  {X_test.shape[0]} ({X_test.shape[0]/len(X)*100:.1f}%)")

print("\n5. Нормалізація даних...")
print("   Обчислення mean та std на тренувальних даних...")
mean_train = np.mean(X_train, axis=0)
std_train = np.std(X_train, axis=0)

std_train[std_train == 0] = 1.0

print("   Нормалізація train даних...")
X_train_normalized = (X_train - mean_train) / std_train

print("   Нормалізація val даних (з параметрами train)...")
X_val_normalized = (X_val - mean_train) / std_train

print("   Нормалізація test даних (з параметрами train)...")
X_test_normalized = (X_test - mean_train) / std_train

print(f"   ✓ Нормалізація завершена")
print(f"   Train normalized: mean={np.mean(X_train_normalized):.6f}, std={np.std(X_train_normalized):.6f}")

# ЧАСТИНА 2: ПОБУДОВА ДЕРЕВ РІШЕНЬ НА ОРИГІНАЛЬНИХ ДАНИХ

print("\n" + "="*80)
print("ЧАСТИНА 2: ПОБУДОВА ДЕРЕВ РІШЕНЬ НА ОРИГІНАЛЬНИХ ДАНИХ")
print("="*80)

# Різні глибини дерев
depths = [3, 5, 10]
trees_original = {}
accuracies_original = {'train': [], 'val': []}

print("\n1. Навчання дерев рішень з різною глибиною...")
for depth in depths:
    print(f"\n   Дерево з max_depth={depth}:")
    
    # Навчання дерева
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train_normalized, y_train)
    trees_original[depth] = tree
    
    # Обчислення точності
    train_acc = accuracy_score(y_train, tree.predict(X_train_normalized))
    val_acc = accuracy_score(y_val, tree.predict(X_val_normalized))
    
    accuracies_original['train'].append(train_acc)
    accuracies_original['val'].append(val_acc)
    
    print(f"      Train accuracy: {train_acc:.4f}")
    print(f"      Val accuracy:   {val_acc:.4f}")
    print(f"      Різниця (overfit): {train_acc - val_acc:.4f}")

print("\n2. Візуалізація дерев рішень...")
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for idx, depth in enumerate(depths):
    plot_tree(trees_original[depth], 
             ax=axes[idx],
             feature_names=feature_names,
             filled=True,
             rounded=True,
             fontsize=8)
    axes[idx].set_title(f'Decision Tree (max_depth={depth})', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('part2_decision_trees_original.png', dpi=150, bbox_inches='tight')
print("   ✓ Збережено: part2_decision_trees_original.png")
plt.close()

print("\n3. Порівняння точності...")
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(depths))
width = 0.35

bars1 = ax.bar(x - width/2, accuracies_original['train'], width, label='Train', alpha=0.8)
bars2 = ax.bar(x + width/2, accuracies_original['val'], width, label='Validation', alpha=0.8)

ax.set_xlabel('Max Depth', fontsize=12, fontweight='bold')
ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Part 2: Accuracy Comparison (Original Data)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(depths)
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Додавання значень на стовпці
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('part2_accuracy_comparison.png', dpi=150, bbox_inches='tight')
print("   ✓ Збережено: part2_accuracy_comparison.png")
plt.close()

print("\n" + "-"*80)
print("ВИСНОВКИ ЧАСТИНИ 2:")
print(f"- Найкраща валідаційна точність: {max(accuracies_original['val']):.4f} (depth={depths[np.argmax(accuracies_original['val'])]})")
print(f"- Перенавчання (overfit) найменше при depth={depths[np.argmin([accuracies_original['train'][i] - accuracies_original['val'][i] for i in range(len(depths))])]} ")
print("- Зі збільшенням глибини дерева збільшується точність на train, але може погіршуватись на val")
print("-"*80)

# ЧАСТИНА 3: ЗАШУМЛЕННЯ ДАНИХ

print("\n" + "="*80)
print("ЧАСТИНА 3: ЗАШУМЛЕННЯ ДАНИХ")
print("="*80)

# Додавання шуму
print("\n1. Додавання рівномірного шуму [-0.1, 0.1]...")
np.random.seed(42)
noise = np.random.uniform(-0.1, 0.1, X_train_normalized.shape)
X_train_noisy = X_train_normalized + noise

print(f"   ✓ Шум додано до тренувальних даних")
print(f"   Статистика шуму: mean={np.mean(noise):.6f}, std={np.std(noise):.6f}")
print(f"   Зашумлені дані: mean={np.mean(X_train_noisy):.6f}, std={np.std(X_train_noisy):.6f}")

print("\n2. Навчання дерев рішень на зашумлених даних...")
trees_noisy = {}
accuracies_noisy = {'train': [], 'val': []}

for depth in depths:
    print(f"\n   Дерево з max_depth={depth}:")
    
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train_noisy, y_train)
    trees_noisy[depth] = tree
    
    train_acc = accuracy_score(y_train, tree.predict(X_train_noisy))
    val_acc = accuracy_score(y_val, tree.predict(X_val_normalized))
    
    accuracies_noisy['train'].append(train_acc)
    accuracies_noisy['val'].append(val_acc)
    
    print(f"      Train accuracy: {train_acc:.4f}")
    print(f"      Val accuracy:   {val_acc:.4f}")
    print(f"      Різниця (overfit): {train_acc - val_acc:.4f}")

# Візуалізація дерев на зашумлених даних
print("\n3. Візуалізація дерев...")
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for idx, depth in enumerate(depths):
    plot_tree(trees_noisy[depth], 
             ax=axes[idx],
             feature_names=feature_names,
             filled=True,
             rounded=True,
             fontsize=8)
    axes[idx].set_title(f'Decision Tree on Noisy Data (max_depth={depth})', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('part3_decision_trees_noisy.png', dpi=150, bbox_inches='tight')
print("   ✓ Збережено: part3_decision_trees_noisy.png")
plt.close()

print("\n4. Порівняння точності...")
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(depths))
width = 0.35

bars1 = ax.bar(x - width/2, accuracies_noisy['train'], width, label='Train (Noisy)', alpha=0.8)
bars2 = ax.bar(x + width/2, accuracies_noisy['val'], width, label='Validation', alpha=0.8)

ax.set_xlabel('Max Depth', fontsize=12, fontweight='bold')
ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Part 3: Accuracy Comparison (Noisy Data)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(depths)
ax.legend()
ax.grid(axis='y', alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('part3_accuracy_comparison.png', dpi=150, bbox_inches='tight')
print("   ✓ Збережено: part3_accuracy_comparison.png")
plt.close()

print("\n" + "-"*80)
print("ВИСНОВКИ ЧАСТИНИ 3:")
print(f"- Вплив шуму на валідаційну точність: {np.mean(accuracies_original['val']) - np.mean(accuracies_noisy['val']):.4f}")
print(f"- Найкраща валідаційна точність на зашумлених: {max(accuracies_noisy['val']):.4f}")
print("- Шум призводить до зменшення точності на валідаційній вибірці")
print("-"*80)

# ЧАСТИНА 4: ЗНЕШУМЛЕННЯ ЧЕРЕЗ PCA

print("\n" + "="*80)
print("ЧАСТИНА 4: ЗНЕШУМЛЕННЯ ЧЕРЕЗ PCA")
print("="*80)

# PCA на оригінальних даних
print("\n1. Обчислення PCA на оригінальних тренувальних даних...")
pca_original = PCA()
pca_original.fit(X_train_normalized)

cumsum_variance_original = np.cumsum(pca_original.explained_variance_ratio_)
n_components_95_original = np.argmax(cumsum_variance_original >= 0.95) + 1

print(f"   Кількість компонент для 95% variance: {n_components_95_original}")
print(f"   Пояснена дисперсія: {cumsum_variance_original[n_components_95_original-1]:.4f}")

# PCA на зашумлених даних
print("\n2. Обчислення PCA на зашумлених тренувальних даних...")
pca_noisy = PCA()
pca_noisy.fit(X_train_noisy)

cumsum_variance_noisy = np.cumsum(pca_noisy.explained_variance_ratio_)
n_components_95_noisy = np.argmax(cumsum_variance_noisy >= 0.95) + 1

print(f"   Кількість компонент для 95% variance: {n_components_95_noisy}")
print(f"   Пояснена дисперсія: {cumsum_variance_noisy[n_components_95_noisy-1]:.4f}")

print("\n3. Візуалізація PCA компонент...")
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Оригінальні дані
axes[0].plot(range(1, len(cumsum_variance_original)+1), cumsum_variance_original, 'b-o', linewidth=2)
axes[0].axhline(y=0.95, color='r', linestyle='--', label='95% variance')
axes[0].axvline(x=n_components_95_original, color='g', linestyle='--', label=f'{n_components_95_original} components')
axes[0].set_xlabel('Number of Components', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Cumulative Explained Variance', fontsize=12, fontweight='bold')
axes[0].set_title('PCA - Original Data', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Зашумлені дані
axes[1].plot(range(1, len(cumsum_variance_noisy)+1), cumsum_variance_noisy, 'r-o', linewidth=2)
axes[1].axhline(y=0.95, color='r', linestyle='--', label='95% variance')
axes[1].axvline(x=n_components_95_noisy, color='g', linestyle='--', label=f'{n_components_95_noisy} components')
axes[1].set_xlabel('Number of Components', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Cumulative Explained Variance', fontsize=12, fontweight='bold')
axes[1].set_title('PCA - Noisy Data', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('part4_pca_components.png', dpi=150, bbox_inches='tight')
print("   ✓ Збережено: part4_pca_components.png")
plt.close()

print("\n4. Реконструкція даних через PCA (95% variance)...")

# Використовуємо PCA з зашумлених даних для знешумлення
pca_denoising = PCA(n_components=n_components_95_noisy)
pca_denoising.fit(X_train_noisy)

# Трансформація і зворотна трансформація
X_train_pca = pca_denoising.transform(X_train_noisy)
X_train_denoised = pca_denoising.inverse_transform(X_train_pca)

print(f"   ✓ Реконструкція завершена")
print(f"   Розмір після PCA: {X_train_pca.shape}")
print(f"   Розмір після реконструкції: {X_train_denoised.shape}")

print("\n5. Візуалізація порівняння оригінальних, зашумлених та знешумлених даних...")

# Візуалізація на 2D проекції
pca_2d = PCA(n_components=2)
X_original_2d = pca_2d.fit_transform(X_train_normalized[:1000])  # Перші 1000 для швидкості
X_noisy_2d = pca_2d.transform(X_train_noisy[:1000])
X_denoised_2d = pca_2d.transform(X_train_denoised[:1000])

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Оригінальні
scatter1 = axes[0].scatter(X_original_2d[:, 0], X_original_2d[:, 1], 
                          c=y_train[:1000], cmap='viridis', alpha=0.6, s=30)
axes[0].set_title('Original Data (2D PCA)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('PC1', fontsize=12)
axes[0].set_ylabel('PC2', fontsize=12)
plt.colorbar(scatter1, ax=axes[0])

# Зашумлені
scatter2 = axes[1].scatter(X_noisy_2d[:, 0], X_noisy_2d[:, 1], 
                          c=y_train[:1000], cmap='viridis', alpha=0.6, s=30)
axes[1].set_title('Noisy Data (2D PCA)', fontsize=14, fontweight='bold')
axes[1].set_xlabel('PC1', fontsize=12)
axes[1].set_ylabel('PC2', fontsize=12)
plt.colorbar(scatter2, ax=axes[1])

# Знешумлені
scatter3 = axes[2].scatter(X_denoised_2d[:, 0], X_denoised_2d[:, 1], 
                          c=y_train[:1000], cmap='viridis', alpha=0.6, s=30)
axes[2].set_title('Denoised Data (2D PCA)', fontsize=14, fontweight='bold')
axes[2].set_xlabel('PC1', fontsize=12)
axes[2].set_ylabel('PC2', fontsize=12)
plt.colorbar(scatter3, ax=axes[2])

plt.tight_layout()
plt.savefig('part4_2d_projection.png', dpi=150, bbox_inches='tight')
print("   ✓ Збережено: part4_2d_projection.png")
plt.close()

# Порівняння статистик
print("\n6. Статистичне порівняння даних...")
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

data_types = [
    ('Original', X_train_normalized),
    ('Noisy', X_train_noisy),
    ('Denoised', X_train_denoised)
]

for idx, (name, data) in enumerate(data_types):
    # Гістограма значень
    axes[0, idx].hist(data.flatten(), bins=50, alpha=0.7, edgecolor='black')
    axes[0, idx].set_title(f'{name} - Value Distribution', fontsize=12, fontweight='bold')
    axes[0, idx].set_xlabel('Value', fontsize=10)
    axes[0, idx].set_ylabel('Frequency', fontsize=10)
    
    # Середні значення по ознаках
    means = np.mean(data, axis=0)
    axes[1, idx].bar(range(len(means)), means, alpha=0.7)
    axes[1, idx].set_title(f'{name} - Feature Means', fontsize=12, fontweight='bold')
    axes[1, idx].set_xlabel('Feature Index', fontsize=10)
    axes[1, idx].set_ylabel('Mean Value', fontsize=10)
    axes[1, idx].axhline(y=0, color='r', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('part4_data_comparison.png', dpi=150, bbox_inches='tight')
print("   ✓ Збережено: part4_data_comparison.png")
plt.close()

print("\n" + "-"*80)
print("ВИСНОВКИ ЧАСТИНИ 4:")
print(f"- Для 95% variance потрібно {n_components_95_noisy} компонент з {X_train_normalized.shape[1]}")
print(f"- PCA успішно знешумлює дані, зберігаючи основні характеристики")
print(f"- Реконструкція через PCA діє як фільтр низьких частот")
print("-"*80)

# ЧАСТИНА 5: ПОРІВНЯННЯ РЕЗУЛЬТАТІВ

print("\n" + "="*80)
print("ЧАСТИНА 5: ПОРІВНЯННЯ РЕЗУЛЬТАТІВ")
print("="*80)

print("\n1. Навчання дерев рішень на знешумлених даних...")
trees_denoised = {}
accuracies_denoised = {'train': [], 'val': []}

for depth in depths:
    print(f"\n   Дерево з max_depth={depth}:")
    
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train_denoised, y_train)
    trees_denoised[depth] = tree
    
    train_acc = accuracy_score(y_train, tree.predict(X_train_denoised))
    val_acc = accuracy_score(y_val, tree.predict(X_val_normalized))
    
    accuracies_denoised['train'].append(train_acc)
    accuracies_denoised['val'].append(val_acc)
    
    print(f"      Train accuracy: {train_acc:.4f}")
    print(f"      Val accuracy:   {val_acc:.4f}")
    print(f"      Різниця (overfit): {train_acc - val_acc:.4f}")

print("\n2. Візуалізація дерев на знешумлених даних...")
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for idx, depth in enumerate(depths):
    plot_tree(trees_denoised[depth], 
             ax=axes[idx],
             feature_names=feature_names,
             filled=True,
             rounded=True,
             fontsize=8)
    axes[idx].set_title(f'Decision Tree on Denoised Data (max_depth={depth})', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('part5_decision_trees_denoised.png', dpi=150, bbox_inches='tight')
print("   ✓ Збережено: part5_decision_trees_denoised.png")
plt.close()

print("\n3. Фінальне порівняння точності...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Підграфік 1: Порівняння train accuracy
x = np.arange(len(depths))
width = 0.25

ax = axes[0, 0]
bars1 = ax.bar(x - width, accuracies_original['train'], width, label='Original', alpha=0.8)
bars2 = ax.bar(x, accuracies_noisy['train'], width, label='Noisy', alpha=0.8)
bars3 = ax.bar(x + width, accuracies_denoised['train'], width, label='Denoised', alpha=0.8)

ax.set_xlabel('Max Depth', fontsize=12, fontweight='bold')
ax.set_ylabel('Train Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Train Accuracy Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(depths)
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Підграфік 2: Порівняння validation accuracy
ax = axes[0, 1]
bars1 = ax.bar(x - width, accuracies_original['val'], width, label='Original', alpha=0.8)
bars2 = ax.bar(x, accuracies_noisy['val'], width, label='Noisy', alpha=0.8)
bars3 = ax.bar(x + width, accuracies_denoised['val'], width, label='Denoised', alpha=0.8)

ax.set_xlabel('Max Depth', fontsize=12, fontweight='bold')
ax.set_ylabel('Validation Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(depths)
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Підграфік 3: Лінійне порівняння для кожної глибини
ax = axes[1, 0]
for i, depth in enumerate(depths):
    ax.plot(['Original', 'Noisy', 'Denoised'], 
           [accuracies_original['val'][i], accuracies_noisy['val'][i], accuracies_denoised['val'][i]],
           marker='o', linewidth=2, markersize=8, label=f'Depth={depth}')

ax.set_ylabel('Validation Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Validation Accuracy Progression', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(alpha=0.3)

# Підграфік 4: Таблиця результатів
ax = axes[1, 1]
ax.axis('off')

# Створення таблиці
table_data = []
table_data.append(['Depth', 'Original', 'Noisy', 'Denoised', 'Improvement'])
for i, depth in enumerate(depths):
    improvement = accuracies_denoised['val'][i] - accuracies_noisy['val'][i]
    table_data.append([
        f'{depth}',
        f'{accuracies_original["val"][i]:.4f}',
        f'{accuracies_noisy["val"][i]:.4f}',
        f'{accuracies_denoised["val"][i]:.4f}',
        f'{improvement:+.4f}'
    ])

table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                colWidths=[0.15, 0.2, 0.2, 0.2, 0.25])
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

# Стилізація заголовків
for i in range(5):
    table[(0, i)].set_facecolor('#4CAF50')
    table[(0, i)].set_text_props(weight='bold', color='white')

ax.set_title('Validation Accuracy Summary Table', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('part5_final_comparison.png', dpi=150, bbox_inches='tight')
print("   ✓ Збережено: part5_final_comparison.png")
plt.close()

# 5.4 Детальний аналіз
print("\n4. Детальний аналіз результатів...")
print("\n   Порівняння середньої точності на validation:")
print(f"      Original:  {np.mean(accuracies_original['val']):.4f}")
print(f"      Noisy:     {np.mean(accuracies_noisy['val']):.4f}")
print(f"      Denoised:  {np.mean(accuracies_denoised['val']):.4f}")

print("\n   Покращення після знешумлення:")
for i, depth in enumerate(depths):
    improvement = accuracies_denoised['val'][i] - accuracies_noisy['val'][i]
    print(f"      Depth {depth}: {improvement:+.4f} ({improvement/accuracies_noisy['val'][i]*100:+.2f}%)")
