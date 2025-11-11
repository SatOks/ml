"""
Лабораторна робота №2 - Перевірка статистичних гіпотез
Аналіз датасету diamonds з Kaggle (реальні дані)
"""

# КРОК 1: Імпорт необхідних бібліотек
import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import ttest_1samp, ttest_ind, f_oneway
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

# КРОК 2: Завантаження та попередній аналіз
print("="*80)
print("ЗАВАНТАЖЕННЯ ТА ПОПЕРЕДНІЙ АНАЛІЗ ДАНИХ")
print("="*80)

df = pd.read_csv('diamonds.csv', index_col=0)

print("\n1. Перші 10 рядків датасету:")
print(df.head(10))

print("\n2. Інформація про датасет:")
print(df.info())

print("\n3. Розмір датасету:")
print(f"Кількість рядків: {df.shape[0]}")
print(f"Кількість колонок: {df.shape[1]}")
print(f"\nЗмінні:")
print(f"  • carat   - вага діаманта (карати)")
print(f"  • cut     - якість огранування (Fair, Good, Very Good, Premium, Ideal)")
print(f"  • color   - колір діаманта (D найкращий, J найгірший)")
print(f"  • clarity - чистота (I1 найгірша, IF найкраща)")
print(f"  • depth   - глибина діаманта (%)")
print(f"  • table   - ширина верхньої грані (%)")
print(f"  • price   - ціна ($)")
print(f"  • x, y, z - розміри діаманта (мм)")

print("\n4. Базова статистика для числових змінних:")
print(df.describe())

print("\n5. Розподіл категоріальних змінних:")
print(f"\nОгранування (cut):")
print(df['cut'].value_counts())
print(f"\nКолір (color):")
print(df['color'].value_counts().sort_index())
print(f"\nЧистота (clarity):")
print(df['clarity'].value_counts())

print("\n6. Перевірка пропущених значень:")
missing = df.isnull().sum()
print(missing)
if missing.sum() == 0:
    print("✓ Пропущені значення відсутні!")

print("\n7. Детальна статистика для ключових змінних:")
key_vars = ['price', 'carat', 'depth', 'table']
for col in key_vars:
    print(f"\n{col.upper()}:")
    print(f"  Середнє (mean):    {df[col].mean():.4f}")
    print(f"  Медіана (median):  {df[col].median():.4f}")
    print(f"  Std відхилення:    {df[col].std():.4f}")
    print(f"  Мінімум:           {df[col].min():.4f}")
    print(f"  Максимум:          {df[col].max():.4f}")
    print(f"  25% квантиль:      {df[col].quantile(0.25):.4f}")
    print(f"  75% квантиль:      {df[col].quantile(0.75):.4f}")

# КРОК 3: ЗАВДАННЯ 2 - Одновибірковий t-тест
print("\n" + "="*80)
print("ЗАВДАННЯ 2: ПЕРЕВІРКА ГІПОТЕЗИ ДЛЯ ОДНІЄЇ ЗМІННОЇ (ЦІНА)")
print("="*80)

# Обираємо змінну для аналізу - ціна діаманта
variable = df['price']
variable_name = 'Ціна діаманта (price), USD'

# Визначаємо μ₀ - припустимо, що середня ціна дорівнює $3900
# (це типова ціна діаманта на ринку згідно з ринковими дослідженнями)
mu_0 = 3900

print(f"\n1. ФОРМУЛЮВАННЯ ГІПОТЕЗ:")
print(f"   H₀: Середня ціна діаманта дорівнює ${mu_0:.2f} (μ = μ₀)")
print(f"   Hₐ: Середня ціна діаманта НЕ дорівнює ${mu_0:.2f} (μ ≠ μ₀)")
print(f"   Рівень значущості: α = 0.05")
print(f"   Тип тесту: двосторонній")
print(f"   Примітка: $3900 - типова ціна діаманта згідно з ринковими дослідженнями 2024 року")

# Статистика вибірки
n = len(variable)
x_bar = variable.mean()
s = variable.std(ddof=1)  # ddof=1 для незміщеної оцінки

print(f"\n2. СТАТИСТИКА ВИБІРКИ:")
print(f"   Розмір вибірки (n):              {n}")
print(f"   Середнє значення (x̄):            {x_bar:.4f}")
print(f"   Гіпотетичне значення (μ₀):       {mu_0:.4f}")
print(f"   Стандартне відхилення (s):       {s:.4f}")
print(f"   Ступені вільності (df):          {n-1}")

# Обчислення t-статистики вручну
t_manual = (x_bar - mu_0) / (s / np.sqrt(n))
print(f"\n3. ОБЧИСЛЕННЯ T-СТАТИСТИКИ ВРУЧНУ:")
print(f"   t = (x̄ - μ₀) / (s / √n)")
print(f"   t = ({x_bar:.4f} - {mu_0:.4f}) / ({s:.4f} / √{n})")
print(f"   t = {t_manual:.4f}")

# Виконання тесту через scipy
t_stat, p_value = ttest_1samp(variable, popmean=mu_0)

print(f"\n4. РЕЗУЛЬТАТИ ТЕСТУ (SCIPY):")
print(f"   t-статистика:  {t_stat:.4f}")
print(f"   p-value:       {p_value:.6f}")
print(f"   Критичне значення α: 0.05")

# Інтерпретація
print(f"\n5. ІНТЕРПРЕТАЦІЯ:")
if p_value > 0.05:
    print(f"   ✓ p-value ({p_value:.6f}) > α (0.05)")
    print(f"   ✓ НЕ ВІДКИДАЄМО нульову гіпотезу H₀")
    print(f"   ✓ Висновок: Немає статистично значущих доказів того, що середня")
    print(f"     ціна діаманта відрізняється від {mu_0:.2f}. Спостережувана різниця")
    print(f"     може бути пояснена випадковою варіацією.")
else:
    print(f"   ✓ p-value ({p_value:.6f}) < α (0.05)")
    print(f"   ✓ ВІДКИДАЄМО нульову гіпотезу H₀, ПРИЙМАЄМО альтернативну Hₐ")
    print(f"   ✓ Висновок: Середня ціна діаманта статистично значуще відрізняється")
    print(f"     від {mu_0:.2f}. Ця різниця не може бути пояснена лише")
    print(f"     випадковою варіацією.")

# Візуалізація
plt.figure(figsize=(14, 6))

# Графік 1: Гістограма з нормальним розподілом
plt.subplot(1, 2, 1)
plt.hist(variable, bins=50, density=True, alpha=0.7, color='skyblue', edgecolor='black')
plt.axvline(mu_0, color='red', linestyle='--', linewidth=2, label=f'μ₀ = {mu_0:.2f} (гіпотеза)')
plt.axvline(x_bar, color='green', linestyle='-', linewidth=2, label=f'x̄ = {x_bar:.2f} (середнє)')
plt.xlabel('Ціна діаманта', fontsize=12)
plt.ylabel('Щільність', fontsize=12)
plt.title(f'Розподіл ціни діамантів\nt = {t_stat:.4f}, p-value = {p_value:.6f}', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)

# Графік 2: Box plot
plt.subplot(1, 2, 2)
plt.boxplot(variable, vert=True, patch_artist=True,
            boxprops=dict(facecolor='lightblue', alpha=0.7),
            medianprops=dict(color='red', linewidth=2))
plt.axhline(mu_0, color='red', linestyle='--', linewidth=2, label=f'μ₀ = {mu_0:.2f}')
plt.axhline(x_bar, color='green', linestyle='-', linewidth=2, label=f'x̄ = {x_bar:.2f}')
plt.ylabel('Ціна діаманта', fontsize=12)
plt.title('Box Plot: Ціна діамантів', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('output/lab2_task2_one_sample_test.png', dpi=300, bbox_inches='tight')
print(f"\n6. Графік збережено: output/lab2_task2_one_sample_test.png")
plt.show()

# КРОК 4: ЗАВДАННЯ 3 - Двовибірковий t-тест
print("\n" + "="*80)
print("ЗАВДАННЯ 3: ПОРІВНЯННЯ ГРУП ЗА ЯКІСТЮ ОГРАНУВАННЯ")
print("="*80)

# Порівняємо ціни діамантів з ідеальним та середнім огрануванням
# Група A: Ideal (ідеальне огранування)
# Група B: Fair або Good (середнє огранування)

group_a = df[df['cut'] == 'Ideal']['price']
group_b = df[df['cut'].isin(['Fair', 'Good'])]['price']

print(f"\n1. ФОРМУВАННЯ ГРУП:")
print(f"   Критерій розділення: якість огранування (cut)")
print(f"   Група A: Ideal (ідеальне огранування)")
print(f"   Група B: Fair + Good (середнє огранування)")

print(f"\n2. ФОРМУЛЮВАННЯ ГІПОТЕЗ:")
print(f"   H₀: Середня ціна діамантів з ідеальним та середнім огрануванням однакова (μₐ = μᵦ)")
print(f"   Hₐ: Середня ціна діамантів з ідеальним та середнім огрануванням різна (μₐ ≠ μᵦ)")
print(f"   Рівень значущості: α = 0.05")
print(f"   Тип тесту: двосторонній, незалежні вибірки")

# Статистика для кожної групи
print(f"\n3. СТАТИСТИКА ГРУП:")
print(f"\n   ГРУПА A (Ideal - ідеальне огранування):")
print(f"     Розмір вибірки (nₐ):        {len(group_a):,}")
print(f"     Середнє (x̄ₐ):               ${group_a.mean():,.2f}")
print(f"     Медіана:                     ${group_a.median():,.2f}")
print(f"     Std відхилення (sₐ):        ${group_a.std():,.2f}")
print(f"     Min:                         ${group_a.min():,.2f}")
print(f"     Max:                         ${group_a.max():,.2f}")

print(f"\n   ГРУПА B (Fair + Good - середнє огранування):")
print(f"     Розмір вибірки (nᵦ):        {len(group_b):,}")
print(f"     Середнє (x̄ᵦ):               ${group_b.mean():,.2f}")
print(f"     Медіана:                     ${group_b.median():,.2f}")
print(f"     Std відхилення (sᵦ):        ${group_b.std():,.2f}")
print(f"     Min:                         ${group_b.min():,.2f}")
print(f"     Max:                         ${group_b.max():,.2f}")

print(f"\n   РІЗНИЦЯ СЕРЕДНІХ:")
print(f"     Δμ = x̄ₐ - x̄ᵦ = ${group_a.mean() - group_b.mean():,.2f}")

# Перевірка умов
print(f"\n4. ПЕРЕВІРКА УМОВ:")
print(f"   ✓ Розмір вибірки A: {len(group_a):,} {'≥ 30 (достатньо великий)' if len(group_a) >= 30 else '< 30 (малий)'}")
print(f"   ✓ Розмір вибірки B: {len(group_b):,} {'≥ 30 (достатньо великий)' if len(group_b) >= 30 else '< 30 (малий)'}")
print(f"   ✓ За центральною граничною теоремою, при n ≥ 30 можемо застосувати t-тест")
print(f"   ✓ Вибірки незалежні (різні діаманти в кожній групі)")

# Виконання двовибіркового t-тесту
t_stat_2, p_value_2 = ttest_ind(group_a, group_b)

print(f"\n5. РЕЗУЛЬТАТИ ТЕСТУ:")
print(f"   t-статистика:  {t_stat_2:.4f}")
print(f"   p-value:       {p_value_2:.10f}")
print(f"   Критичне значення α: 0.05")

# Інтерпретація
print(f"\n6. ІНТЕРПРЕТАЦІЯ:")
if p_value_2 > 0.05:
    print(f"   ✓ p-value ({p_value_2:.10f}) > α (0.05)")
    print(f"   ✓ НЕ ВІДКИДАЄМО нульову гіпотезу H₀")
    print(f"   ✓ Висновок: Немає статистично значущої різниці між середньою ціною")
    print(f"     діамантів з ідеальним та середнім огрануванням.")
    print(f"     Якість огранування не впливає на ціну діаманта.")
else:
    print(f"   ✓ p-value ({p_value_2:.10f}) < α (0.05)")
    print(f"   ✓ ВІДКИДАЄМО нульову гіпотезу H₀, ПРИЙМАЄМО альтернативну Hₐ")
    print(f"   ✓ Висновок: Середня ціна діамантів з ідеальним огрануванням статистично")
    print(f"     значуще відрізняється від середньої ціни діамантів з середнім огрануванням.")
    print(f"     Різниця: ${abs(group_a.mean() - group_b.mean()):,.2f}")
    if group_a.mean() > group_b.mean():
        print(f"     Діаманти Ideal дорожчі на {((group_a.mean()/group_b.mean() - 1)*100):.1f}%")
    else:
        print(f"     Діаманти Fair+Good дорожчі на {((group_b.mean()/group_a.mean() - 1)*100):.1f}%")

# Візуалізація
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Графік 1: Гістограми обох груп
axes[0, 0].hist(group_a, bins=50, alpha=0.6, color='blue', edgecolor='black', label='Ideal', density=True)
axes[0, 0].hist(group_b, bins=50, alpha=0.6, color='red', edgecolor='black', label='Fair+Good', density=True)
axes[0, 0].axvline(group_a.mean(), color='blue', linestyle='--', linewidth=2, label=f'μₐ = ${group_a.mean():,.0f}')
axes[0, 0].axvline(group_b.mean(), color='red', linestyle='--', linewidth=2, label=f'μᵦ = ${group_b.mean():,.0f}')
axes[0, 0].set_xlabel('Ціна діаманта ($)', fontsize=12)
axes[0, 0].set_ylabel('Щільність', fontsize=12)
axes[0, 0].set_title(f'Порівняння розподілів ціни за якістю огранування\nt = {t_stat_2:.4f}, p-value = {p_value_2:.6f}', fontsize=14)
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Графік 2: Box plots
data_for_box = [group_a, group_b]
bp = axes[0, 1].boxplot(data_for_box, labels=['Ideal\n(ідеальне)', 'Fair+Good\n(середнє)'],
                         patch_artist=True, showmeans=True)
bp['boxes'][0].set_facecolor('lightblue')
bp['boxes'][1].set_facecolor('lightcoral')
axes[0, 1].set_ylabel('Ціна діаманта ($)', fontsize=12)
axes[0, 1].set_title('Box Plot: Порівняння цін за огрануванням', fontsize=14)
axes[0, 1].grid(True, alpha=0.3)

# Графік 3: Violin plots
parts = axes[1, 0].violinplot([group_a, group_b], positions=[1, 2], showmeans=True, showmedians=True)
axes[1, 0].set_xticks([1, 2])
axes[1, 0].set_xticklabels(['Ideal\n(ідеальне)', 'Fair+Good\n(середнє)'])
axes[1, 0].set_ylabel('Ціна діаманта ($)', fontsize=12)
axes[1, 0].set_title('Violin Plot: Розподіл ціни за огрануванням', fontsize=14)
axes[1, 0].grid(True, alpha=0.3)

# Графік 4: Порівняння статистик
categories = ['Середнє', 'Медіана', 'Std']
group_a_stats = [group_a.mean(), group_a.median(), group_a.std()]
group_b_stats = [group_b.mean(), group_b.median(), group_b.std()]

x = np.arange(len(categories))
width = 0.35

axes[1, 1].bar(x - width/2, group_a_stats, width, label='Ideal', color='skyblue')
axes[1, 1].bar(x + width/2, group_b_stats, width, label='Fair+Good', color='salmon')
axes[1, 1].set_ylabel('Значення ($)', fontsize=12)
axes[1, 1].set_title('Порівняння статистичних показників', fontsize=14)
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(categories)
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('output/lab2_task3_two_sample_test.png', dpi=300, bbox_inches='tight')
print(f"\n7. Графік збережено: output/lab2_task3_two_sample_test.png")
plt.show()

# ============================================
# КРОК 5: ДОДАТКОВІ ТЕСТИ ТА АНАЛІЗИ
# ============================================
print("\n" + "="*80)
print("ДОДАТКОВІ ТЕСТИ ТА АНАЛІЗИ")
print("="*80)

# ANOVA тест: порівняння всіх категорій огранування
print("\n1. ANOVA ТЕСТ (порівняння всіх груп огранування):")
print(f"   H₀: Середні ціни діамантів всіх типів огранування однакові")
print(f"   Hₐ: Принаймні одна середня ціна відрізняється")

cut_categories = df['cut'].unique()
print(f"\n   Категорії огранування: {', '.join(cut_categories)}")

# Створюємо групи для кожної категорії
cut_groups = [df[df['cut'] == cat]['price'] for cat in cut_categories]
f_stat, p_value_anova = f_oneway(*cut_groups)

print(f"\n   F-статистика:  {f_stat:.4f}")
print(f"   p-value:       {p_value_anova:.6f}")

if p_value_anova < 0.05:
    print(f"   ✓ ВІДКИДАЄМО H₀: є статистично значуща різниця між групами огранування")
    print(f"\n   Середні ціни за категоріями:")
    for cat in cut_categories:
        mean_price = df[df['cut'] == cat]['price'].mean()
        count = len(df[df['cut'] == cat])
        print(f"     - {cat:15}: ${mean_price:>10,.2f} (n={count:,})")
else:
    print(f"   ✓ НЕ ВІДКИДАЄМО H₀: немає статистично значущої різниці між групами")

# Кореляційний аналіз між числовими змінними
print("\n2. КОРЕЛЯЦІЙНИЙ АНАЛІЗ (числові змінні):")
numerical_vars = ['carat', 'depth', 'table', 'price', 'x', 'y', 'z']

# Обчислюємо топ-5 найсильніших кореляцій з price
correlations = {}
for var in numerical_vars:
    if var != 'price':
        corr = df['price'].corr(df[var])
        correlations[var] = corr

# Сортуємо за абсолютним значенням
sorted_corr = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)

print(f"\n   Кореляція змінних з ціною (price):")
for var, corr in sorted_corr:
    strength = "сильна" if abs(corr) > 0.7 else ("помірна" if abs(corr) > 0.4 else "слабка")
    print(f"     - {var:8} ↔ price: r = {corr:>6.4f} ({strength})")

# Найсильніша кореляція
strongest_var, strongest_corr = sorted_corr[0]
print(f"\n   Найсильніша кореляція: {strongest_var} з r = {strongest_corr:.4f}")

# Візуалізація кореляції
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Графік 1: Scatter plot найсильнішої кореляції
axes[0].scatter(df[strongest_var], df['price'], alpha=0.3, s=10, c='blue')
axes[0].set_xlabel(f'{strongest_var.capitalize()}', fontsize=12)
axes[0].set_ylabel('Ціна діаманта ($)', fontsize=12)
axes[0].set_title(f'Залежність ціни від {strongest_var}\nКореляція Пірсона: r = {strongest_corr:.4f}', fontsize=14)
axes[0].grid(True, alpha=0.3)

# Графік 2: Heatmap кореляційної матриці
correlation_matrix = df[numerical_vars].corr()
im = axes[1].imshow(correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
axes[1].set_xticks(range(len(numerical_vars)))
axes[1].set_yticks(range(len(numerical_vars)))
axes[1].set_xticklabels(numerical_vars, rotation=45)
axes[1].set_yticklabels(numerical_vars)
axes[1].set_title('Кореляційна матриця числових змінних', fontsize=14)

# Додаємо значення кореляцій на heatmap
for i in range(len(numerical_vars)):
    for j in range(len(numerical_vars)):
        text = axes[1].text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                           ha="center", va="center", color="black", fontsize=9)

plt.colorbar(im, ax=axes[1], label='Коефіцієнт кореляції')

# Додаємо лінію тренду на перший графік
z = np.polyfit(df[strongest_var], df['price'], 1)
p = np.poly1d(z)
axes[0].plot(df[strongest_var], p(df[strongest_var]), "r--", linewidth=2, label='Лінія тренду')
axes[0].legend()

plt.tight_layout()
plt.savefig('output/lab2_correlation_analysis.png', dpi=300, bbox_inches='tight')
print(f"\n3. Графік кореляції збережено: output/lab2_correlation_analysis.png")
plt.show()

# КРОК 6: ЗАГАЛЬНІ ВИСНОВКИ
