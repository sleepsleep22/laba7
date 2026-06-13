import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.ticker import MaxNLocator

# --- ЭТАП 1. Инициализация и глобальные настройки ---
mpl.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Helvetica']
mpl.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="whitegrid")

df_raw = None
df_work = None
fig = None
canvas = None
current_chart = "line"

VARIANT_NUMBER = 19

RU_TO_EN_METRICS = {
    'Напряжение (кВ)': 'volt',
    'Сила тока (А)': 'cur',
    'Частота тока (Гц)': 'freq',
    'Коэффициент мощности (cos φ)': 'pf',
    'Сглаженная частота (MA)': 'freq_moving_avg',
    'Приращение мощности (Δpf)': 'pf_diff'
}

METRIC_LABELS = {
    'volt': 'Напряжение на шинах (кВ)',
    'cur': 'Сила тока нагрузки (А)',
    'freq': 'Частота тока (Гц)',
    'pf': 'Коэффициент мощности (cos φ)',
    'freq_moving_avg': 'Сглаженная частота (MA k=40, Гц)',
    'pf_diff': 'Приращение коэффициента мощности (Δpf)'
}


# --- ЭТАП 2. Предобработка и Feature Engineering ---
def preprocess_data():
    global df_raw
    if df_raw is None: return None

    print("Выполнение предобработки данных...")
    df = df_raw.copy()

    # Добавление обязательных признаков
    df['status'] = np.where(df['pf'] >= 0.85, 'Оптимально', 'Реактивная нагрузка')
    df['datetime'] = pd.to_datetime(df['ts'], unit='s', errors='coerce')
    df['time_of_day'] = pd.cut(df['datetime'].dt.hour, bins=[-1, 6, 12, 18, 24],
                               labels=['Ночь', 'Утро', 'День', 'Вечер'])
    df['volt_level'] = pd.cut(df['volt'], bins=[0, 10, 115, 500], labels=['Низкое', 'Номинал', 'Высокое'])

    # Фильтрация параметров по спецификации Варианта 19
    df['pf'] = df['pf'].clip(lower=0.5, upper=1.0)
    df = df[(df['freq'] >= 49.5) & (df['freq'] <= 50.5)]

    # Расчет производных признаков
    df = df.sort_values(by=['sub_id', 'ts'])
    df['freq_moving_avg'] = df.groupby('sub_id')['freq'].transform(lambda x: x.rolling(window=40, min_periods=1).mean())
    df['pf_diff'] = df.groupby('sub_id')['pf'].diff().fillna(0.0)

    # Исправленный расчет IQR без конфликта имен
    q1 = df.groupby('sub_id')['volt'].transform('quantile', 0.25)
    q3 = df.groupby('sub_id')['volt'].transform('quantile', 0.75)
    calculated_iqr = q3 - q1
    df['volt'] = df['volt'].clip(lower=q1 - 1.5 * calculated_iqr, upper=q3 + 1.5 * calculated_iqr)

    # Оптимизация типов данных
    for col in ['volt', 'cur', 'pf', 'freq', 'freq_moving_avg', 'pf_diff']:
        df[col] = df[col].astype('float32')
    df['sub_id'] = df['sub_id'].astype('int16')
    df['ts'] = df['ts'].astype('int32')

    return df


def get_selected_metric_column():
    ru_value = metric_filter.get()
    return RU_TO_EN_METRICS.get(ru_value, 'freq')


def get_target_dataframe():
    """Возвращает отфильтрованный датафрейм с жестким ограничением на кол-во точек"""
    global df_work
    if df_work is None: return None

    selected_sub = sub_filter.get()

    if selected_sub == "Все":
        df_sub = df_work.copy()
    else:
        df_sub = df_work.query(f"sub_id == {int(selected_sub)}").copy()

    try:
        limit_text = rows_entry.get().strip()
        if limit_text.lower() != "все" and limit_text != "":
            max_points = int(limit_text)
            if len(df_sub) > max_points:
                step = max(1, len(df_sub) // max_points)
                df_sub = df_sub.iloc[::step].head(max_points)
    except ValueError:
        pass

    return df_sub


def get_max_points_limit():
    try:
        limit_text = rows_entry.get().strip()
        if limit_text.lower() == "все" or limit_text == "":
            return 999999
        return int(limit_text)
    except ValueError:
        return 30


# --- ЭТАП 4. Раздельные функции отрисовки графиков ---
def optimize_axes_labels(ax):
    """ Настройка адаптивных подписей, предотвращающая наплыв текста """
    ax.tick_params(axis='x', rotation=45, labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=12, prune='both'))


def plot_line():
    """ 1. Линейный график """
    global current_chart
    current_chart = "line"
    fig.clear()

    selected_sub = sub_filter.get()
    selected_metric = get_selected_metric_column()
    ax = fig.add_subplot(111)

    df_plot = get_target_dataframe()

    if selected_sub == "Все":
        df_resampled = df_plot.groupby('ts')[selected_metric].mean().reset_index()
        sns.lineplot(data=df_resampled, x='ts', y=selected_metric, ax=ax, color='#2a9d8f', linewidth=1.5,
                     label='Среднее по сети')
        ax.set_title("Общий временной тренд энергосети (Усредненный)", fontsize=11, fontweight='bold')
    else:
        sns.lineplot(data=df_plot, x='ts', y=selected_metric, ax=ax, color='#1d3557', linewidth=1.5, label='Значение')
        if selected_metric == 'freq':
            sns.lineplot(data=df_plot, x='ts', y='freq_moving_avg', ax=ax, label='MA Тренд', color='#e63946', alpha=0.8)
        ax.set_title(f"Подстанция {selected_sub}: Временной тренд параметра", fontsize=11, fontweight='bold')

    ax.set_xlabel("Метка времени замера (ts)")
    ax.set_ylabel(METRIC_LABELS.get(selected_metric, selected_metric))
    optimize_axes_labels(ax)

    status_label.config(text=f"Линейный график | Объект: {selected_sub} | Выведено точек: {len(df_plot)}")
    fig.tight_layout()
    canvas.draw_idle()


def plot_bar():
    """ 2. Столбчатый график (Строго столбики во всех режимах с учетом лимита детализации) """
    global current_chart
    current_chart = "bar"
    fig.clear()

    selected_sub = sub_filter.get()
    selected_metric = get_selected_metric_column()
    ax = fig.add_subplot(111)

    points_limit = get_max_points_limit()

    if selected_sub == "Все":
        # Анализ среднего значения по подстанциям
        df_agg = df_work.groupby('sub_id').agg({selected_metric: 'mean'}).reset_index()

        # Строгое применение лимита точек к количеству отображаемых подстанций
        if len(df_agg) > points_limit:
            df_agg = df_agg.head(points_limit)

        df_agg['sub_id_str'] = df_agg['sub_id'].astype(str)

        sns.barplot(data=df_agg, x='sub_id_str', y=selected_metric, ax=ax, palette='Blues_d', hue='sub_id_str',
                    legend=False)
        ax.set_title(f"Сравнительный анализ среднего значения (Показано {len(df_agg)} подстанций)", fontsize=11,
                     fontweight='bold')
        ax.set_xlabel("Идентификатор подстанции (sub_id)")

        y_min = df_agg[selected_metric].min()
        y_max = df_agg[selected_metric].max()
        margin = (y_max - y_min) * 0.1 if y_max != y_min else 0.5
        ax.set_ylim(y_min - margin, y_max + margin)
    else:
        # Столбики замеров для одной конкретной подстанции
        df_plot = get_target_dataframe().copy()
        df_plot['ts_str'] = df_plot['ts'].astype(str)

        sns.barplot(data=df_plot, x='ts_str', y=selected_metric, ax=ax, color='#457b9d', hue='ts_str', legend=False)
        ax.set_title(f"Подстанция {selected_sub}: Распределение значений по замерам (Точек: {len(df_plot)})",
                     fontsize=11, fontweight='bold')
        ax.set_xlabel("Метка времени (ts)")

        y_min = df_plot[selected_metric].min()
        y_max = df_plot[selected_metric].max()
        margin = (y_max - y_min) * 0.1 if y_max != y_min else 0.5
        ax.set_ylim(y_min - margin, y_max + margin)

    ax.set_ylabel(METRIC_LABELS.get(selected_metric, selected_metric))
    optimize_axes_labels(ax)

    if selected_metric == 'pf':
        ax.axhline(0.85, color='red', linestyle='--', linewidth=1.5, label='Целевой порог 0.85')
        ax.legend()

    status_label.config(
        text=f"Столбчатый график | Выведено элементов: {len(df_agg) if selected_sub == 'Все' else len(df_plot)}")
    fig.tight_layout()
    canvas.draw_idle()


def plot_scatter():
    """ 3. Точечный график """
    global current_chart
    current_chart = "scatter"
    fig.clear()

    selected_sub = sub_filter.get()
    selected_metric = get_selected_metric_column()
    ax = fig.add_subplot(111)

    df_plot = get_target_dataframe()

    if selected_sub == "Все":
        sns.scatterplot(data=df_plot, x='cur', y=selected_metric, hue='sub_id', palette='tab10', alpha=0.5, ax=ax)
        ax.set_title("Общая нагрузочная характеристика всех подстанций сети", fontsize=11, fontweight='bold')
    else:
        sns.scatterplot(data=df_plot, x='cur', y=selected_metric, hue='status', palette='Set1', alpha=0.7, ax=ax)
        ax.set_title(f"Подстанция {selected_sub}: Нагрузочная характеристика", fontsize=11, fontweight='bold')

    ax.set_xlabel(METRIC_LABELS['cur'])
    ax.set_ylabel(METRIC_LABELS.get(selected_metric, selected_metric))
    optimize_axes_labels(ax)

    status_label.config(text=f"Точечный график | Точек выведено: {len(df_plot)}")
    fig.tight_layout()
    canvas.draw_idle()


def plot_heatmap():
    """ 4. Тепловая карта """
    global current_chart
    current_chart = "heatmap"
    fig.clear()

    selected_sub = sub_filter.get()
    selected_metric = get_selected_metric_column()
    ax = fig.add_subplot(111)

    df_plot = get_target_dataframe()

    pivot_matrix = df_plot.pivot_table(
        values=selected_metric,
        index='time_of_day',
        columns='volt_level',
        aggfunc='mean' if selected_metric != 'pf' else 'count',
        observed=False
    ).fillna(0)

    sns.heatmap(pivot_matrix, annot=True, cmap='YlGnBu', fmt='.2f' if selected_metric != 'pf' else '.0f',
                linewidths=0.5, ax=ax)
    ax.set_title(f"Матрица состояний параметра ({metric_filter.get()})", fontsize=11, fontweight='bold')

    status_label.config(text=f"Тепловая карта | Подстанция: {selected_sub}")
    fig.tight_layout()
    canvas.draw_idle()


# --- ЭТАП 5. Управление потоками данных и событиями ---
def refresh_chart():
    if df_work is None: return
    if current_chart == "line":
        plot_line()
    elif current_chart == "bar":
        plot_bar()
    elif current_chart == "scatter":
        plot_scatter()
    elif current_chart == "heatmap":
        plot_heatmap()


def reset_filters():
    if df_work is not None:
        sub_filter.current(0)
        metric_filter.current(2)
        rows_entry.delete(0, tk.END)
        rows_entry.insert(0, "30")
        refresh_chart()
        messagebox.showinfo("Сброс", "Все фильтры сброшены.")


def load_initial_data():
    global df_raw, df_work
    try:
        df_raw = pd.read_csv('data.csv', sep=',', encoding='utf-8-sig')
        df_raw.columns = df_raw.columns.str.replace(r'[\r\n\t]', '', regex=True).str.strip()

        if 'sub_id' not in df_raw.columns:
            df_raw.columns = ['ts', 'sub_id', 'volt', 'cur', 'pf', 'freq']

        df_work = preprocess_data()

        unique_subs = ["Все"] + [str(x) for x in sorted(df_work['sub_id'].unique())]
        sub_filter['values'] = unique_subs
        sub_filter.current(0)

        refresh_chart()
    except Exception as e:
        messagebox.showerror("Ошибка загрузки", f"Не удалось прочитать data.csv:\n{str(e)}")


def export_plot():
    if df_work is None: return
    filepath = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG Графика", "*.png"), ("PDF Документ", "*.pdf")])
    if filepath:
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        messagebox.showinfo("Экспорт", "График успешно сохранен!")


# --- ЭТАП 3. Построение Оконного Графического Интерфейса ---
root = tk.Tk()
root.title(f"Промышленный Дашборд Энергосети: Вариант {VARIANT_NUMBER}")

if mpl.get_backend() == 'MacOSX':
    root.geometry("1200x820")
else:
    root.geometry("1150x760")
root.configure(bg="#f5f6f8")

# --- Панель Настроек (Фильтры + Детализация) ---
filter_frame = tk.Frame(root, bg="#ffffff", highlightbackground="#e2e8f0", highlightthickness=1)
filter_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

tk.Label(filter_frame, text="Sub_ID подстанции:", bg="#ffffff", font=("Arial", 10, "bold"), fg="#334155").pack(
    side=tk.LEFT, padx=10, pady=10)
sub_filter = ttk.Combobox(filter_frame, width=8, state="readonly")
sub_filter.pack(side=tk.LEFT, padx=5, pady=10)
sub_filter.bind("<<ComboboxSelected>>", lambda e: refresh_chart())

tk.Label(filter_frame, text="Параметр (Ось Y):", bg="#ffffff", font=("Arial", 10, "bold"), fg="#334155").pack(
    side=tk.LEFT, padx=15, pady=10)
metric_filter = ttk.Combobox(filter_frame, width=25, state="readonly")
metric_filter.pack(side=tk.LEFT, padx=5, pady=10)
metric_filter.bind("<<ComboboxSelected>>", lambda e: refresh_chart())

tk.Label(filter_frame, text="Детализация (кол-во точек):", bg="#ffffff", font=("Arial", 10, "bold"), fg="#334155").pack(
    side=tk.LEFT, padx=15, pady=10)
rows_entry = ttk.Entry(filter_frame, width=8)
rows_entry.pack(side=tk.LEFT, padx=5, pady=10)
rows_entry.insert(0, "30")

ttk.Button(filter_frame, text="Применить", command=refresh_chart).pack(side=tk.LEFT, padx=10, pady=10)

# --- Панель Кнопок Управления типами графиков ---
btn_frame = tk.Frame(root, bg="#f5f6f8")
btn_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=2)

ttk.Button(btn_frame, text="Линейный", command=plot_line).pack(side=tk.LEFT, padx=4, pady=5)
ttk.Button(btn_frame, text="Столбчатый", command=plot_bar).pack(side=tk.LEFT, padx=4, pady=5)
ttk.Button(btn_frame, text="Точечный", command=plot_scatter).pack(side=tk.LEFT, padx=4, pady=5)
ttk.Button(btn_frame, text="Тепловая карта", command=plot_heatmap).pack(side=tk.LEFT, padx=4, pady=5)

ttk.Button(btn_frame, text="Сброс", command=reset_filters).pack(side=tk.RIGHT, padx=4, pady=5)
ttk.Button(btn_frame, text="Экспорт", command=export_plot).pack(side=tk.RIGHT, padx=4, pady=5)
ttk.Button(btn_frame, text="Обновить", command=refresh_chart).pack(side=tk.RIGHT, padx=4, pady=5)

# --- Холст отображения Matplotlib и его Панель инструментов ---
plot_frame = tk.Frame(root, bg="white", relief=tk.SUNKEN, bd=1)
plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

fig = plt.figure(figsize=(10, 5.5), dpi=100)
canvas = FigureCanvasTkAgg(fig, master=plot_frame)

toolbar = NavigationToolbar2Tk(canvas, plot_frame)
toolbar.update()
toolbar.pack(side=tk.TOP, fill=tk.X)

canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, side=tk.TOP)

status_label = tk.Label(root, text="Интерфейс инициализирован...", anchor="w", bg="#e2e8f0", fg="#334155", padx=10,
                        font=("Arial", 9))
status_label.pack(fill=tk.X, side=tk.BOTTOM)

metric_filter['values'] = list(RU_TO_EN_METRICS.keys())
metric_filter.current(2)

root.after(100, load_initial_data)
root.mainloop()