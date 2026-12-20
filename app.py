import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


st.set_page_config(
    page_title="Airbnb Price Monitoring",
    page_icon="🏠",
    layout="wide"
)

st.title("Airbnb Price Prediction Monitoring")

st.markdown(
    "Анализ предсказаний модели и сравнение "
    "распределений двух выборок."
)


@st.cache_data
def load_data(file):
    df = pd.read_csv(file)

    if "prediction" not in df.columns:
        raise ValueError(
            "CSV должен содержать столбец prediction"
        )

    df["prediction"] = pd.to_numeric(
        df["prediction"],
        errors="coerce"
    )

    df = df[
        np.isfinite(df["prediction"])
    ].copy()

    if df.empty:
        raise ValueError(
            "В файле нет корректных предсказаний"
        )

    return df


def show_metrics(df, title):
    st.subheader(title)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Количество объектов",
        len(df)
    )

    col2.metric(
        "Среднее",
        f"{df['prediction'].mean():.2f}"
    )

    col3.metric(
        "Медиана",
        f"{df['prediction'].median():.2f}"
    )

    col4.metric(
        "Стандартное отклонение",
        f"{df['prediction'].std(ddof=0):.2f}"
    )


st.sidebar.header("Загрузка данных")

baseline_file = st.sidebar.file_uploader(
    "Базовая выборка (CSV)",
    type=["csv"],
    key="baseline"
)

current_file = st.sidebar.file_uploader(
    "Новая выборка (CSV)",
    type=["csv"],
    key="current"
)

if baseline_file is None and current_file is None:
    st.info(
        "Загрузите CSV-файл с предсказаниями "
        "через боковую панель."
    )
    st.stop()

datasets = {}

try:
    if baseline_file is not None:
        datasets["Baseline"] = load_data(baseline_file)

    if current_file is not None:
        datasets["Current"] = load_data(current_file)

except (ValueError, pd.errors.ParserError) as error:
    st.error(str(error))
    st.stop()


for name, df in datasets.items():
    show_metrics(df, name)


st.divider()

st.subheader("Описательная статистика")

statistics = pd.DataFrame({
    name: df["prediction"].describe()
    for name, df in datasets.items()
})

st.dataframe(
    statistics.round(2),
    use_container_width=True
)


st.subheader("Распределение предсказаний")

combined = pd.concat(
    [df["prediction"] for df in datasets.values()]
)

bins = np.histogram_bin_edges(
    combined,
    bins=40
)

fig, ax = plt.subplots(figsize=(10, 4))

for name, df in datasets.items():
    ax.hist(
        df["prediction"],
        bins=bins,
        density=True,
        alpha=0.55,
        label=name
    )

ax.set_xlabel("Предсказанная стоимость")
ax.set_ylabel("Плотность")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

st.pyplot(fig)
plt.close(fig)


st.subheader("Сравнение распределений: Boxplot")

fig, ax = plt.subplots(figsize=(10, 4))

ax.boxplot(
    [df["prediction"] for df in datasets.values()],
    tick_labels=list(datasets.keys()),
    patch_artist=True
)

ax.set_ylabel("Предсказанная стоимость")
ax.grid(alpha=0.2)

fig.tight_layout()

st.pyplot(fig)
plt.close(fig)


if "Baseline" in datasets and "Current" in datasets:
    st.divider()

    st.subheader("Изменение статистик")

    baseline = datasets["Baseline"]["prediction"]
    current = datasets["Current"]["prediction"]

    comparison = pd.DataFrame({
        "Baseline": {
            "Mean": baseline.mean(),
            "Median": baseline.median(),
            "Std": baseline.std(ddof=0)
        },
        "Current": {
            "Mean": current.mean(),
            "Median": current.median(),
            "Std": current.std(ddof=0)
        }
    })

    comparison["Difference"] = (
        comparison["Current"] -
        comparison["Baseline"]
    )

    comparison["Change (%)"] = (
        comparison["Difference"] /
        comparison["Baseline"].replace(0, np.nan) * 100
    )

    st.dataframe(
        comparison.round(2),
        use_container_width=True
    )

    st.caption(
        "Изменение распределения предсказаний "
        "может быть связано с изменением состава "
        "входных данных и само по себе не доказывает "
        "ухудшение качества модели."
    )


st.divider()

st.subheader("Просмотр данных")

for name, df in datasets.items():
    with st.expander(name):
        st.dataframe(
            df.head(100),
            use_container_width=True
        )
