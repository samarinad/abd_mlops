import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediction dashboard", layout="wide")
st.title("Анализ предсказаний модели")

@st.cache_data
def load_csv(uploaded_file):
    df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    return df

uploaded_new = st.sidebar.file_uploader("Новая выборка (CSV)", type="csv", key="new")
uploaded_base = st.sidebar.file_uploader("Базовая выборка (CSV, опционально)", type="csv", key="base")

if uploaded_new is None:
    st.info("Загрузите CSV с колонкой `prediction` в боковой панели.")
    st.stop()

df_new = load_csv(uploaded_new)
if "prediction" not in df_new.columns:
    st.error(f"В CSV нет колонки `prediction`. Найдены: {list(df_new.columns)}")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Объектов", len(df_new))
col2.metric("Средняя цена", f"{df_new['prediction'].mean():,.0f}")
col3.metric("Медиана", f"{df_new['prediction'].median():,.0f}")
col4.metric("Мин / Макс", f"{df_new['prediction'].min():,.0f} / {df_new['prediction'].max():,.0f}")

# распределение предсказаний
st.subheader("Распределение предсказаний — новая выборка")
counts, edges = np.histogram(df_new["prediction"], bins=20)
hist_df = pd.DataFrame({"bin": [f"{edges[i]:.0f}–{edges[i+1]:.0f}" for i in range(len(counts))],
                        "count": counts})
st.bar_chart(hist_df.set_index("bin")["count"])

# сравнение старой и новой
if uploaded_base is not None:
    df_base = load_csv(uploaded_base)
    if "prediction" not in df_base.columns:
        st.error(f"В base CSV нет колонки `prediction`. Найдены: {list(df_base.columns)}")
    else:
        st.subheader("Сравнение распределений: базовая vs новая")

        all_pred = pd.concat([df_base["prediction"], df_new["prediction"]])
        bins = np.linspace(all_pred.min(), all_pred.max(), 21)

        base_counts, _ = np.histogram(df_base["prediction"], bins=bins)
        new_counts, _ = np.histogram(df_new["prediction"], bins=bins)
        bin_labels = [f"{bins[i]:.0f}–{bins[i+1]:.0f}" for i in range(len(bins)-1)]

        compare_df = pd.DataFrame({
            "base": base_counts,
            "new": new_counts,
        }, index=bin_labels)

        st.bar_chart(compare_df)

        # статистика
        st.caption("Статистики по выборкам")
        stats = pd.DataFrame({
            "base": [len(df_base), df_base["prediction"].mean(), df_base["prediction"].median()],
            "new": [len(df_new), df_new["prediction"].mean(), df_new["prediction"].median()],
        }, index=["Объектов", "Средняя цена", "Медиана"])
        st.dataframe(stats)

st.subheader("Вид данных")
st.dataframe(df_new.head(10))
