import pickle
from pathlib import Path
from datetime import date

import numpy as np
from matplotlib.figure import Figure
import pandas as pd

import streamlit as st


st.set_page_config(
    page_title="Стоимость автомобиля",
    layout="wide"
)


@st.cache_resource
def load_model():
    model_path = Path(__file__).with_name("model.pickle")

    with open(model_path, "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda_data():
    return pd.read_csv(Path(__file__).parent / "data" / "cars_train.csv")


def show_eda():
    st.subheader("Данные об автомобилях")
    st.caption("Обучающая выборка из задания. Графики показывают связи в этих данных.")
    data = load_eda_data().copy()

    if st.checkbox("Удалить повторы по признакам, как при обучении", value=True):
        data = data.drop_duplicates(subset=data.columns.drop("selling_price"))

    fuel_filter = st.selectbox("Топливо для анализа", ["Все", "Diesel", "Petrol", "CNG", "LPG"])
    if fuel_filter != "Все":
        data = data[data["fuel"] == fuel_filter]
    log_price = st.checkbox("Логарифмическая шкала цены", value=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Автомобилей", f"{len(data):,}")
    col2.metric("Медианная цена", f"{data['selling_price'].median():,.0f}")
    col3.metric("Средняя цена", f"{data['selling_price'].mean():,.0f}")

    prices = data["selling_price"]
    left, right = st.columns(2)
    with left:
        fig = Figure(figsize=(7, 4))
        ax = fig.subplots()
        bins = np.geomspace(prices.min(), prices.max(), 35) if log_price else 35
        ax.hist(prices, bins=bins, color="#3b82f6", edgecolor="white")
        if log_price:
            ax.set_xscale("log")
        ax.set(title="Распределение цены", xlabel="Цена", ylabel="Число автомобилей")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        st.caption("Длинный правый хвост объясняет, почему средняя цена выше медианной.")

    with right:
        power = pd.to_numeric(data["max_power"].str.split().str[0], errors="coerce")
        valid = power.notna()
        fig = Figure(figsize=(7, 4))
        ax = fig.subplots()
        ax.scatter(power[valid], prices[valid], s=12, alpha=0.35, color="#3b82f6")
        if log_price:
            ax.set_yscale("log")
        ax.set(title="Мощность и цена", xlabel="Мощность, bhp", ylabel="Цена")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        st.caption("Более мощные автомобили в целом дороже, но разброс цен остаётся большим.")

    fig = Figure(figsize=(9, 4))
    ax = fig.subplots()
    labels = [x for x in ["Manual", "Automatic"] if (data["transmission"] == x).any()]
    groups = [data.loc[data["transmission"] == x, "selling_price"] for x in labels]
    ax.boxplot(groups, tick_labels=labels, showfliers=True)
    if log_price:
        ax.set_yscale("log")
    ax.set(title="Цена и тип коробки передач", xlabel="Коробка передач", ylabel="Цена")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    st.caption("Коробка показывает центральные 50% цен, линия внутри — медиану. Связь с типом коробки не доказывает причинного влияния.")

    with st.expander("Посмотреть строки выборки"):
        st.dataframe(data.head(20), hide_index=True)


def show_coefficients(pipeline):
    st.subheader("Коэффициенты сохранённой модели")
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    weights = pd.Series(pipeline.named_steps["ridge"].coef_, index=names, name="Коэффициент")
    count = st.slider("Сколько признаков показать", min_value=5, max_value=len(weights), value=15)
    selected = weights.loc[weights.abs().nlargest(count).index].sort_values()

    fig = Figure(figsize=(10, max(4, count * 0.28)))
    ax = fig.subplots()
    colors = ["#f97316" if value < 0 else "#3b82f6" for value in selected]
    ax.barh(selected.index, selected.values, color=colors)
    ax.axvline(0, color="#64748b", linewidth=1)
    ax.set(xlabel="Коэффициент после стандартизации", title="Признаки с наибольшими модулями весов")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    st.caption("Синий вес повышает прогноз, оранжевый — снижает при неизменных остальных признаках. Веса относятся к стандартизованным столбцам, включая OHE. Коррелирующие признаки затрудняют интерпретацию; это не причинные эффекты.")
    with st.expander("Все коэффициенты"):
        ordered = weights.loc[weights.abs().sort_values(ascending=False).index]
        st.dataframe(ordered.rename_axis("Признак").reset_index(), hide_index=True)


artifact = load_model()

st.title("Предсказание стоимости автомобиля")
st.write("Оценка цены по характеристикам автомобиля.")
st.caption("Учебная модель на объявлениях с годом выпуска до 2020. Цены указаны в единицах исходных данных.")

forecast_tab, eda_tab, weights_tab = st.tabs(["Прогноз", "Данные и графики", "Коэффициенты"])


with forecast_tab:
    with st.form("car_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            name = st.text_input(
                "Название автомобиля", "Maruti Swift VDI"
            )
            year = st.number_input("Год выпуска", 1983, date.today().year, 2015)
            km_driven = st.number_input(
                "Пробег, км", min_value=0, value=60000
            )
            fuel = st.selectbox(
                "Топливо", ["Diesel", "Petrol", "CNG", "LPG"]
            )

        with col2:
            engine = st.number_input(
                "Объём двигателя, см³", min_value=1, value=1248
            )
            max_power = st.number_input(
                "Мощность, bhp", min_value=0.1, value=74.0
            )
            torque = st.number_input(
                "Крутящий момент, Nm", min_value=0.1, value=190.0
            )
            max_torque_rpm = st.number_input(
                "Обороты максимального момента",
                min_value=1, value=2000
            )
            mileage = st.number_input(
                "Экономичность, км/л или км/кг",
                min_value=0.1, value=23.4
            )

        with col3:
            transmission = st.selectbox(
                "Коробка передач", ["Manual", "Automatic"]
            )
            seller_type = st.selectbox(
                "Продавец", ["Individual", "Dealer", "Trustmark Dealer"]
            )
            owner = st.selectbox("Владелец", [
                "First Owner",
                "Second Owner",
                "Third Owner",
                "Fourth & Above Owner",
                "Test Drive Car"
            ])
            seats = st.selectbox(
                "Число мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2
            )

        submitted = st.form_submit_button("Рассчитать цену")


    if submitted:
        st.session_state.pop("prediction", None)
        if not name.strip():
            st.error("Укажите название автомобиля.")
        else:
            entered_brand = name.strip().split()[0]
            encoder = artifact["pipeline"].named_steps["preprocessor"].named_transformers_["categories"]
            known_brands = {str(x).lower(): str(x) for x in encoder.categories_[0]}
            brand = known_brands.get(entered_brand.lower(), entered_brand)
            if entered_brand.lower() not in known_brands:
                st.warning("Эта марка не встречалась при обучении. Её отдельный эффект модель не знает; оценка может быть менее надёжной.")
            car = pd.DataFrame([{
                "name": brand,
                "year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "torque": torque,
                "seats": seats,
                "max_torque_rpm": max_torque_rpm
            }])

            car = car[artifact["input_columns"]]
            prediction = artifact["pipeline"].predict(car)[0]

            if not np.isfinite(prediction) or prediction < 0:
                st.error(
                    "Модель не смогла дать допустимую оценку цены. "
                    "Такой прогноз нельзя использовать как оценку стоимости."
                )
            else:
                st.session_state["prediction"] = float(prediction)

    if "prediction" in st.session_state:
        st.metric("Прогноз цены", f"{st.session_state['prediction']:,.0f}")
        st.caption("Результат последнего расчёта. После изменения характеристик нажмите кнопку ещё раз.")

with eda_tab:
    show_eda()

with weights_tab:
    show_coefficients(artifact["pipeline"])
