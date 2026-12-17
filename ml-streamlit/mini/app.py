from pathlib import Path
import pickle

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

MODEL_PATH = Path(__file__).parent / "model_final.pkl"


@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


if not MODEL_PATH.exists():
    st.error("Нет файла model_final.pkl. Сначала сохраните модель в ноутбуке.")
    st.stop()

artifacts = load_artifacts()

model = artifacts['model']
scaler = artifacts['scaler']
ohe = artifacts['ohe']

num_features = artifacts['num_features']
cat_features = artifacts['cat_features']
feature_columns = artifacts['feature_columns']

num_medians = artifacts['num_medians']
cat_modes = artifacts['cat_modes']

st.title("Предсказание стоимости автомобиля")
st.caption("Модель линейной регрессии с обработкой числовых и категориальных признаков.")

DATA_PATH = Path(__file__).parent / "cars_train_clean.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

if DATA_PATH.exists():
    df_eda = load_data()

    st.header("Исследовательский анализ данных (EDA)")
    st.subheader("Распределение стоимости автомобилей")
    fig, ax = plt.subplots()
    ax.hist(df_eda["selling_price"], bins=30)
    ax.set_xlabel("Стоимость")
    ax.set_ylabel("Количество автомобилей")
    ax.set_title("Распределение стоимости")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Распределение числовых признаков")
    selected_feature = st.selectbox("Выберите признак", num_features)
    fig, ax = plt.subplots()
    ax.hist(df_eda[selected_feature], bins=30)
    ax.set_xlabel(selected_feature)
    ax.set_ylabel("Количество автомобилей")
    ax.set_title(f"Распределение признака {selected_feature}")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Распределение категориальных признаков")
    selected_category = st.selectbox("Выберите категориальный признак", cat_features)
    category_counts = df_eda[selected_category].value_counts()
    fig, ax = plt.subplots()
    category_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel(selected_category)
    ax.set_ylabel("Количество автомобилей")
    ax.set_title(f"Распределение {selected_category}")
    plt.xticks(rotation=30, ha="right")
    st.pyplot(fig)
    plt.close(fig)

else:
    st.warning("Файл cars_train_clean.csv не найден.")


def prepare_data(data):
    data_num = data[num_features].copy()
    data_num = data_num.fillna(num_medians)

    data_cat = data[cat_features].copy()
    data_cat = data_cat.fillna(cat_modes)

    data_num_scaled = pd.DataFrame(scaler.transform(data_num), columns=num_features, index=data.index)
    data_cat_encoded = ohe.transform(data_cat)
    result = pd.concat([data_num_scaled, data_cat_encoded],axis=1)
    result = result[feature_columns]
    return result

st.subheader("Предсказание стоимости одного автомобиля")

with st.form("car_form"):
    left, right = st.columns(2)

    with left:
        year = st.number_input("Год выпуска", min_value=1990, max_value=2026, value=2018)
        km_driven = st.number_input("Пробег (км)", min_value=0, value=50000)
        mileage = st.number_input("Расход топлива", min_value=0.0, value=18.0, step=0.1)
        engine = st.number_input("Объём двигателя (CC)", min_value=0, value=1200)
        max_power = st.number_input("Мощность (bhp)", min_value=0.0, value=80.0, step=0.1)

    with right:
        fuel = st.selectbox("Тип топлива",["Petrol", "Diesel", "CNG", "LPG"])
        seller_type = st.selectbox("Тип продавца",["Individual", "Dealer", "Trustmark Dealer"])
        transmission = st.selectbox("Коробка передач",["Manual", "Automatic"])
        owner = st.selectbox("Владелец",
            ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])
        seats = st.selectbox("Количество мест",[2, 4, 5, 6, 7, 8, 9, 10, 14])

    submitted = st.form_submit_button("Предсказать стоимость")

if submitted:
    car = pd.DataFrame([{
        "year": year,
        "km_driven": km_driven,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "seats": seats
    }])

    X_new = prepare_data(car)
    prediction = model.predict(X_new)[0]

    st.metric("Предсказанная стоимость",f"{prediction:,.0f} $")


st.subheader("Предсказание стоимости автомобилей из CSV")
uploaded_file = st.file_uploader("Загрузите CSV-файл с автомобилями",type="csv")

if uploaded_file is None:
    st.info("Загрузите CSV-файл для получения прогнозов.")
else:
    batch = pd.read_csv(uploaded_file)

    required_columns = num_features + cat_features
    missing = [column for column in required_columns if column not in batch.columns]

    if missing:
        st.error(f"В файле отсутствуют необходимые колонки: {', '.join(missing)}")
    else:
        X_new = prepare_data(batch)
        predictions = model.predict(X_new)
        batch = batch.copy()
        batch["predicted_price"] = predictions
        st.metric("Количество автомобилей",len(batch))
        st.dataframe(batch,hide_index=True)
        st.download_button("Скачать прогнозы", data=batch.to_csv(index=False).encode("utf-8"), file_name="car_predictions.csv",mime="text/csv")


st.header("Коэффициенты обученной модели")
coefficients = pd.DataFrame({"Признак": feature_columns, "Коэффициент": model.coef_})
coefficients["Важность"] = coefficients["Коэффициент"].abs()
coefficients = coefficients.sort_values("Важность", ascending=False)

st.subheader("Таблица коэффициентов")
st.dataframe(coefficients[["Признак", "Коэффициент"]], hide_index=True)
st.subheader("Влияние признаков на прогноз")
fig, ax = plt.subplots(figsize=(10, 7))
plot_data = coefficients.sort_values("Коэффициент")
ax.barh(plot_data["Признак"], plot_data["Коэффициент"])
ax.axvline(0)
ax.set_xlabel("Значение коэффициента")
ax.set_ylabel("Признак")
ax.set_title("Коэффициенты LinearRegression")

st.pyplot(fig)
plt.close(fig)