import streamlit as st
import pandas as pd
import joblib


# =========================
# 1. 頁面設定
# =========================

st.set_page_config(
    page_title="糖尿病預測小專題",
    page_icon="🩺",
    layout="wide"
)


# =========================
# 2. 載入資料與模型
# =========================

@st.cache_data
def load_csv_files():
    model_results = pd.read_csv("model_comparison_results.csv")
    feature_importance = pd.read_csv("feature_importance.csv")
    return model_results, feature_importance


@st.cache_resource
def load_model():
    model = joblib.load("diabetes_rf_model.pkl")
    return model


model_results, feature_importance = load_csv_files()
model = load_model()


# =========================
# 3. 標題區
# =========================

st.title("糖尿病預測小專題")
st.subheader("使用 Kaggle Pima Indians Diabetes Dataset 比較 Decision Tree 與 Random Forest")

st.markdown(
    """
    本專題延續第一部分論文  
    **A Comparison between Decision Tree and Random Forest in Determining the Risk Factors Associated with Type 2 Diabetes**  
    的研究方向，改用 Kaggle 上的 **Pima Indians Diabetes Dataset** 進行實作。

    本研究建立 **Decision Tree** 與 **Random Forest** 兩種模型，
    並比較 Accuracy、Precision、Recall、F1-score 和 AUC 等指標。
    """
)

st.divider()


# =========================
# 4. 側邊欄
# =========================

st.sidebar.title("功能選單")

page = st.sidebar.radio(
    "請選擇要查看的內容",
    [
        "專題介紹",
        "資料集與前處理",
        "模型比較結果",
        "特徵重要性",
        "Decision Tree 視覺化",
        "互動式預測"
    ]
)


# =========================
# 5. 專題介紹
# =========================

if page == "專題介紹":
    st.header("一、專題介紹")

    st.write(
        """
        本專題主要目標是參考論文的方法，自己使用 Kaggle 糖尿病資料集，
        建立 Decision Tree 與 Random Forest 模型，並比較兩者在糖尿病預測上的表現。
        """
    )

    st.info(
        """
        第一部分是論文介紹，第二部分是自己實作模型比較，
        第三部分則是將模型結果做成互動式網頁。
        """
    )

    st.markdown(
        """
        ### 本專題流程

        1. 下載 Kaggle Pima Indians Diabetes Dataset  
        2. 進行資料前處理  
        3. 建立 Decision Tree 模型  
        4. 建立 Random Forest 模型  
        5. 比較模型表現  
        6. 分析特徵重要性  
        7. 建立互動式預測網頁  
        """
    )


# =========================
# 6. 資料集與前處理
# =========================

elif page == "資料集與前處理":
    st.header("二、資料集與資料前處理")

    st.markdown(
        """
        本專題使用 **Pima Indians Diabetes Dataset**。

        資料集共有：

        - 768 筆資料
        - 8 個特徵欄位
        - 1 個目標欄位 Outcome
        """
    )

    st.subheader("資料欄位說明")

    col_data = {
        "欄位": [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
            "Outcome"
        ],
        "中文意思": [
            "懷孕次數",
            "葡萄糖濃度",
            "血壓",
            "皮膚厚度",
            "胰島素",
            "身體質量指數",
            "糖尿病家族遺傳函數",
            "年齡",
            "是否糖尿病"
        ],
        "說明": [
            "曾經懷孕的次數",
            "血糖相關指標",
            "舒張壓",
            "三頭肌皮脂厚度",
            "血清胰島素",
            "體重與身高比例",
            "與家族病史相關的指標",
            "病人年齡",
            "0 = 未罹患糖尿病，1 = 罹患糖尿病"
        ]
    }

    st.dataframe(pd.DataFrame(col_data), use_container_width=True)

    st.subheader("資料前處理方法")

    st.markdown(
        """
        在 Pima Indians Diabetes Dataset 中，部分欄位出現 0 值，
        但這些欄位在醫學上通常不應該為 0，例如：

        - Glucose
        - BloodPressure
        - SkinThickness
        - Insulin
        - BMI

        因此本專題將這些不合理的 0 值視為缺失值，
        再使用各欄位的 **中位數 median** 進行補值。
        """
    )

    st.success(
        "由於 Decision Tree 和 Random Forest 都屬於樹狀模型，對特徵尺度較不敏感，因此本專題沒有額外進行標準化。"
    )


# =========================
# 7. 模型比較結果
# =========================

elif page == "模型比較結果":
    st.header("三、模型比較結果")

    st.write(
        """
        本專題比較 Decision Tree 和 Random Forest 在 Accuracy、Precision、Recall、F1-score 與 AUC 上的表現。
        """
    )

    st.subheader("模型比較表")

    st.dataframe(model_results, use_container_width=True)

    st.subheader("模型比較圖")

    st.image("model_comparison_chart.png", caption="Decision Tree vs Random Forest 模型比較", use_container_width=True)

    st.markdown(
        """
        從目前實驗結果可以觀察到：

        - Decision Tree 在 Accuracy、Precision、Recall 和 F1-score 上表現較佳。
        - Random Forest 在 AUC 上略高。
        - 代表 Random Forest 的整體區分能力稍好，但在這次測試資料中，Decision Tree 的分類結果較平均。
        """
    )

    st.warning(
        "因此本專題不能直接說 Random Forest 全面優於 Decision Tree，而是要依照不同指標進行比較。"
    )


# =========================
# 8. 特徵重要性
# =========================

elif page == "特徵重要性":
    st.header("四、Random Forest 特徵重要性")

    st.write(
        """
        Random Forest 可以計算每個特徵對模型預測的重要程度。
        特徵重要性越高，代表該特徵在模型判斷中影響越大。
        """
    )

    st.subheader("特徵重要性表")

    st.dataframe(feature_importance, use_container_width=True)

    st.subheader("特徵重要性圖")

    st.image("feature_importance_chart.png", caption="Random Forest Feature Importance", use_container_width=True)

    st.markdown(
        """
        從結果可以看出，**Glucose** 是最重要的特徵，其次為 **BMI、Age、Insulin** 等。
        這表示血糖、BMI 和年齡對糖尿病預測具有較高影響。
        """
    )


# =========================
# 9. Decision Tree 視覺化
# =========================

elif page == "Decision Tree 視覺化":
    st.header("五、Decision Tree 視覺化")

    st.write(
        """
        Decision Tree 可以被畫成樹狀結構，方便觀察模型如何根據不同條件進行分類。
        """
    )

    st.image(
        "decision_tree_visualization.png",
        caption="Decision Tree Visualization",
        use_container_width=True
    )

    st.markdown(
        """
        從決策樹圖可以看到，模型第一個切分條件是 **Glucose <= 154.5**，
        代表血糖是模型很重要的判斷依據。
        """
    )


# =========================
# 10. 互動式預測
# =========================

elif page == "互動式預測":
    st.header("六、互動式糖尿病風險預測")

    st.write(
        """
        請輸入以下資料，系統會使用訓練好的 Random Forest 模型進行預測。
        """
    )

    st.warning("提醒：本系統只是課堂專題展示，不能取代醫師診斷。")

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies 懷孕次數", min_value=0.0, value=1.0, step=1.0)
        glucose = st.number_input("Glucose 葡萄糖濃度", min_value=0.0, value=120.0, step=1.0)
        blood_pressure = st.number_input("BloodPressure 血壓", min_value=0.0, value=70.0, step=1.0)
        skin_thickness = st.number_input("SkinThickness 皮膚厚度", min_value=0.0, value=20.0, step=1.0)

    with col2:
        insulin = st.number_input("Insulin 胰島素", min_value=0.0, value=80.0, step=1.0)
        bmi = st.number_input("BMI 身體質量指數", min_value=0.0, value=25.0, step=0.1)
        diabetes_pedigree = st.number_input(
            "DiabetesPedigreeFunction 糖尿病家族遺傳函數",
            min_value=0.0,
            value=0.5,
            step=0.01
        )
        age = st.number_input("Age 年齡", min_value=0.0, value=30.0, step=1.0)

    if st.button("開始預測"):
        input_data = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": diabetes_pedigree,
            "Age": age
        }])

        median_values = {
            "Glucose": 117,
            "BloodPressure": 72,
            "SkinThickness": 29,
            "Insulin": 125,
            "BMI": 32.3
        }

        replaced_cols = []

        for col, median in median_values.items():
            if input_data.loc[0, col] == 0:
                input_data.loc[0, col] = median
                replaced_cols.append(col)

        if replaced_cols:
            st.info(f"系統已將不合理的 0 值欄位自動補值：{', '.join(replaced_cols)}")

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("預測結果")

        if prediction == 1:
            st.error("模型預測結果：可能有糖尿病風險")
        else:
            st.success("模型預測結果：目前模型判斷風險較低")

        st.write(f"模型預測糖尿病機率：**{probability * 100:.2f}%**")

        st.caption("提醒：此結果僅供模型展示與學習使用，不能作為醫療診斷依據。")