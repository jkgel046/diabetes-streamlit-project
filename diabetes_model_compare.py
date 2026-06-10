import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt


# =========================
# 1. 讀取資料集
# =========================

# 請先從 Kaggle 下載 diabetes.csv
# 並放在與此 Python 檔案相同的資料夾
df = pd.read_csv("pima_diabetes_data.csv")

print("資料前 5 筆：")
print(df.head())

print("\n資料基本資訊：")
print(df.info())

print("\n資料形狀：")
print(df.shape)

print("\nOutcome 分布：")
print(df["Outcome"].value_counts())


# =========================
# 2. 資料前處理
# =========================

# 這些欄位理論上不應該是 0
zero_invalid_cols = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

# 將不合理的 0 改成 NaN
df[zero_invalid_cols] = df[zero_invalid_cols].replace(0, np.nan)

print("\n轉換後缺失值數量：")
print(df.isnull().sum())

# 使用中位數補缺失值
for col in zero_invalid_cols:
    df[col] = df[col].fillna(df[col].median())

print("\n補值後缺失值數量：")
print(df.isnull().sum())


# =========================
# 3. 切分 X 和 y
# =========================

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

feature_names = X.columns


# =========================
# 4. 切分訓練集與測試集
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n訓練集大小：", X_train.shape)
print("測試集大小：", X_test.shape)


# =========================
# 5. 建立 Decision Tree 模型
# =========================

dt_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    random_state=42
)

dt_model.fit(X_train, y_train)


# =========================
# 6. 建立 Random Forest 模型
# =========================

rf_model = RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    max_depth=4,
    random_state=42
)

rf_model.fit(X_train, y_train)

joblib.dump(rf_model, "diabetes_rf_model.pkl")
print("\nRandom Forest 模型已儲存為 diabetes_rf_model.pkl")

# =========================
# 7. 模型預測
# =========================

dt_pred = dt_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

dt_prob = dt_model.predict_proba(X_test)[:, 1]
rf_prob = rf_model.predict_proba(X_test)[:, 1]


# =========================
# 8. 評估函式
# =========================

def evaluate_model(model_name, y_true, y_pred, y_prob):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "AUC": auc
    }


dt_result = evaluate_model(
    "Decision Tree",
    y_test,
    dt_pred,
    dt_prob
)

rf_result = evaluate_model(
    "Random Forest",
    y_test,
    rf_pred,
    rf_prob
)

results = pd.DataFrame([dt_result, rf_result])

print("\n模型比較結果：")
print(results)


# =========================
# 9. 混淆矩陣
# =========================

print("\nDecision Tree 混淆矩陣：")
print(confusion_matrix(y_test, dt_pred))

print("\nRandom Forest 混淆矩陣：")
print(confusion_matrix(y_test, rf_pred))

print("\nDecision Tree 分類報告：")
print(classification_report(y_test, dt_pred))

print("\nRandom Forest 分類報告：")
print(classification_report(y_test, rf_pred))


# =========================
# 10. 儲存模型比較結果
# =========================

results.to_csv("model_comparison_results.csv", index=False, encoding="utf-8-sig")
print("\n模型比較結果已儲存為 model_comparison_results.csv")


# =========================
# 11. Feature Importance
# =========================

rf_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nRandom Forest 特徵重要性：")
print(rf_importance)

rf_importance.to_csv("feature_importance.csv", index=False, encoding="utf-8-sig")
print("\n特徵重要性已儲存為 feature_importance.csv")


# =========================
# 12. 畫出模型比較長條圖
# =========================

plt.figure(figsize=(10, 6))

metrics = ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]
x = np.arange(len(metrics))
width = 0.35

dt_values = results.loc[results["Model"] == "Decision Tree", metrics].values.flatten()
rf_values = results.loc[results["Model"] == "Random Forest", metrics].values.flatten()

plt.bar(x - width / 2, dt_values, width, label="Decision Tree")
plt.bar(x + width / 2, rf_values, width, label="Random Forest")

plt.xticks(x, metrics)
plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Decision Tree vs Random Forest")
plt.legend()
plt.tight_layout()
plt.savefig("model_comparison_chart.png", dpi=300)
plt.show()


# =========================
# 13. 畫出 Random Forest 特徵重要性
# =========================

plt.figure(figsize=(10, 6))
plt.barh(rf_importance["Feature"], rf_importance["Importance"])
plt.gca().invert_yaxis()
plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance_chart.png", dpi=300)
plt.show()


# =========================
# 14. 畫出 Decision Tree
# =========================

plt.figure(figsize=(20, 10))
plot_tree(
    dt_model,
    feature_names=feature_names,
    class_names=["No Diabetes", "Diabetes"],
    filled=True,
    rounded=True
)
plt.title("Decision Tree Visualization")
plt.tight_layout()
plt.savefig("decision_tree_visualization.png", dpi=300)
plt.show()