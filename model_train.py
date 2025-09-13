# model_train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from joblib import dump
import mysql.connector
from db_config import get_conn

# --- خيار 1: لو عندك CSV (مثال)
# df = pd.read_csv('patients_history.csv')

# --- خيار 2: تحميل من DB
def load_from_db():
    conn = get_conn()
    df = pd.read_sql("SELECT age, sex, weight_kg, height_cm, bmi, fasting_glucose, hba1c, systolic_bp, diastolic_bp, smoker, exercise_freq, risk_label FROM patients WHERE risk_label IS NOT NULL", con=conn)
    conn.close()
    return df

def preprocess(df):
    # تبسيط تحويل القيم النصية إلى رقمية
    df = df.copy()
    df['sex'] = df['sex'].map({'M':0,'F':1,'Other':2}).fillna(0)
    df['smoker'] = df['smoker'].astype(int).fillna(0)
    # إذا كانت exercise_freq نصية: تحويل بسيط
    df['exercise_freq_num'] = df['exercise_freq'].map({'none':0,'rare':1,'weekly':2,'daily':3}).fillna(1)
    # الفئة الهدف: نفترض risk_label ∈ {'low','medium','high'}
    label_map = {'low':0,'medium':1,'high':2}
    df = df.dropna(subset=['risk_label'])
    y = df['risk_label'].map(label_map)
    X = df[['age','sex','weight_kg','height_cm','bmi','fasting_glucose','hba1c','systolic_bp','diastolic_bp','smoker','exercise_freq_num']].fillna(0)
    return X, y

def train_and_save():
    df = load_from_db()
    if df.shape[0] < 20:
        print("لا توجد بيانات كافية في DB لتدريب نموذج. أضف بيانات أو استخدم CSV.")
        return
    X, y = preprocess(df)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(Xs, y, test_size=0.2, random_state=42, stratify=y)
    model = LogisticRegression(max_iter=1000, multi_class='multinomial')
    model.fit(X_train, y_train)
    print("score:", model.score(X_test, y_test))
    dump({'model': model, 'scaler': scaler}, 'saved_model.joblib')
    print("Model saved to saved_model.joblib")

if __name__ == '__main__':
    train_and_save()
