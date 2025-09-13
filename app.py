# app.py
import os
import json
from flask import Flask, render_template, request, redirect, url_for, send_file
from db_config import get_conn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from joblib import load
from fpdf import FPDF
from datetime import datetime

# ensure images folder exists
os.makedirs('static/images', exist_ok=True)

app = Flask(__name__)

MODEL_PATH = 'saved_model.joblib'
model_bundle = None
if os.path.exists(MODEL_PATH):
    bundle = load(MODEL_PATH)
    model_bundle = bundle
else:
    model_bundle = None  # سنتعامل مع الحالة لاحقًا

def calc_bmi(weight, height_cm):
    if height_cm <= 0:
        return None
    h_m = height_cm / 100.0
    return round(weight / (h_m*h_m), 2)

def predict_risk(data_dict):
    if model_bundle is None:
        # نموذج بديل مبسط: قاعدة قواعدية (rule-based)
        score = 0.0
        fg = float(data_dict.get('fasting_glucose') or 0)
        hba1c = float(data_dict.get('hba1c') or 0)
        bmi = float(data_dict.get('bmi') or 0)
        if fg >= 126 or hba1c >= 6.5: score += 1.5
        if bmi >= 30: score += 1.0
        if int(data_dict.get('age') or 0) > 60: score += 0.5
        if data_dict.get('smoker') == '1': score += 0.5
        # تحويل إلى فئات
        if score >= 2.0:
            return 'high', score
        elif score >= 1.0:
            return 'medium', score
        else:
            return 'low', score
    else:
        model = model_bundle['model']
        scaler = model_bundle['scaler']
        # map fields same as train
        sex_map = {'M':0,'F':1,'Other':2}
        ex_map = {'none':0,'rare':1,'weekly':2,'daily':3}
        X = np.array([[
            float(data_dict.get('age') or 0),
            sex_map.get(data_dict.get('sex') or 'M',0),
            float(data_dict.get('weight_kg') or 0),
            float(data_dict.get('height_cm') or 0),
            float(data_dict.get('bmi') or 0),
            float(data_dict.get('fasting_glucose') or 0),
            float(data_dict.get('hba1c') or 0),
            float(data_dict.get('systolic_bp') or 0),
            float(data_dict.get('diastolic_bp') or 0),
            int(data_dict.get('smoker') or 0),
            ex_map.get(data_dict.get('exercise_freq') or 'rare',1)
        ]])
        Xs = scaler.transform(X)
        probs = model.predict_proba(Xs)[0]
        pred = model.predict(Xs)[0]
        label_map = {0:'low',1:'medium',2:'high'}
        return label_map.get(int(pred),'medium'), float(probs.max())

def save_patient_to_db(payload):
    conn = get_conn()
    cursor = conn.cursor()
    q = ("INSERT INTO patients (name,age,sex,weight_kg,height_cm,bmi,fasting_glucose,hba1c,systolic_bp,diastolic_bp,smoker,exercise_freq,meds,questionnaire_json,risk_label,risk_score) "
         "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)")
    vals = (
        payload.get('name'),
        int(payload.get('age') or 0),
        payload.get('sex'),
        float(payload.get('weight_kg') or 0),
        float(payload.get('height_cm') or 0),
        float(payload.get('bmi') or 0),
        float(payload.get('fasting_glucose') or 0),
        float(payload.get('hba1c') or 0),
        int(payload.get('systolic_bp') or 0),
        int(payload.get('diastolic_bp') or 0),
        int(payload.get('smoker') or 0),
        payload.get('exercise_freq'),
        payload.get('meds'),
        json.dumps(payload.get('questionnaire') or {}),
        payload.get('risk_label'),
        float(payload.get('risk_score') or 0)
    )
    cursor.execute(q, vals)
    conn.commit()
    cursor.close()
    conn.close()

def gen_charts(patient):
    # أربعة مخططات بسيطة: 1) BMI bar, 2) glucose bar, 3) hba1c, 4) questionnaire pie
    ts = datetime.now().strftime('%Y%m%d%H%M%S')
    images = {}

    # BMI
    plt.figure()
    plt.bar([patient['name']], [patient['bmi']])
    plt.title('BMI')
    plt.ylabel('BMI')
    bmi_path = f'static/images/bmi_{ts}.png'
    plt.savefig(bmi_path, bbox_inches='tight')
    plt.close()
    images['bmi'] = bmi_path

    # Glucose
    plt.figure()
    plt.bar(['Fasting Glucose'], [float(patient.get('fasting_glucose') or 0)])
    plt.title('Fasting Glucose (mg/dL)')
    plt.ylabel('mg/dL')
    g_path = f'static/images/glucose_{ts}.png'
    plt.savefig(g_path, bbox_inches='tight')
    plt.close()
    images['glucose'] = g_path

    # HbA1c
    plt.figure()
    plt.bar(['HbA1c'], [float(patient.get('hba1c') or 0)])
    plt.title('HbA1c (%)')
    h_path = f'static/images/hba1c_{ts}.png'
    plt.savefig(h_path, bbox_inches='tight')
    plt.close()
    images['hba1c'] = h_path

    # Questionnaire (if present)
    q = patient.get('questionnaire') or {}
    if q:
        labels = list(q.keys())
        sizes = [float(v) for v in q.values()]
        plt.figure()
        plt.pie(sizes, labels=labels, autopct='%1.1f%%')
        plt.title('Questionnaire Results')
        q_path = f'static/images/question_{ts}.png'
        plt.savefig(q_path, bbox_inches='tight')
        plt.close()
        images['question'] = q_path
    return images

def generate_pdf_report(patient, images):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0,10, "Diabetes Patient Report", ln=True)
    pdf.set_font("Arial", size=12)
    pdf.cell(0,8, f"Name: {patient['name']}", ln=True)
    pdf.cell(0,8, f"Age: {patient['age']}", ln=True)
    pdf.cell(0,8, f"Sex: {patient['sex']}", ln=True)
    pdf.cell(0,8, f"BMI: {patient['bmi']}", ln=True)
    pdf.cell(0,8, f"Fasting Glucose: {patient['fasting_glucose']} mg/dL", ln=True)
    pdf.cell(0,8, f"HbA1c: {patient['hba1c']} %", ln=True)
    pdf.cell(0,8, f"Risk: {patient.get('risk_label')} (score: {patient.get('risk_score')})", ln=True)
    pdf.ln(6)
    for k, path in images.items():
        pdf.image(path, w=150)
        pdf.ln(6)
    out_path = f"static/images/report_{datetime.now().strftime('%Y%m%d%H%M%S')}.pdf"
    pdf.output(out_path)
    return out_path

@app.route('/', methods=['GET','POST'])
def form():
    if request.method == 'POST':
        data = request.form.to_dict()
        # questionnaire inputs as q1,q2,...
        questionnaire = {}
        for key in request.form:
            if key.startswith('q_'):
                questionnaire[key] = request.form.get(key)
        data['questionnaire'] = {k:v for k,v in questionnaire.items()}
        # compute BMI
        try:
            bmi = calc_bmi(float(data.get('weight_kg') or 0), float(data.get('height_cm') or 0))
        except:
            bmi = None
        data['bmi'] = bmi or 0
        # predict
        label, score = predict_risk(data)
        data['risk_label'] = label
        data['risk_score'] = score
        # save to DB
        save_patient_to_db(data)
        # generate charts
        imgs = gen_charts(data)
        # pdf
        pdf_path = generate_pdf_report(data, imgs)
        return render_template('report.html', patient=data, images=imgs, pdf_path=pdf_path)
    return render_template('form.html')

@app.route('/download/<path:filename>')
def download_file(filename):
    return send_file(filename, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)
