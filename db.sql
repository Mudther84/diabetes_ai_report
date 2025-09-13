CREATE DATABASE IF NOT EXISTS diabetes_db CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci;

USE diabetes_db;

CREATE TABLE IF NOT EXISTS patients (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(150),
    age INT,
    sex ENUM('M', 'F', 'Other') DEFAULT 'M',
    weight_kg FLOAT,
    height_cm FLOAT,
    bmi FLOAT,
    fasting_glucose FLOAT,
    hba1c FLOAT,
    systolic_bp INT,
    diastolic_bp INT,
    smoker BOOLEAN,
    exercise_freq VARCHAR(50),
    meds TEXT,
    questionnaire_json JSON,
    risk_label VARCHAR(50),
    risk_score FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);