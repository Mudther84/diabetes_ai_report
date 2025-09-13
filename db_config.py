# db_config.py
import mysql.connector
from mysql.connector import Error

DB_CONFIG = {
    'host': '127.0.0.1',
    'user': 'root',
    'password': '',   # إذا عندك كلمة مرور ضعها هنا
    'database': 'diabetes_db',
    'autocommit': True
}

def get_conn():
    return mysql.connector.connect(**DB_CONFIG)
