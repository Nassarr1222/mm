# app.py
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# ===========================
# إعداد FastAPI
# ===========================
app = FastAPI(
    title="Employee of the Month Predictor",
    description="Upload an Excel file with EmployeeID, PerformanceScore, ProjectsCompleted, Attendance"
)

# السماح بالـ CORS لأي origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # أثناء الإنتاج، ضع الدومين فقط
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===========================
# تجهيز موديل تجريبي
# ===========================
df_train = pd.DataFrame({
    'EmployeeID': [101, 102, 103, 104, 105, 106],
    'PerformanceScore': [90, 85, 95, 80, 88, 92],
    'ProjectsCompleted': [5, 6, 7, 4, 6, 5],
    'Attendance': [98, 92, 95, 90, 97, 96],
    'EmployeeOfTheMonth': [0, 0, 1, 0, 0, 0]
})

X_train = df_train[['PerformanceScore', 'ProjectsCompleted', 'Attendance']]
y_train = df_train['EmployeeOfTheMonth']

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = LogisticRegression(class_weight='balanced')
model.fit(X_train_scaled, y_train)

# ===========================
# Endpoint للتنبؤ
# ===========================
@app.post("/predict")
async def predict_employee(file: UploadFile = File(...)):
    # قراءة ملف Excel المرفوع
    df_new = pd.read_excel(file.file)
    
    # تحجيم البيانات الجديدة
    X_new_scaled = scaler.transform(df_new[['PerformanceScore', 'ProjectsCompleted', 'Attendance']])
    
    # التنبؤ بالاحتمالات
    probs = model.predict_proba(X_new_scaled)[:, 1]
    df_new['ProbabilityOfBeingBest'] = probs
    
    # أفضل موظف
    best_employee = df_new.loc[df_new['ProbabilityOfBeingBest'].idxmax()]
    
    # تحويل النتائج لـ JSON
    return {
        "predictions": df_new.to_dict(orient="records"),
        "best_employee": best_employee.to_dict()
    }

# ===========================
# لتشغيل محلي (اختياري)
# ===========================
# python -m uvicorn app:app --reload --host 0.0.0.0 --port 8000
