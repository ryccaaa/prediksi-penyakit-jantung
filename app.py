import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Prediksi Risiko Penyakit Jantung", page_icon="❤️", layout="centered")

@st.cache_resource
def load_model():
    try:
        return joblib.load('model_heart.joblib')
    except Exception:
        import pandas as pd
        from sklearn.model_selection import train_test_split
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler, OneHotEncoder
        from sklearn.linear_model import LogisticRegression

        kolom = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
        ]
        df = pd.read_csv('processed.cleveland.data', names=kolom, na_values='?')
        X = df.drop('target', axis=1)
        y = (df['target'] > 0).astype(int)

        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        fitur_numerik = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        fitur_kategorikal = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

        preprocessor = ColumnTransformer([
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), fitur_numerik),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore'))
            ]), fitur_kategorikal)
        ])

        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(C=1, max_iter=1000, random_state=42))
        ])
        pipeline.fit(X_train, y_train)
        return pipeline
model = load_model()

st.title("❤️ Aplikasi Prediksi Risiko Penyakit Jantung")
st.write("Masukkan data klinis pasien di bawah ini untuk memprediksi risiko penyakit jantung menggunakan model Machine Learning.")
st.divider()

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Usia (Tahun)", min_value=20, max_value=100, value=54)
    sex = st.selectbox("Jenis Kelamin", options=[1.0, 0.0], format_func=lambda x: "Laki-laki" if x == 1.0 else "Perempuan")
    cp = st.selectbox(
        "Tipe Nyeri Dada (cp)",
        options=[1.0, 2.0, 3.0, 4.0],
        format_func=lambda x: {
            1.0: "1 - Typical Angina",
            2.0: "2 - Atypical Angina",
            3.0: "3 - Non-Anginal Pain",
            4.0: "4 - Asymptomatic"
        }[x]
    )
    trestbps = st.number_input("Tekanan Darah Istirahat (mm Hg)", min_value=80, max_value=220, value=130)
    chol = st.number_input("Kolesterol Serum (mg/dl)", min_value=100, max_value=600, value=240)
    fbs = st.selectbox("Gula Darah Puasa > 120 mg/dl (fbs)", options=[0.0, 1.0], format_func=lambda x: "Ya" if x == 1.0 else "Tidak")
    restecg = st.selectbox(
        "Hasil EKG Istirahat (restecg)",
        options=[0.0, 1.0, 2.0],
        format_func=lambda x: {
            0.0: "0 - Normal",
            1.0: "1 - Kelainan Gelombang ST-T",
            2.0: "2 - Hipertrofi Ventrikel Kiri"
        }[x]
    )

with col2:
    thalach = st.number_input("Detak Jantung Maksimum (thalach)", min_value=60, max_value=220, value=150)
    exang = st.selectbox("Angina Akibat Olahraga (exang)", options=[0.0, 1.0], format_func=lambda x: "Ya" if x == 1.0 else "Tidak")
    oldpeak = st.number_input("Depresi ST / Oldpeak", min_value=0.0, max_value=7.0, value=1.0, step=0.1)
    slope = st.selectbox(
        "Kemiringan Segmen ST (slope)",
        options=[1.0, 2.0, 3.0],
        format_func=lambda x: {
            1.0: "1 - Upsloping",
            2.0: "2 - Flat",
            3.0: "3 - Downsloping"
        }[x]
    )
    ca = st.selectbox("Jumlah Pembuluh Darah Utama (ca)", options=[0.0, 1.0, 2.0, 3.0])
    thal = st.selectbox(
        "Status Thalassemia (thal)",
        options=[3.0, 6.0, 7.0],
        format_func=lambda x: {
            3.0: "3 - Normal",
            6.0: "6 - Fixed Defect",
            7.0: "7 - Reversible Defect"
        }[x]
    )

st.divider()

if st.button("🔍 Prediksi Risiko", type="primary", use_container_width=True):
    data_input = pd.DataFrame([{
        'age': float(age),
        'sex': float(sex),
        'cp': float(cp),
        'trestbps': float(trestbps),
        'chol': float(chol),
        'fbs': float(fbs),
        'restecg': float(restecg),
        'thalach': float(thalach),
        'exang': float(exang),
        'oldpeak': float(oldpeak),
        'slope': float(slope),
        'ca': float(ca),
        'thal': float(thal)
    }])

    prediksi = model.predict(data_input)[0]
    probabilitas = model.predict_proba(data_input)[0][1] * 100

    if prediksi == 1:
        st.error(f"**Hasil Prediksi: BERISIKO Penyakit Jantung** (Probabilitas: {probabilitas:.1f}%)")
    else:
        st.success(f"**Hasil Prediksi: SEHAT / Risiko Rendah** (Probabilitas Risiko: {probabilitas:.1f}%)")

    st.caption("Catatan: Aplikasi ini dibuat untuk keperluan proyek akademis Machine Learning dan bukan pengganti diagnosis medis.")
