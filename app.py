# app.py — letakkan di ROOT folder (sentiment-skripsi/app.py)

import os
import pickle
import pandas as pd
from flask import Flask, render_template, request, jsonify
from preprocessing import preprocess

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs('uploads', exist_ok=True)

# Load model yang sudah dilatih
nb_model    = pickle.load(open('model/nb_model.pkl', 'rb'))
svm_model   = pickle.load(open('model/svm_model.pkl', 'rb'))
vectorizer  = pickle.load(open('model/vectorizer.pkl', 'rb'))
eval_hasil  = pickle.load(open('model/hasil_evaluasi.pkl', 'rb'))

# State sesi sementara
current_data   = None
current_metode = 'keduanya'   # 'nb' | 'svm' | 'keduanya'


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/upload', methods=['POST'])
def upload():
    global current_data, current_metode

    file   = request.files['file']
    metode = request.form.get('metode', 'keduanya')   # ← terima pilihan metode
    current_metode = metode

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    df = pd.read_csv(filepath)
    df['text_clean'] = df['text'].apply(preprocess)
    X = vectorizer.transform(df['text_clean'])

    # Jalankan hanya model yang dipilih
    if metode in ('nb', 'keduanya'):
        df['prediksi_nb'] = nb_model.predict(X)
    if metode in ('svm', 'keduanya'):
        df['prediksi_svm'] = svm_model.predict(X)

    current_data = df
    return jsonify({'status': 'sukses', 'total': len(df), 'metode': metode})


@app.route('/api/stats')
def stats():
    if current_data is None:
        return jsonify({'error': 'Belum ada data'})

    result = {
        'total': len(current_data),
        'metode': current_metode,
        'nb_accuracy':  eval_hasil.get('nb_accuracy'),
        'svm_accuracy': eval_hasil.get('svm_accuracy'),
    }

    # Sertakan distribusi hanya untuk model yang dijalankan
    if 'prediksi_nb' in current_data.columns:
        result['nb'] = current_data['prediksi_nb'].value_counts().to_dict()
    if 'prediksi_svm' in current_data.columns:
        result['svm'] = current_data['prediksi_svm'].value_counts().to_dict()

    return jsonify(result)


@app.route('/api/evaluasi')
def evaluasi():
    # Sertakan metode agar frontend tahu panel mana yang perlu ditampilkan
    data = dict(eval_hasil)
    data['metode'] = current_metode

    # Hapus data model yang tidak dipakai agar frontend tidak render chart kosong
    if current_metode == 'nb':
        data.pop('svm_cm', None)
        data.pop('svm_report', None)
        data.pop('svm_accuracy', None)
    elif current_metode == 'svm':
        data.pop('nb_cm', None)
        data.pop('nb_report', None)
        data.pop('nb_accuracy', None)

    return jsonify(data)


@app.route('/api/predict-teks', methods=['POST'])
def predict_teks():
    teks   = request.json.get('teks', '')
    metode = request.json.get('metode', 'keduanya')

    bersih = preprocess(teks)
    vec    = vectorizer.transform([bersih])

    result = {
        'teks_asli':  teks,
        'teks_bersih': bersih,
    }

    if metode in ('nb', 'keduanya'):
        result['naive_bayes'] = nb_model.predict(vec)[0]
    if metode in ('svm', 'keduanya'):
        result['svm'] = svm_model.predict(vec)[0]

    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=True)