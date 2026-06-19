import pandas as pd
import pickle
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix
)

from preprocessing import preprocess


def train_and_save():

    print("Membaca dataset...")

    df = pd.read_csv(
        'tweets-data/data_1.csv',
        quotechar='"'
    )

    # Validasi kolom
    required_columns = ['Text', 'Sentiment']

    for col in required_columns:
        if col not in df.columns:
            raise Exception(
                f"Kolom '{col}' tidak ditemukan pada dataset"
            )

    # Hapus data kosong
    df = df.dropna(subset=['Text', 'Sentiment'])

    print("Preprocessing data...")

    df['text_clean'] = df['Text'].astype(str).apply(preprocess)

    print("TF-IDF Vectorization...")

    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2
    )

    X = vectorizer.fit_transform(df['text_clean'])
    y = df['Sentiment']

    print("Split Data...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Training Naive Bayes...")

    nb = MultinomialNB()
    nb.fit(X_train, y_train)

    nb_pred = nb.predict(X_test)

    print("Training SVM...")

    svm = SVC(
        kernel='linear',
        probability=True
    )

    svm.fit(X_train, y_train)

    svm_pred = svm.predict(X_test)

    hasil = {
        'nb_accuracy': round(
            accuracy_score(y_test, nb_pred), 4
        ),

        'svm_accuracy': round(
            accuracy_score(y_test, svm_pred), 4
        ),

        'nb_report': classification_report(
            y_test,
            nb_pred,
            output_dict=True
        ),

        'svm_report': classification_report(
            y_test,
            svm_pred,
            output_dict=True
        ),

        'nb_cm': confusion_matrix(
            y_test,
            nb_pred
        ).tolist(),

        'svm_cm': confusion_matrix(
            y_test,
            svm_pred
        ).tolist(),

        'labels': sorted(
            y.unique().tolist()
        )
    }

    os.makedirs('model', exist_ok=True)

    pickle.dump(
        nb,
        open('model/nb_model.pkl', 'wb')
    )

    pickle.dump(
        svm,
        open('model/svm_model.pkl', 'wb')
    )

    pickle.dump(
        vectorizer,
        open('model/vectorizer.pkl', 'wb')
    )

    pickle.dump(
        hasil,
        open('model/hasil_evaluasi.pkl', 'wb')
    )

    print("=" * 50)
    print("Training selesai")
    print(f"NB Accuracy  : {hasil['nb_accuracy']}")
    print(f"SVM Accuracy : {hasil['svm_accuracy']}")
    print("=" * 50)

    return hasil


if __name__ == '__main__':
    train_and_save()