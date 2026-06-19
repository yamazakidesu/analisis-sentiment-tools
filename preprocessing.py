import re
import nltk
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

try:
    stopwords.words('indonesian')
except LookupError:
    nltk.download('stopwords')

factory = StemmerFactory()
stemmer = factory.create_stemmer()

stop_words = set(stopwords.words('indonesian'))

def clean_text(text):
    text = str(text).lower()

    text = re.sub(r'https\S+', '', text)
    text = re.sub(r'www\.\S+', '', text)

    text = re.sub(r'@\w+', '', text)

    text = re.sub(r'#', '', text)

    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text

def remove_stopwords(text):
    return ' '.join(
        word for word in text.split()
        if word not in stop_words
    )

def stem_text(text):
    return stemmer.stem(text)

def preprocess(text):
    text = clean_text(text)
    text = remove_stopwords(text)
    text = stem_text(text)
    return text