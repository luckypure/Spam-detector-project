import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import streamlit as st
import pickle

tfidf = pickle.load(open('vectorizer.pkl','rb'))
model = pickle.load(open('model.pkl','rb'))

st.title("Email/SMS Spam Classifiar")
input_sms = st.text_area("Enter the message")

if st.button('predict'):
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))

    def transform_text(text):
        
        # lowercase
        text = text.lower()

        # tokenize
        text = nltk.word_tokenize(text)

        # keep only alphanumeric
        y = [i for i in text if i.isalnum()]

        # remove stopwords & punctuation
        y = [i for i in y if i not in stop_words and i not in string.punctuation]

        # stemming
        y = [ps.stem(i) for i in y]

        return " ".join(y)


    # 1. preprocess
    transformed_sms = transform_text(input_sms)
    # 2. vectorize
    vector_input = tfidf.transform([transformed_sms])
    # 3. predict
    result = model.predict(vector_input)[0]
    # 4. display
    if(result == 1):
        st.header("Spam")
    else:
        st.header("Not Spam")