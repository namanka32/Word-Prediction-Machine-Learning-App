import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model('lstm_word_prediction.keras')

with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

def predict_next_word(model, tokenizer, text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    # print(token_list)
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len-1):]  # Ensure the sequence length matches max_sequence_len-1
    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
    # print(token_list)
    predicted = model.predict(token_list, verbose=0)
    # print(predicted)
    predicted_word_index = np.argmax(predicted, axis=1)
    # print(predicted_word_index)
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None

max_sequence_len = model.input_shape[1] + 1
st.title("Next Word Prediction with LSTM")
input_text = st.text_input("Enter the sequence of words", "Love is the")
if st.button("Predict next word"):
    next_word=predict_next_word(model,tokenizer,input_text,max_sequence_len)
    st.write(f"Next word: {next_word}")