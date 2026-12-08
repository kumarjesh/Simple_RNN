import streamlit as st
import tensorflow as tf
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np

st.title('IMDB Movie Review Sentiment Analysis (MiniLM + RNN)')
st.write('Enter a movie review to classify it as positive or negative.')

@st.cache_resource
def load_components():
    # Load tokenizer and PyTorch model for generating MiniLM embeddings
    tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    minilm = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    minilm.eval()
    
    # Load our custom trained Keras RNN model
    keras_model = tf.keras.models.load_model('minilm_rnn_imdb.keras')
    return tokenizer, minilm, keras_model

tokenizer, minilm, keras_model = load_components()

user_input = st.text_area('Movie Review')

if st.button('Classify'):
    if user_input.strip() == "":
        st.write('Please enter a movie review.')
    else:
        # Preprocess text and extract embeddings using PyTorch MiniLM
        MAX_LEN = 128
        encodings = tokenizer(
            [user_input], 
            truncation=True, 
            padding='max_length', 
            max_length=MAX_LEN, 
            return_tensors='pt'
        )
        
        with torch.no_grad():
            outputs = minilm(**encodings)
            embeddings = outputs.last_hidden_state.cpu().numpy()
            
        # Predict using Keras SimpleRNN
        prediction = keras_model.predict(embeddings)
        score = prediction[0][0]
        sentiment = 'Positive' if score > 0.5 else 'Negative'

        st.write(f'**Sentiment:** {sentiment}')
        st.write(f'**Prediction Score:** {score:.4f}')
