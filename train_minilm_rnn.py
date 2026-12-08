import tensorflow as tf
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
import torch
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, SimpleRNN, Dense
import numpy as np

print("Loading dataset...")
dataset = load_dataset("stanfordnlp/imdb")

# Shuffle before slicing so both Positive (1) and Negative (0) classes are balanced
train_ds = dataset['train'].shuffle(seed=42).select(range(1000))
test_ds = dataset['test'].shuffle(seed=42).select(range(200))

train_texts = list(train_ds['text'])
train_labels = list(train_ds['label'])
test_texts = list(test_ds['text'])
test_labels = list(test_ds['label'])
print(f"Train samples: {len(train_labels)} (pos={sum(train_labels)}), Test samples: {len(test_labels)} (pos={sum(test_labels)})")

print("Loading tokenizer and PyTorch MiniLM model...")
tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
minilm = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
minilm.eval()

MAX_LEN = 128

def extract_embeddings(texts):
    print(f"Extracting embeddings for {len(texts)} texts...")
    embeddings_list = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        encodings = tokenizer(batch_texts, truncation=True, padding='max_length', max_length=MAX_LEN, return_tensors='pt')
        with torch.no_grad():
            outputs = minilm(**encodings)
            embeddings_list.append(outputs.last_hidden_state.cpu().numpy())
    return np.vstack(embeddings_list)

train_embeddings = extract_embeddings(train_texts)
test_embeddings = extract_embeddings(test_texts)

print("Building Keras model architecture...")
input_emb = Input(shape=(MAX_LEN, 384), name="embeddings_input")
rnn_out = SimpleRNN(32)(input_emb)
output = Dense(1, activation='sigmoid')(rnn_out)

model = Model(inputs=input_emb, outputs=output)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

print("Training model...")
model.fit(
    train_embeddings,
    np.array(train_labels),
    validation_data=(test_embeddings, np.array(test_labels)),
    epochs=8,
    batch_size=32
)

loss, acc = model.evaluate(test_embeddings, np.array(test_labels), verbose=0)
print(f"Test Loss: {loss:.4f}, Test Accuracy: {acc:.4f}")

model.save('minilm_rnn_imdb.keras')
print("Model saved to minilm_rnn_imdb.keras")
