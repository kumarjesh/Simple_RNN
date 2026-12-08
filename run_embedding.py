from tensorflow.keras.preprocessing.text import one_hot
from tensorflow.keras.layers import Embedding
from tensorflow.keras.utils import pad_sequences
from tensorflow.keras.models import Sequential
import numpy as np

sent=['the glass of milk',
     'the glass of juice',
     'the cup of tea',
    'I am a good boy',
     'I am a good developer',
     'understand the meaning of words',
     'your videos are good']

print("Sentences:", sent)

voc_size=10000

one_hot_repr=[one_hot(words,voc_size) for words in sent]
print("\nOne Hot Representation:", one_hot_repr)

sent_length=8
embedded_docs=pad_sequences(one_hot_repr,padding='pre',maxlen=sent_length)
print("\nEmbedded Docs:\n", embedded_docs)

dim=10
model=Sequential()
model.add(Embedding(voc_size,dim,input_length=sent_length))
model.compile('adam','mse')
model.summary()

predictions = model.predict(embedded_docs)
print("\nPredictions:\n", predictions)

print("\nFirst embedded doc:\n", embedded_docs[0])

single_prediction = model.predict(embedded_docs[0].reshape(1, -1))
print("\nPrediction for first doc:\n", single_prediction)
