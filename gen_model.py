import numpy as np
import tensorflow as tf
import re

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping

with open("shakespeare.txt", "r", encoding="utf-8") as f:
    text = f.read()

text = text.lower()
text = re.sub(r"[^a-z\s]", "", text)

tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])

total_words = len(tokenizer.word_index) + 1
print("Total words:", total_words)

token_list = tokenizer.texts_to_sequences([text])[0]

sequence_length = 10
sequences = []

for i in range(sequence_length, len(token_list)):
    sequences.append(token_list[i-sequence_length:i+1])

sequences = np.array(sequences)

X = sequences[:, :-1]
y = sequences[:, -1]   # ⚠️ INTEGER labels ONLY

model = Sequential()
model.add(Embedding(total_words, 100))
model.add(LSTM(150, return_sequences=True))
model.add(LSTM(100))
model.add(Dense(total_words, activation='softmax'))

model.compile(
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(
    X,
    y,
    epochs=5,
    batch_size=128,
    callbacks=[EarlyStopping(monitor='loss', patience=2)]
)
