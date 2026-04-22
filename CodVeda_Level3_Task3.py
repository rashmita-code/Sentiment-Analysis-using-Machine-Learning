#!/usr/bin/env python
# coding: utf-8

# #  Deep Learning for Sentiment Classification (GRU Model)
# 
# ## Project Summary
# In this project, we build a **high-performance sentiment classification system** using **Recurrent Neural Networks (GRU)**.
# 
# Unlike traditional approaches, this pipeline focuses on:
# - Efficient sequence modeling  
# - Lightweight architecture  
# - Faster training with competitive accuracy  
# 
# ---
# 
# ## Goals
# - Transform raw text into machine-readable format  
# - Build a neural network from scratch  
# - Train using TensorFlow/Keras  
# - Analyze performance with advanced metrics  
# 
# ---
# 
# ## Why GRU?
# GRU (Gated Recurrent Unit):
# - Faster than LSTM  
# - Fewer parameters  
# - Performs well on text classification  
# 
# ---
# 
# ## Tech Stack
# - Python  
# - TensorFlow / Keras  
# - Pandas, NumPy  
# - Matplotlib, Seaborn  

# In[1]:


get_ipython().system('pip install tensorflow')


# In[27]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
import nltk
import seaborn as sns

from nltk.corpus import stopwords
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, GRU, Embedding, Dropout, GlobalMaxPooling1D
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

nltk.download('stopwords')


# In[28]:


df = pd.read_csv("Sentiment dataset.csv")
df.head()


# ## Initial Data Analysis
# 
# We inspect:
# - Dataset shape  
# - Class distribution  

# In[29]:


print("Shape:", df.shape)
print(df['Sentiment'].value_counts())


# ## Advanced Text Normalization

# In[30]:


from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

def preprocess(Text):
    Text = Text.lower()
    Text = re.sub(r"http\S+", "", Text)
    Text = re.sub(r"\d+", "", Text)
    Text = re.sub(r"[^a-z\s]", "", Text)
    
    words = Text.split()
    words = [w for w in words if w not in stop_words]
    
    return " ".join(words)

df['processed_Text'] = df['Text'].apply(preprocess)


# ## Tokenization Strategy

# In[31]:


tokenizer = Tokenizer(num_words=8000)
tokenizer.fit_on_texts(df['processed_Text'])

X = tokenizer.texts_to_sequences(df['processed_Text'])

max_len = max(len(seq) for seq in X)
X = pad_sequences(X, maxlen=max_len)

y = pd.factorize(df['Sentiment'])[0]


# ## Train-Test Split

# In[32]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=1
)


# ## GRU-Based Neural Network
# 
# Architecture:
# - Embedding Layer  
# - GRU Layer  
# - Global Pooling  
# - Dense Output  

# In[33]:


input_layer = Input(shape=(max_len,))

x = Embedding(input_dim=8000, output_dim=128)(input_layer)
x = GRU(128, return_sequences=True)(x)
x = GlobalMaxPooling1D()(x)
x = Dropout(0.5)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=input_layer, outputs=output)

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()


# ## Model Training

# In[34]:


history = model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.2
)


# ## Learning Curves

# In[35]:


plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Accuracy")

plt.subplot(1,2,2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Loss")

plt.show()


# ## Model Evaluation

# In[36]:


preds = model.predict(X_test)
preds = (preds > 0.5).astype(int)

print("Accuracy:", accuracy_score(y_test, preds))
print(classification_report(y_test, preds))


# ## Confusion Matrix 

# In[39]:


preds = model.predict(X_test)
preds = np.argmax(preds, axis=1)

# y_test is already labels → use directly
cm = confusion_matrix(y_test, preds)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# ## Final Insights
# 
# - GRU model provided efficient training  
# - Achieved strong classification performance  
# - Reduced computational complexity vs LSTM  
# 
# ---
# 
# ## Extensions
# - Add Attention Layer  
# - Use Pretrained Embeddings  
# - Try BERT for state-of-the-art results  
# 
# ---
# 
# ## Key Highlight
# This project demonstrates a **modern, efficient deep learning pipeline** optimized for real-world NLP tasks.

# In[ ]:




