#!/usr/bin/env python
# coding: utf-8

# In[8]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score


# In[9]:


df=pd.read_csv("C:\\Users\\Lenovo\\ML-Skill\\Sample - Superstore.csv",encoding='latin1')


# In[10]:


df.head()


# In[11]:


df.tail()


# In[12]:


df.info()


# In[13]:


df.describe()


# In[14]:


df.columns


# In[15]:


df.shape


# In[16]:


df.isnull().sum()


# In[22]:


Quantity = df['Quantity']
Discount = df['Discount']
Sales = df['Sales']


# In[24]:


X=df[['Quantity','Discount']]
print(X.head())


# In[25]:


y=df['Sales']
print(y.head())


# In[30]:


X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)


# In[31]:


model = LinearRegression()


# In[32]:


model.fit(X_train, y_train)


# In[34]:


y_pred = model.predict(X_test)
print(y_pred)


# In[35]:


print("Slope",model.coef_[0])
print("Intercept",model.intercept_)


# In[36]:


print("Actual Sales:",y_test)
print("Predicted Sales:",y_pred)


# In[37]:


print("Mean Squared Error:",mean_squared_error(y_test,y_pred))
print("R2 Score:",r2_score(y_test,y_pred))


# In[ ]:




