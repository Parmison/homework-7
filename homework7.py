import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import preprocessing
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

DF = pd.read_csv("/Users/parmisazizi/Downloads/Coding Documents/ML and AI/titanic.csv")

print(DF.head())
print(DF.info())

#dropping unnecessary columns

DF.drop("Ticket",axis = 1,inplace = True)
DF.drop("Name",axis = 1,inplace = True)
DF.drop("PassengerId",axis = 1,inplace = True)
DF.drop("Cabin",axis = 1,inplace = True)
print(DF.head())

DF["Age"].fillna(DF["Age"].median(),inplace = True)
DF["Embarked"].fillna(DF["Embarked"].mode()[0],inplace = True)

#label encoding

label_encoder = preprocessing.LabelEncoder()

DF["Sex"] = label_encoder.fit_transform(DF["Sex"])
DF["Embarked"] = label_encoder.fit_transform(DF["Embarked"])

#important

scaling = MinMaxScaler()
scaling.fit(DF)
scaled_data = scaling.transform(DF)
print(scaled_data)

pca = PCA(n_components = 2)
pca.fit(scaled_data)
new_data = pca.transform(scaled_data)
print(scaled_data.shape)
print(new_data.shape)

plt.scatter(new_data[:,0],new_data[:,1],c = DF["target"])
plt.show()