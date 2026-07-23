import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn import preprocessing
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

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

#logistic regression


x = DF[["Pclass","Sex","Age","Fare","Embarked"]]
y = DF[["Survived"]]

xtrain, xtest, ytrain, ytest = train_test_split(x,y,test_size = 0.2, random_state = 13)

LR_model = LogisticRegression()
LR_model.fit(xtrain,ytrain)

ypred = LR_model.predict(xtest)
matrix = confusion_matrix(ytest,ypred)
sns.heatmap(matrix,annot = True)

plt.title("confusion matrix")
plt.xlabel("predicted")
plt.ylabel("actual")
plt.show()

print(classification_report(ytest,ypred))

# plt.scatter(new_data[:,0],new_data[:,1],c = DF["target"])
# plt.show()