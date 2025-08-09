import pandas as pd
import sklearn.neighbors as knn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
mydata = pd.read_csv("heart.csv")
x = mydata[["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","ca","thal","target"]]
y = mydata[["target"]]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.001)
print(x_train)
print(x_test)
model = knn.KNeighborsClassifier(n_neighbors=5)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("Accuracy score:",accuracy_score(y_test,y_pred))
age = int(input("Enter the age of the person:"))
sex = int(input("Enter the gender of the person:"))
cp = int(input("Enter cp:"))
trestbps = int(input("Enter trestbps:"))
chol = int(input("Enter cholstrol level:"))
fbs = int(input("Enter the fbs:"))
restecg = int(input("Enter restecg:"))
thalach = int(input("Enter thalach:"))
exang = int(input("Enter exang:"))
oldpeak = float(input("enter oldpeak:"))
oldpeak2 = int(input("Enter the 2nd value of oldpeak:"))
ca = int(input("Enter ca:"))
thal = int(input("Enter thal:"))
result = model.predict([[age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,oldpeak2,ca,thal]])
if (result == 1):
    print("The person has heart disease")
else:
    print("The person does not have a heart disease")