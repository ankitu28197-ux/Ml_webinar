import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder,StandardScaler,MinMaxScaler
from sklearn.metrics import mean_absolute_error ,r2_score

rides = pd.read_csv("rides.csv")
rides["mode"]=rides["mode"].map({"shared":0,"reserved":1}) # shared = 0 ,reserved =1

rides["is_tourist"] = rides["is_tourist"].map({"yes":1,"no":0})

X = rides.drop(columns="fare_rs")
y = rides["fare_rs"]

#80% training data , 20% testing data
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

# print("train :", len(X_train))

num = ["distance_m","people","bags"]
cat = ["vehicle","time_of_day"]
binary =["mode","is_tourist"]

# onehotencoding:-
enc = OneHotEncoder(drop="first" , sparse_output=False)
# print(X_train[cat].head())
cat_train =enc.fit_transform(X_train[cat])
cat_test= enc.transform(X_test[cat])
# print(cat_train)
# print(len(cat_train))
# print(enc.categories_)
# print(enc.get_feature_names_out())

#Scaling:-

# mm = MinMaxScaler()
# print(mm.fit_transform(X_train["distance_m"]))

scaler = StandardScaler()
num_train = scaler.fit_transform(X_train[num])
num_test = scaler.transform(X_test[num])

# glue it back together :-

def glue (num_part,cat_part,X_part):
  return pd.concat([
    pd.DataFrame(num_part,columns=num),
    pd.DataFrame(cat_part,columns=enc.get_feature_names_out()),
    X_part[binary].reset_index(drop =True)],axis=1
  )

train_ready = glue(num_train,cat_train,X_train)
test_ready = glue(num_test,cat_test,X_test)

# Train and test

model = LinearRegression()
model.fit(train_ready,y_train)

pred = model.predict(test_ready)

print("MAE :", round(mean_absolute_error(y_test,pred),2))
print("R2 :", round(r2_score(y_test,pred),3))