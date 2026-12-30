import pandas as pd
from sklearn.linear_model import LinearRegression
orders = pd.read_csv("delivery.csv")
# print(data.head())
# print(data.info())

x = orders[["distance_km"]]
y = orders["delivery_minutes"]

model = LinearRegression()
model.fit(x,y)

m = model.coef_[0]
c = model.intercept_

print(f"y = {m:.2f}x + {c:.2f}")

one = pd.DataFrame({"distance_km":[6]})
pred = model.predict(one)
print(pred,"Minutes to deliver 6 km")