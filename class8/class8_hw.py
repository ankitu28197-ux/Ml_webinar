# Build the model yourself — on yourown data
# This is the main task.You are going to make your own copy of the dataset, change it, and watch what the model
# does differently.
# 1. Copy students.csv and rename it my_students.csv .
# 2. Add 15 students of your own at the bottom. Invent the numbers, but keep them sensible — hours 0–10,
# attendance 40–100, marks 0–100, passed 0 or 1.
# 3. Write the whole model again from a blank file. Do not copy mine. Read the CSV, build X and y , split, fit, score.
# 4. Report four things: your accuracy, your three coefficients, whether any coefficient changed sign, and whether
# your accuracy went up or down

import pandas as pd
from sklearn.linear_model import LogisticRegression

students = pd.read_csv("my_students.csv")

model = LogisticRegression()

x = students[["hours_studied","attendance","prev_marks"]]
y = students["passed"]

model.fit(x,y)

correct = (model.predict(x)==y).sum()

print("students checked :",len(students))
print("model is right :",correct)
print("accuracy        :",round(correct/len(students)*100,1),"%") # accuracy is gone down by 2% in comparision with older model

print()
print("I never wrote a rule. Look what it figured out on its own:")
for name, weight in zip(x.columns, model.coef_[0]):
  print(f" {name:<15} importance = {weight:+.3f}")


#COFFICIENTS:-(PRESENT MODEL)                                
# hours_studied   importance = +0.566
#  attendance      importance = +0.039
#  prev_marks      importance = +0.058

#COFFICIENTS:-(OLDER MODEL)
#  hours_studied   importance = +0.813
#    attendance      importance = +0.066
#    prev_marks      importance = +0.092

#(cofficients doesnt change their sign but the value of all three cofficients is decreased in the  present model)






