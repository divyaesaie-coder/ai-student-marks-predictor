#AI student marks predictor using LinearRegression
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from tkinter.simpledialog import askfloat
from tkinter import Tk

# Hide tkinter window
root = Tk()
root.withdraw()

# Dataset
data = {
    "Hours": [1,2,3,4,5,6,7,8],
    "Marks": [20,30,40,50,60,70,80,90]
}

df = pd.DataFrame(data)

# Input and output
X = df[["Hours"]]
y = df["Marks"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Popup user input
hours = askfloat("Input", "Enter study hours:")

# Prediction
new_data = pd.DataFrame({"Hours":[hours]})

prediction = model.predict(new_data)

print("Predicted Marks:", prediction[0])

# Graph
plt.scatter(df["Hours"], df["Marks"],
            label="Actual Data")

plt.plot(df["Hours"],
         model.predict(X),
         label="Regression Line")

plt.scatter(hours,
            prediction[0],
            marker="x",
            s=100,
            label="Predicted Point")

plt.xlabel("Study Hours")
plt.ylabel("Marks")

plt.title("Student Marks Predictor")

plt.legend()

plt.show()
