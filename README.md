🏠 House Price Prediction using Machine Learning
📌 Project Overview

This project predicts house prices using the California Housing Dataset and Linear Regression. The goal is to build a machine learning model that can estimate the median house value of a district based on various housing-related features.

This project demonstrates the complete machine learning workflow, including:

Data Loading
Data Exploration and Visualization
Data Preprocessing
Model Training
Model Evaluation
House Price Prediction
📂 Dataset

The project uses the California Housing Dataset provided by Scikit-learn.

Features:
MedInc – Median income in the block.
HouseAge – Median age of houses.
AveRooms – Average number of rooms per household.
AveBedrms – Average number of bedrooms per household.
Population – Block population.
AveOccup – Average number of household members.
Latitude – Latitude coordinate.
Longitude – Longitude coordinate.
Target Variable:
MedHouseVal – Median house value (in hundreds of thousands of dollars).
🛠️ Technologies Used
Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-learn
Jupyter Notebook
📁 Project Structure
House-Price-Prediction/
│
├── House_Price_Prediction.ipynb
├── README.md
├── requirements.txt
├── model.pkl
└── images/
🚀 Installation
Clone the Repository
git clone https://github.com/your-username/House-Price-Prediction.git
cd House-Price-Prediction
Install Dependencies
pip install -r requirements.txt
📊 Loading the Dataset
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing(as_frame=True)
df = housing.frame
🤖 Model Used

Linear Regression

The dataset is split into training and testing sets using an 80:20 ratio.

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
📈 Model Evaluation

Evaluation metrics used:

R² Score
Mean Absolute Error (MAE)
from sklearn.metrics import r2_score, mean_absolute_error

predictions = model.predict(X_test)

print("R² Score:", r2_score(y_test, predictions))
print("MAE:", mean_absolute_error(y_test, predictions))
🎯 Sample Prediction
sample = [[8.3252, 41.0, 6.98, 1.02, 322, 2.55, 37.88, -122.23]]
prediction = model.predict(sample)

print("Predicted House Price:", prediction[0])
📌 Future Improvements
Implement Random Forest Regressor
Implement XGBoost Regressor
Hyperparameter Tuning
Build a Streamlit Web Application
Deploy the Project on Streamlit Cloud
📷 Output

The model predicts the median house price based on housing characteristics and can be extended into a real estate price estimation web application.

👩‍💻 Author

Khushi Agarwal

B.Tech Computer Science Student | Machine Learning Enthusiast | Aspiring Software Engineer

If you found this project useful, please ⭐ the repository.
