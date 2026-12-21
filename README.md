# Insurance Cost Prediction using Machine Learning 🏥

## About This Repository

This repository documents my hands-on learning journey in **Machine Learning Fundamentals** as part of my internship.

Through this project, I explored the fundamental concepts of Machine Learning and applied them to an insurance dataset to understand the complete workflow, from data preprocessing and model training to evaluation and prediction.

The project focuses on predicting medical insurance charges using different Machine Learning regression algorithms.

## Project Objective

To build and evaluate Machine Learning regression models that predict medical insurance charges based on individual attributes such as age, BMI, smoking status, number of children, gender and region.

**Target Variable:** Charges

## Concepts & Technologies Learned

- Data Handling and Exploratory Data Analysis (EDA)
- Data Cleaning and Preprocessing
- Feature Selection
- Numerical and Categorical Feature Handling
- One-Hot Encoding
- Feature Scaling
- Train-Test Splitting
- Linear and Polynomial Regression
- Decision Tree and Random Forest Regression
- Model Training and Evaluation
- Model Serialization using Pickle
- Logging in Python
- Making Predictions using Trained Models

## Machine Learning Models

The following regression algorithms were explored and implemented:

1. Linear Regression
2. Polynomial Regression
3. Decision Tree Regression
4. Random Forest Regression

Model performance was evaluated using:

- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

## Project Structure

```text
Insurance-Cost-Prediction/
│
├── data/
│   └── insurance.csv
│
├── models/
│   ├── linear_model.pkl
│   ├── polynomial_model.pkl
│   ├── decision_tree_model.pkl
│   └── random_forest_model.pkl
│
├── outputs/
│   └── plots/
│       ├── linear_actual_vs_predicted.png
│       ├── polynomial_actual_vs_predicted.png
│       ├── tree_actual_vs_predicted.png
│       ├── random_forest_actual_vs_predicted.png
│       └── model_comparison.png
│
├── src/
│   ├── ML.py
│   ├── predict.py
│   └── main.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Model Evaluation & Visualization

The trained regression models are evaluated and compared using different performance metrics to understand their prediction accuracy.

Visualizations are generated to analyze the relationship between actual and predicted insurance charges.

The generated plots include:

- Actual vs Predicted comparisons for individual models.
- Model performance comparison.

These visualizations are stored in the `outputs/plots/` directory.

## Model Predictions

The trained Machine Learning models are serialized and saved as `.pkl` files in the `models/` directory using Pickle.

These saved models can be loaded and used to predict insurance charges for new input data without retraining the models.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Pickle
- Logging
- VS Code
- Git & GitHub

## Key Learnings

Through this project, I gained practical exposure to:

- Understanding the end-to-end Machine Learning workflow.
- Performing data preprocessing on numerical and categorical features.
- Understanding the importance of feature scaling and encoding.
- Implementing and comparing different regression algorithms.
- Evaluating models using multiple regression metrics.
- Visualizing actual and predicted values.
- Saving and loading trained Machine Learning models.
- Understanding how different algorithms perform on the same dataset.

## Learning Journey

This project represents another step in my Machine Learning learning journey, helping me strengthen my understanding of regression algorithms, data preprocessing and model evaluation through practical implementation.

It serves as a foundation for exploring more advanced Machine Learning concepts and developing real-world AI/ML applications in the future.

**More projects and learnings to come! 🚀**

---

*Developed as part of my Machine Learning internship learning journey.*
