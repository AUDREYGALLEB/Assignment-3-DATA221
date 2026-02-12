'''
Using the training and testing data from Question 3, train a K-Nearest Neighbors classifier. Set
the number of neighbors to k = 5. Train the model using the training data. Then use the trained
model to predict the labels of the test data.
After making predictions:
    • Compute and display the confusion matrix
    • Compute and print Accuracy
    • Compute and print Precision
    • Compute and print Recall
    • Compute and print F1-score
Then write comments in your code (5–7 sentences) explaining:
    • What True Positive, True Negative, False Positive, and False Negative mean in the context of kidney disease prediction
    • Why accuracy alone may not be enough to evaluate a classification model
    • Which metric is most important if missing a kidney disease case is very serious, and why
Tools allowed:
    • pandas, numpy, matplotlib
    • scikit-learn (for KNN, train/test split, confusion matrix, metrics)
'''
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
DataFrame = pd.read_csv("kidney_disease.csv")

DataFrame = DataFrame.dropna()  # dropping rows with any missing values

mapping = {     # map categorical columns to numeric values
    'normal': 0,
    'abnormal': 1,
    'yes': 1,
    'no': 0,
    'present': 1,
    'notpresent': 0,
    'good': 1,
    'poor': 0,
    'ckd': 1,
    'notckd': 0
}

for col in DataFrame.columns:       # mapping all object columns except 'classification' first
    if col != "classification" and DataFrame[col].dtype == object:
        DataFrame[col] = DataFrame[col].map(mapping).fillna(DataFrame[col])

y = DataFrame["classification"].map({'ckd': 1, 'notckd': 0})      # mapping 'classification' to numeric labels

X = DataFrame.drop("classification", axis=1)    # creating feature matrix X by dropping 'classification'

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=31)  # 70% train, 30% test
knn = KNeighborsClassifier(n_neighbors=5)   # train KNN classifier with k=5
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)    # predict labels for test set

print("confusion matrix:")      # compute and print confusion matrix
print(confusion_matrix(y_test, y_pred))
print("accuracy:", accuracy_score(y_test, y_pred))      # compute and print evaluation metrics
print("precision:", precision_score(y_test, y_pred))
print("recall:", recall_score(y_test, y_pred))
print("f1 score:", f1_score(y_test, y_pred))

# True Positive in terms of kidney disease would mean the model predicts that a patient has kidney disease and confirms that they do
# have kidney disease. True negative would mean the model correctly predicts that a patient does not have kidney disease.
# False Positive would mean the model predicts the patient has kidney disease when the patient does not have it. False Negative
# means predicting the patient does not have kidney disease when the patient actually has it.
# Accuracy alone may not be enough to evaluate a classification model because the model could predict most cases correctly
# while still missing many other real disease cases.
# If missing a kidney disease case is very serious, I would say recall is the most important metric
# since it can measure how many actual kidney disease cases were correctly identified.