'''
Using the same training and testing data, train multiple KNN models using different values of k.
Train models for:
k = 1, 3, 5, 7, 9
For each value of k, compute the test accuracy and store the results. Create a small table
showing each value of k and its corresponding accuracy.
Identify which value of k gives the highest test accuracy.
Finally, write comments in your code (3–5 sentences) explaining:
    • How changing k affects the behavior of the model
    • Why very small values of k may cause overfitting
    • Why very large values of k may cause underfitting
'''
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
DataFrame = pd.read_csv("kidney_disease.csv")

DataFrame = DataFrame.dropna()      # dropping rows with any missing values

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

y = DataFrame["classification"].map({'ckd': 1, 'notckd': 0})    # mapping 'classification' to numeric labels

X = DataFrame.drop("classification", axis=1)        # creating feature matrix X by dropping 'classification'

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=31)      # 70% train, 30% test
knn = KNeighborsClassifier(n_neighbors=5)   # k = 5
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)    # predict labels for test set

print("confusion matrix for k=5:")      # compute and print confusion matrix
print(confusion_matrix(y_test, y_pred))
print("accuracy:", accuracy_score(y_test, y_pred))      # compute and print evaluation metrics
print("precision:", precision_score(y_test, y_pred))
print("recall:", recall_score(y_test, y_pred))
print("f1 score:", f1_score(y_test, y_pred))


# for new k values
k_values = [1, 3, 5, 7, 9]      # training multiple KNN models for k = 1,3,5,7,9 and computing test accuracy
accuracy_results = {}
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    accuracy_results[k] = accuracy_score(y_test, y_pred)

accuracy_table = pd.DataFrame(list(accuracy_results.items()), columns=['k', 'test accuracy'])   # putting results into a table
print("\ntest accuracy for k values:")
print(accuracy_table)

best_k = max(accuracy_results, key=accuracy_results.get)       # finding best k
print(f"\nthe best value of k is {best_k} with highest test accuracy {accuracy_results[best_k]:.2f}")

# Having a small k means the model only looks at a few neighbors, so it can get confused by random points in the data,
# which is the cause of overfitting. And having a large k means the model looks at many neighbors, so it might
# ignore important details, which is the cause of underfitting. But choosing the right k helps the model make good
# predictions without being too sensitive or too general.