'''
Load kidney disease.csv into a pandas DataFrame. Create a feature matrix X that contains all
columns except CKD. Create a label vector y using the CKD column.
Then split the dataset into:
    • Training data (70%)
    • Testing data (30%)
Use train test split with a fixed random state.
After performing the split, write comments in your code explaining:
    • Why we should not train and test a model on the same data
    • What the purpose of the testing set is
Tools allowed:
    • pandas, numpy, matplotlib
    • scikit-learn (for KNN, train/test split, confusion matrix, metrics)
'''
import pandas as pd
from sklearn.model_selection import train_test_split

DataFrame = pd.read_csv("kidney_disease.csv")

X = DataFrame.drop("classification", axis=1)      #CKD does not work since its under "classification" instead
y = DataFrame["classification"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30,random_state=31)
# 70% training data
# 30% testing data


# Why we should not train and test a model on the same data:
# When decide to train and test on the same data, the model will only memorize the data
# instead of observing any of the patterns. This leads to the model showing out to be good
# on known data but very poorly on new data. Meaning, we will need to separate training and testing data.

# What the purpose of the testing set is:
# Testing set is required  to evaluate how well the model performs any new. It will
# give us unbiased estimates of the model’s real time performance.