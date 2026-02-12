'''
Load crime.csv into a pandas DataFrame. Focus on the column ViolentCrimesPerPop. Using
Python, compute and print the following statistical measures for this column:
    • Mean
    • Median
    • Standard deviation
    • Minimum value
    • Maximum value
After computing these values, write comments in your code (using #) answering the following:
    • Compare the mean and median. Does the distribution look symmetric or skewed? Explain briefly.
    • If there are extreme values (very large or very small), which statistic is more affected: mean or median? Explain why.
Allowed tools:
    • pandas, numpy, matplotlib
    • scikit-learn (for KNN, train/test split, confusion matrix, metrics)
'''
import pandas as pd

DataFrame = pd.read_csv("crime1.csv")   # loading the dataset
violent_crime = DataFrame["ViolentCrimesPerPop"]   # focuses on the column ViolentCrimesPerPop

mean_value_of_violent_crimes = violent_crime.mean()       # all calculations for mean, median, standard deviation, min, max
median_value_of_violent_crimes = violent_crime.median()
std_dev = violent_crime.std()
min_value = violent_crime.min()
max_value = violent_crime.max()

print("mean:", mean_value_of_violent_crimes)
print("median:", median_value_of_violent_crimes)
# After comparing the mean and median, the output I got for mean was 0.44 while the median was 0.39. The distribution
# seems to be a little more skewed than symmetric since the mean is greater than the median. But it can also be determined as symmetric
# since they are rather close in value by 0.05.
print("standard deviation:", std_dev)
print("minimum:", min_value)
print("maximum:", max_value)
# If there are extreme values, either very large or very small it would affect the median very little since it is dependent on
# middle values. Whereas the mean would be affected more since it is reliant on every value within the calculation.