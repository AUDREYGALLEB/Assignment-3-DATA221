'''
Using the same dataset (crime.csv) and the column ViolentCrimesPerPop, create two plots using
matplotlib: First, create a histogram that shows how the values are distributed. Second, create
a box plot for the same data.
Each plot must include:
    • A clear title
    • X-axis label
    • Y-axis label
After generating the plots, write comments in your code describing:
    • What the histogram shows about how the data values are spread
    • What the box plot shows about the median
    • Whether the box plot suggests the presence of outliers
Your explanations should be 5–7 sentences total, written as comments.
'''
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("crime1.csv")
violent_crimes = data["ViolentCrimesPerPop"]

# Histogram
plt.figure()
plt.hist(violent_crimes, bins=20, edgecolor="black")
plt.title("distribution of violent crimes per population")
plt.xlabel("violent crimes per population")
plt.ylabel("frequency")
plt.show()
# What the histogram shows about how the data values are spread:
# This histogram shows the range from 0.0 to 1.0. But it shows a higher frequency between the range
# 0.1 to 0.6 where the bars are much taller. This means that most communities has a lower
# or mid-range rate of violent crime rates. With the lower bars after 0.6, indicates that
# violent crime rates are not as common. It also continues to show how this histogram is slightly
# skewed to the right. Meaning this is not evenly distributed since from 0.0 up until 0.6 is more
# concentrated than the right.

# Box Plot
plt.figure()
plt.boxplot(violent_crimes)
plt.title("box plot of violent crimes per population")
plt.xlabel("violent crimes per population")
plt.ylabel("values")
plt.show()
# What the box plot shows about the median:
# Whether the box plot suggests the presence of outliers:
# This boxplot shows that the median, which is the line inside the box, is around 0.36 or 0.40.
# That just means that approximately half of the communities have violent crime rates below this value,
# and the rest are above that value. Since the median shows itself to be slightly below half of the
# box, this could indicate that the lower half could be a bit more concentrated while the other
# half is a bit more spread out. Meaning that the distribution is right skewed. From this boxplot,
# it does not seem to show any outliers.