# -*- coding: utf-8 -*-
"""
Created on Fri Dec 20 08:57:27 2024

@author: milos
"""

"""
An automobile company has plans to enter new markets with their existing products (P1, P2, P3, P4 and P5). 
After intensive market research, they’ve deduced that the behavior of new market is similar to their existing market.

In their existing market, the sales team has classified all customers into 4 segments (A, B, C, D ). 
Then, they performed segmented outreach and communication for different segment of customers. 
This strategy has work exceptionally well for them. They plan to use the same strategy on new markets 
and have identified 2627 new potential customers.

You are required to help the manager to predict the right group of the new customers.
You can check this link: https://datahack.analyticsvidhya.com/contest/janatahack-customer-segmentation/

           
| Variable	            | Definition                                                        |
|---------------------- |-------------------------------------------------------------------|
| ID	                | Unique ID                                                         |
| Gender	            | Gender of the customer                                            |
| Ever_Married	        | Marital status of the customer                                    |
| Age	                | Age of the customer                                               |
| Graduated	            | Is the customer a graduate?                                       |
| Profession	        | Profession of the customer                                        |
| Work_Experience	    | Work Experience in years                                          |
| Spending_Score	    | Spending score of the customer                                    |
| Family_Size	        | Number of family members for the customer(including the customer) |
| Var_1	                | Anonymised Category for the customer                              |
| Segmentation(target)  | Customer Segment of the customer                                  |
"""

# %% Importing libraries

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

import warnings

warnings.filterwarnings("ignore")

from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report
from sklearn import tree

# %% Loading the train data

df = pd.read_csv("Train.csv")

print(df.head(10))
print(df.info())

# %% Handling missing values

# Checking the number of missing values in each column
df.isnull().sum()

# Removing all those rows that have 3 or more missing values
df = df.loc[df.isnull().sum(axis=1) < 3]
df.isnull().sum()

# Still many missing values!

# %% EDA

# %% Var1 feature

print("The count of each category\n", df.Var_1.value_counts())

# Checking for null values
df.Var_1.isnull().sum()

# Counting Var_1 in each segment
ax1 = df.groupby(["Segmentation"])["Var_1"].value_counts().unstack().round(3)

# Percentage of category of Var_1 in each segment
ax2 = df.pivot_table(
    columns="Var_1", index="Segmentation", values="ID", aggfunc="count"
)
ax2 = ax2.div(ax2.sum(axis=1), axis=0).round(2)

# Count plot
fig, ax = plt.subplots(1, 2)
ax1.plot(kind="bar", ax=ax[0], figsize=(15, 4))
ax[0].set_xticklabels(labels=["A", "B", "C", "D"], rotation=0)
ax[0].set_title(str(ax1))

# Stacked bars
ax2.plot(kind="bar", stacked=True, ax=ax[1], figsize=(15, 4))
ax[1].set_xticklabels(labels=["A", "B", "C", "D"], rotation=0)
ax[1].set_title(str(ax2))
plt.show()

# In each of the segment the count of cat_6 or proportion of cat_6 is very high, i.e. most of the
# entries in the given data belongs to cat_6.

# %% Gender feature

print("The count of gender\n", df.Gender.value_counts())

# Checking the count of missing values
df.Gender.isnull().sum()

# Counting male-female in each segment
ax1 = df.groupby(["Segmentation"])["Gender"].value_counts().unstack().round(3)

# Percentage of male-female in each segment
ax2 = df.pivot_table(
    columns="Gender", index="Segmentation", values="ID", aggfunc="count"
)
ax2 = ax2.div(ax2.sum(axis=1), axis=0).round(2)

# Count plot
fig, ax = plt.subplots(1, 2)
ax1.plot(kind="bar", ax=ax[0], figsize=(15, 4))
ax[0].set_xticklabels(labels=["A", "B", "C", "D"], rotation=0)
ax[0].set_title(str(ax1))

# Stacked bars
ax2.plot(kind="bar", stacked=True, ax=ax[1], figsize=(15, 4))
ax[1].set_xticklabels(labels=["A", "B", "C", "D"], rotation=0)
ax[1].set_title(str(ax2))
plt.show()

# All the 4 segments have a similar male-female distribution. In all segment there are more males than female.
# But segment D has highest male percentage as compared to other segments.

# %% Ever_Married feature

print("Count of married vs not married\n", df.Ever_Married.value_counts())

# Checking the count of missing values
df.Ever_Married.isnull().sum()

# Counting married and non-married in each segment
ax1 = df.groupby(["Segmentation"])["Ever_Married"].value_counts().unstack().round(3)

# Percentage of married and non-married in each segment
ax2 = df.pivot_table(
    columns="Ever_Married", index="Segmentation", values="ID", aggfunc="count"
)
ax2 = ax2.div(ax2.sum(axis=1), axis=0).round(2)

# Count plot
fig, ax = plt.subplots(1, 2)
ax1.plot(kind="bar", ax=ax[0], figsize=(15, 4))
ax[0].set_xticklabels(labels=["A", "B", "C", "D"], rotation=0)
ax[0].set_title(str(ax1))

# Count plot
ax2.plot(kind="bar", stacked=True, ax=ax[1], figsize=(15, 4))
ax[1].set_xticklabels(labels=["A", "B", "C", "D"], rotation=0)
ax[1].set_title(str(ax2))
plt.show()

# Most of the customers in segment C are married while segment D has least number of married customers.
# It means that segment D is a group of customers that are singles and maybe younger in age.

# %% Age feature

df.Age.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99])

# Checking the count of missing values
df.Age.isnull().sum()

# Looking the distribution of column Age
plt.figure(figsize=(10, 5))

skewness = round(df.Age.skew(), 2)
kurtosis = round(df.Age.kurtosis(), 2)
mean = round(np.mean(df.Age), 0)
median = np.median(df.Age)

plt.subplot(1, 2, 1)
sns.boxplot(y=df.Age)
plt.title(
    "Boxplot\n Mean:{}\n Median:{}\n Skewness:{}\n Kurtosis:{}".format(
        mean, median, skewness, kurtosis
    )
)

plt.subplot(1, 2, 2)
sns.distplot(df.Age)
plt.title(
    "Distribution Plot\n Mean:{}\n Median:{}\n Skewness:{}\n Kurtosis:{}".format(
        mean, median, skewness, kurtosis
    )
)

plt.show()

# Looking the distribution of column Age w.r.t to each segment
a = df[df.Segmentation == "A"]["Age"]
b = df[df.Segmentation == "B"]["Age"]
c = df[df.Segmentation == "C"]["Age"]
d = df[df.Segmentation == "D"]["Age"]

plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
sns.boxplot(data=df, x="Segmentation", y="Age")
plt.title("Boxplot")

plt.subplot(1, 2, 2)
sns.kdeplot(a, shade=False, label="A")
sns.kdeplot(b, shade=False, label="B")
sns.kdeplot(c, shade=False, label="C")
sns.kdeplot(d, shade=False, label="D")
plt.xlabel("Age")
plt.ylabel("Density")
plt.title(
    "Mean\n A: {}\n B: {}\n C: {}\n D: {}".format(
        round(a.mean(), 0), round(b.mean(), 0), round(c.mean(), 0), round(d.mean(), 0)
    )
)

plt.show()

# The mean age of segment D is 33 and we can say that people in this segment are belong to 30s,
# i.e. they are younger and also from 'ever_married' distribution it is seen that segment D has
# maximum number of customers who are singles indicating they are younger.
# Also segment C has mean age of 49 and we also seen that most cutomers in this segment are married.

# %% Graduated feature

print("Count of each graduate and non-graduate\n", df.Graduated.value_counts())

# Checking the count of missing values
df.Graduated.isnull().sum()

# Replacing remaining NaN with previous values
df["Graduated"] = df["Graduated"].fillna(method="pad")

# Counting graduate and non-graduate in each segment
ax1 = df.groupby(["Segmentation"])["Graduated"].value_counts().unstack().round(3)

# Percentage of graduate and non-graduate in each segment
ax2 = df.pivot_table(
    columns="Graduated", index="Segmentation", values="ID", aggfunc="count"
)
ax2 = ax2.div(ax2.sum(axis=1), axis=0).round(2)

# Count plot
fig, ax = plt.subplots(1, 2)
ax1.plot(kind="bar", ax=ax[0], figsize=(15, 4))
ax[0].set_xticklabels(labels=["A", "B", "C", "D"], rotation=0)
ax[0].set_title(str(ax1))

# Stacked bars
ax2.plot(kind="bar", stacked=True, ax=ax[1], figsize=(15, 4))
ax[1].set_xticklabels(labels=["A", "B", "C", "D"], rotation=0)
ax[1].set_title(str(ax2))
plt.show()

# Segment C has most number of customers who are graduated while segment D has lowest number of graduate customers.

# %% Profession feature

print("Count of each profession\n", df.Profession.value_counts())

# Checking the count of missing values
df.Profession.isnull().sum()

# Count of segments in each profession
ax1 = df.groupby(["Profession"])["Segmentation"].value_counts().unstack().round(3)

# Percentage of segments in each profession
ax2 = df.pivot_table(
    columns="Segmentation", index="Profession", values="ID", aggfunc="count"
)
ax2 = ax2.div(ax2.sum(axis=1), axis=0).round(2)

# Count plot
fig, ax = plt.subplots(1, 2)
ax1.plot(kind="bar", ax=ax[0], figsize=(16, 5))
label = [
    "Artist",
    "Doctor",
    "Engineer",
    "Entertainment",
    "Executives",
    "Healthcare",
    "Homemaker",
    "Lawyer",
    "Marketing",
]
ax[0].set_xticklabels(labels=label, rotation=45)

# Stacked bars
ax2.plot(kind="bar", stacked=True, ax=ax[1], figsize=(16, 5))
ax[1].set_xticklabels(labels=label, rotation=45)

plt.show()

# Segment A, B and C have major customers from profession:Artist, while Segment D have major customers
# from profession:Healthcare. Homemaker is least in all the four segment

# %% Work_Experience feature

df.Work_Experience.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99])

# Checking the count of missing values
df.Work_Experience.isnull().sum()

# Looking the distribution of column Work Experience
plt.figure(figsize=(15, 10))

skewness = round(df.Work_Experience.skew(), 2)
kurtosis = round(df.Work_Experience.kurtosis(), 2)
mean = round(np.mean(df.Work_Experience), 0)
median = np.median(df.Work_Experience)

plt.subplot(1, 2, 1)
sns.boxplot(y=df.Work_Experience)
plt.title(
    "Boxplot\n Mean:{}\n Median:{}\n Skewness:{}\n Kurtosis:{}".format(
        mean, median, skewness, kurtosis
    )
)

plt.subplot(2, 2, 2)
sns.distplot(df.Work_Experience)
plt.title(
    "Distribution Plot\n Mean:{}\n Median:{}\n Skewness:{}\n Kurtosis:{}".format(
        mean, median, skewness, kurtosis
    )
)

plt.show()

# Looking the distribution of column Work_Experience w.r.t to each segment
a = df[df.Segmentation == "A"]["Work_Experience"]
b = df[df.Segmentation == "B"]["Work_Experience"]
c = df[df.Segmentation == "C"]["Work_Experience"]
d = df[df.Segmentation == "D"]["Work_Experience"]

plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
sns.boxplot(data=df, x="Segmentation", y="Work_Experience")
plt.title("Boxplot")

plt.subplot(1, 2, 2)
sns.kdeplot(a, shade=False, label="A")
sns.kdeplot(b, shade=False, label="B")
sns.kdeplot(c, shade=False, label="C")
sns.kdeplot(d, shade=False, label="D")
plt.xlabel("Work Experience")
plt.ylabel("Density")
plt.title(
    "Mean\n A: {}\n B: {}\n C: {}\n D: {}".format(
        round(a.mean(), 0), round(b.mean(), 0), round(c.mean(), 0), round(d.mean(), 0)
    )
)

plt.show()

# Segment D has people with relatively more experience than other segments, while Segment C has people with low experience.

# %% Spending_Score feature

print("Count of spending score\n", df.Spending_Score.value_counts())

# Checking the count of missing values
df.Spending_Score.isnull().sum()

# Counting different category of spending score in each segment
ax1 = df.groupby(["Segmentation"])["Spending_Score"].value_counts().unstack().round(3)

# Percentage of spending score in each segment
ax2 = df.pivot_table(
    columns="Spending_Score", index="Segmentation", values="ID", aggfunc="count"
)
ax2 = ax2.div(ax2.sum(axis=1), axis=0).round(2)

# Count plot
fig, ax = plt.subplots(1, 2)
ax1.plot(kind="bar", ax=ax[0], figsize=(15, 4))
ax[0].set_xticklabels(labels=["A", "B", "C", "D"], rotation=0)
ax[0].set_title(str(ax1))

# Stacked bars
ax2.plot(kind="bar", stacked=True, ax=ax[1], figsize=(15, 4))
ax[1].set_xticklabels(labels=["A", "B", "C", "D"], rotation=0)
ax[1].set_title(str(ax2))
plt.show()

# Segment D has maximum number of people with low spending score while in Segment C average spending people are more.

# %% Family_Size feature

df.Family_Size.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99])

# Checking the count of missing values
df.Family_Size.isnull().sum()

# Looking the distribution of column Work Experience
plt.figure(figsize=(15, 10))

skewness = round(df.Family_Size.skew(), 2)
kurtosis = round(df.Family_Size.kurtosis(), 2)
mean = round(np.mean(df.Family_Size), 0)
median = np.median(df.Family_Size)

plt.subplot(1, 2, 1)
sns.boxplot(y=df.Family_Size)
plt.title(
    "Boxplot\n Mean:{}\n Median:{}\n Skewness:{}\n Kurtosis:{}".format(
        mean, median, skewness, kurtosis
    )
)

plt.subplot(2, 2, 2)
sns.distplot(df.Family_Size)
plt.title(
    "Distribution Plot\n Mean:{}\n Median:{}\n Skewness:{}\n Kurtosis:{}".format(
        mean, median, skewness, kurtosis
    )
)

plt.show()

# Looking the distribution of column Family Size w.r.t to each segment
a = df[df.Segmentation == "A"]["Family_Size"]
b = df[df.Segmentation == "B"]["Family_Size"]
c = df[df.Segmentation == "C"]["Family_Size"]
d = df[df.Segmentation == "D"]["Family_Size"]

plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
sns.boxplot(data=df, x="Segmentation", y="Family_Size")
plt.title("Boxplot")

plt.subplot(1, 2, 2)
sns.kdeplot(a, shade=False, label="A")
sns.kdeplot(b, shade=False, label="B")
sns.kdeplot(c, shade=False, label="C")
sns.kdeplot(d, shade=False, label="D")
plt.xlabel("Family Size")
plt.ylabel("Density")
plt.title(
    "Mean\n A: {}\n B: {}\n C: {}\n D: {}".format(
        round(a.mean(), 0), round(b.mean(), 0), round(c.mean(), 0), round(d.mean(), 0)
    )
)

plt.show()


# In the given data it is observed that most of the people have family size of 1 or 2
# (i.e. they have small family). But Segment D has more number of  big families as compared to other segments.

# %% Segmentation

print("Count of each category of segmentation\n", df.Segmentation.value_counts())

segments = df.loc[:, "Segmentation"].value_counts()
plt.xlabel("Segment")
plt.ylabel("Count")
sns.barplot(x=segments.index, y=segments.values).set_title("Segments")
plt.show()

df.reset_index(drop=True, inplace=True)
df.info()

# Number of unique ids
df.ID.nunique()
# All the ids are unique that is there is no duplicate entry.
# Delete only 0.2% of rows.

df.describe(include="all")

# %% Split X and y

# Separating dependent-independent variables
pre_X = df.drop("Segmentation", axis=1)
y = df["Segmentation"]

# %% Knn Imputation

# Step 1: Separate categorical and numerical columns
categorical_columns = pre_X.select_dtypes(include=["object", "category"]).columns
numerical_columns = pre_X.select_dtypes(include=["number"]).columns

# Step 2: Encode categorical columns
# Use OneHotEncoder for categorical columns (alternative: LabelEncoder)
pre_X_encoded = pre_X.copy()

# Option 1: One-hot encoding (recommended for nominal categories like 'Male', 'Female')
pre_X_encoded = pd.get_dummies(
    pre_X_encoded, columns=categorical_columns, drop_first=True
)

# Step 3: Apply KNN imputation on the entire numerical dataframe (after encoding)
impute = KNNImputer()
KNNImputed = impute.fit_transform(pre_X_encoded)

# Convert back to a DataFrame
KNNImputed_df = pd.DataFrame(KNNImputed, columns=pre_X_encoded.columns)

# Step 4: Print or inspect the imputed dataframe
print(KNNImputed_df.head())

# Now all the data has been cleaned. There is no missing value and columns are in right format.

# %% Split into training and test data

X = KNNImputed_df.copy()
X.head()

# divide into train and test sets
df1_trainX, df1_testX, df1_trainY, df1_testY = train_test_split(
    X, y, train_size=0.7, random_state=101, stratify=y
)

# scaling continuous variables
scaler = MinMaxScaler()
df1_trainX[["Age", "Work_Experience", "Family_Size"]] = scaler.fit_transform(
    df1_trainX[["Age", "Work_Experience", "Family_Size"]]
)

df1_trainX.columns

df1_trainX.drop(["ID"], axis=1, inplace=True)

# scaling continuous variables
df1_testX[["Age", "Work_Experience", "Family_Size"]] = scaler.transform(
    df1_testX[["Age", "Work_Experience", "Family_Size"]]
)

df1_testX.drop(["ID"], axis=1, inplace=True)

df1_trainX.shape, df1_trainY.shape, df1_testX.shape, df1_testY.shape

# Correlation matrix
plt.figure(figsize=(17, 10))
sns.heatmap(
    df1_trainX.corr(method="spearman").round(2),
    linewidth=0.5,
    annot=True,
    cmap="YlGnBu",
)
plt.show()

# Why Spearman?
# Check this: https://idkwhoneedstohearthis.blogspot.com/2020/05/correlation-why-spearmans.html

# Observation:

#     Age and Ever_Married have a positive correlation of 0.6 which means that people who are
#     married are older as compared to those who are unmarried.

#     Age and Profession_Healthcare has a negative correlation of 0.5 which means all those
#     people whose profession is healthcare are younger.

#     Profession_Healthcare and Ever_Married has negative correlation of 0.42 which means MOST
#     people whose profession is healthcare are unmarried (only 13% of healthcare professionals are married).

#     Age and Profession_Lawyer has a positive correlation of 0.42 which means all those people whose profession
#     is lawyer are older.

#     Ever_Married and Spending_Average has a positive correlation which means those who are married spend
#     averagely (around 42% married people spent averagely).

#     Ever_Married and Spending_High has a little positive correlation which means those who are married spend
#     high (around 25% of married people spent high).

#     Ever_Married and Spending_Low has a negative correlation of 0.67 which means those who are unmarried spent
#     low (round 99% of unmarried people spent low).

#     Age and Spending_Score has a positive correlation of 0.42 which means as age increase the spending power also
#     increase.

#     Profession_Executives and Spending_High has positive correlation of 0.40 which means all those peoples
#     whose profession is executive spent high (around 66% of executives spent high).

# %% Model df1

train_dt1_x = df1_trainX.copy()
train_dt1_x.head()

train_dt1_y = df1_trainY.copy()
train_dt1_y.head()

# creating the decision tree function
model_dt1 = DecisionTreeClassifier(random_state=10, criterion="gini")

# fitting the model
model_dt1.fit(train_dt1_x, train_dt1_y)

# depth of the decision tree
print("Depth of the Decision Tree: ", model_dt1.get_depth())

# checking the training score
print("Accuracy on training: ", model_dt1.score(train_dt1_x, train_dt1_y))

# predict the target on the train dataset
yhat1 = model_dt1.predict(train_dt1_x)

cm1 = confusion_matrix(train_dt1_y.values, yhat1, labels=["A", "B", "C", "D"])
print("-------The confusion matrix for this model is-------")
print(cm1)

print("\n\n-------Printing the whole report of the model-------")
print(classification_report(train_dt1_y.values, yhat1))

# Parameter tuning
X1 = train_dt1_x.copy()
y1 = pd.DataFrame({"Seg": train_dt1_y})
y1["Seg"] = y1["Seg"].replace(("A", "B", "C", "D"), (1, 2, 3, 4))

# Implementing grid search

parameter_grid = {
    "max_depth": [24, 25, 26, 27, 28, 29, 30],
    "max_features": [0.3, 0.5, 0.7, 0.9],
}

gridsearch = GridSearchCV(
    estimator=model_dt1,
    param_grid=parameter_grid,
    scoring="neg_mean_squared_error",
    cv=5,
)

gridsearch.fit(X1, y1)

print(gridsearch.best_params_)
# {'max_depth': 25, 'max_features': 0.9}

# final model
model_dt1 = DecisionTreeClassifier(max_depth=25, max_features=0.9, random_state=10)

# fitting the model
model_dt1.fit(train_dt1_x, train_dt1_y)

# Training score
print(model_dt1.score(train_dt1_x, train_dt1_y))
# 0.9574014909478168

# Plot tree
fig = plt.figure(figsize=(25, 20))
_ = tree.plot_tree(
    model_dt1, feature_names=train_dt1_x.columns, max_depth=2, filled=True
)

test_dt1_x = df1_testX.copy()
test_dt1_x.head()

test_dt1_y = df1_testY.copy()
test_dt1_y.head()

y_dt1 = model_dt1.predict(test_dt1_x)
y_dt1

print("-------The confusion matrix for test data is-------\n")
print(confusion_matrix(test_dt1_y.values, y_dt1, labels=["A", "B", "C", "D"]))

print("\n\n-------Printing the report of test data-------\n")
print(classification_report(test_dt1_y.values, y_dt1))

# -------Printing the report of test data-------

#               precision    recall  f1-score   support

#            A       0.37      0.36      0.37       590
#            B       0.31      0.30      0.30       557
#            C       0.46      0.48      0.47       590
#            D       0.57      0.58      0.58       678

#     accuracy                           0.44      2415
#    macro avg       0.43      0.43      0.43      2415
# weighted avg       0.43      0.44      0.44      2415

pd.Series(y_dt1).value_counts()

# %% Create new columns based on Age, Work_Experience, and Family_size

X.head()  # copy of KNNimputed_df

# Age -> Age_Bin

# Converting the datatype from float to int
X["Age"] = X["Age"].astype(int)

X.Age.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99])

# Divide people in the 4 age group
X["Age_Bin"] = pd.cut(
    X.Age, bins=[17, 30, 45, 60, 90], labels=["17-30", "31-45", "46-60", "60+"]
)


# Work_Experience -> Work_Exp_Category

# Changing the data type
X["Work_Experience"] = X["Work_Experience"].astype(int)

X.Work_Experience.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99])

# Dividing the people into 3 category of work experience
X["Work_Exp_Category"] = pd.cut(
    X.Work_Experience,
    bins=[-1, 1, 7, 15],
    labels=["Low Experience", "Medium Experience", "High Experience"],
)


# Family_Size -> Family_Size_Category

# Changing the data type
X["Family_Size"] = X["Family_Size"].astype(int)

X.Family_Size.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99])

# Divide family size into 3 category
X["Family_Size_Category"] = pd.cut(
    X.Family_Size,
    bins=[0, 4, 6, 10],
    labels=["Small Family", "Big Family", "Joint Family"],
)


# Converting nominal variables to dummy variables
ab = pd.get_dummies(X.Age_Bin, prefix="Age_Bin")
df2_X = pd.concat([X, ab], axis=1)

we = pd.get_dummies(X.Work_Exp_Category, prefix="WorkExp")
df2_X = pd.concat([df2_X, we], axis=1)

fs = pd.get_dummies(X.Family_Size_Category, prefix="FamilySize")
df2_X = pd.concat([df2_X, fs], axis=1)

df2_X.columns

df2_X.drop(
    [
        "ID",
        "Age",
        "Work_Experience",
        "Family_Size",
        "Age_Bin",
        "Work_Exp_Category",
        "Family_Size_Category",
    ],
    axis=1,
    inplace=True,
)

df2_X.columns

# divide into train and test sets
df2_trainX, df2_testX, df2_trainY, df2_testY = train_test_split(
    df2_X, y, train_size=0.7, random_state=101, stratify=y
)

df2_trainX.shape, df2_trainY.shape, df2_testX.shape, df2_testY.shape

# Correlation matrix
plt.figure(figsize=(17, 10))
sns.heatmap(
    df2_trainX.corr(method="spearman").round(2),
    linewidth=0.5,
    annot=True,
    cmap="YlGnBu",
)
plt.show()

# %% Model with DF2

train_dt2_x = df2_trainX.copy()
train_dt2_x.head()

train_dt2_y = df2_trainY.copy()
train_dt2_y.head()

# creating the decision tree function
model_dt2 = DecisionTreeClassifier(random_state=10, criterion="gini")

# fitting the model
model_dt2.fit(train_dt2_x, train_dt2_y)

# depth of the decision tree
print("Depth of the Decision Tree: ", model_dt2.get_depth())

# checking the training score
print("Accuracy on training: ", model_dt2.score(train_dt2_x, train_dt2_y))

# predict the target on the train dataset
yhat2 = model_dt2.predict(train_dt2_x)

cm2 = confusion_matrix(train_dt2_y.values, yhat2, labels=["A", "B", "C", "D"])
print("-------The confusion matrix for this model is-------")
print(cm2)

print("\n\n-------Printing the whole report of the model-------")
print(classification_report(train_dt2_y.values, yhat2))

# Parameter tuning
X2 = train_dt2_x.copy()
y2 = pd.DataFrame({"Seg": train_dt2_y})
y2["Seg"] = y2["Seg"].replace(("A", "B", "C", "D"), (1, 2, 3, 4))

# Implementing grid search

parameter_grid = {
    "max_depth": [24, 25, 26, 27, 28, 29, 30],
    "max_features": [0.3, 0.5, 0.7, 0.9],
}

gridsearch = GridSearchCV(
    estimator=model_dt2,
    param_grid=parameter_grid,
    scoring="neg_mean_squared_error",
    cv=5,
)

gridsearch.fit(X2, y2)

print(gridsearch.best_params_)
# {'max_depth': 24, 'max_features': 0.3}

# final model
model_dt2 = DecisionTreeClassifier(max_depth=24, max_features=0.3, random_state=10)

# fitting the model
model_dt2.fit(train_dt2_x, train_dt2_y)

# Training score
print(model_dt2.score(train_dt2_x, train_dt2_y))
# 0.7223997160099397

# Plot tree
fig = plt.figure(figsize=(25, 20))
_ = tree.plot_tree(
    model_dt2, feature_names=train_dt2_x.columns, max_depth=2, filled=True
)


test_dt2_x = df2_testX.copy()
test_dt2_x.head()

test_dt2_y = df2_testY.copy()
test_dt2_y.head()

y_dt2 = model_dt2.predict(test_dt2_x)
y_dt2

print("-------The confusion matrix for test data is-------")
print(confusion_matrix(test_dt2_y.values, y_dt2, labels=["A", "B", "C", "D"]))

print("\n\n-------Printing the report of test data-------")
print(classification_report(test_dt2_y.values, y_dt2))

# -------Printing the report of test data-------
#               precision    recall  f1-score   support

#            A       0.39      0.45      0.42       590
#            B       0.34      0.32      0.33       557
#            C       0.48      0.46      0.47       590
#            D       0.61      0.58      0.59       678

#     accuracy                           0.46      2415
#    macro avg       0.45      0.45      0.45      2415
# weighted avg       0.46      0.46      0.46      2415

pd.Series(y_dt2).value_counts()

# %% Model evaluation

print("************************  MODEL-1 REPORT  *********************************\n")
print("Train data")
print(classification_report(train_dt1_y.values, yhat1))
print("\nTest data")
print(classification_report(test_dt1_y.values, y_dt1))

print("************************  MODEL-2 REPORT  *********************************\n")
print("Train data")
print(classification_report(train_dt2_y.values, yhat2))
print("\nTest data")
print(classification_report(test_dt2_y.values, y_dt2))

# Read more: https://towardsdatascience.com/is-accuracy-everything-96da9afd540d

# Using df2 results in higher test accuracy!
