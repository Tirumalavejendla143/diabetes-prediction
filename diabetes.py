
# STEP 1: GET THE DATA

# Import all dependencies

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset

df = pd.read_csv('pima-data.csv', header=None)

df.columns = [
    'num_preg',
    'glucose_conc',
    'diastolic_bp',
    'thickness',
    'insulin',
    'bmi',
    'diab_pred',
    'age',
    'diabetes'
]

df

df.info()


# STEP 2: CLEANING THE DATASET

# 1. Check null values

df.isnull()

print(df.isnull().sum())


# 2. Checking correlation

df.corr()


def check_corr(size):
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(size, size))
    cmap = 'plasma'
    ax.matshow(corr, cmap=cmap)

    plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90
    )

    plt.yticks(
        range(len(corr.columns)),
        corr.columns
    )

    plt.tight_layout()
    plt.show()


check_corr(12)


# Second correlation visualization

def check_corr(size):
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(size, size))
    cmap = 'rainbow'
    ax.matshow(corr, cmap=cmap)

    plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90
    )

    plt.yticks(
        range(len(corr.columns)),
        corr.columns
    )

    plt.tight_layout()
    plt.show()


check_corr(12)


# 3. Check diabetes values

df.head()

df['diabetes'].unique()


# 4. Check the proportion of data

num_true = len(df.loc[df['diabetes'] == 1])

num_false = len(df.loc[df['diabetes'] == 0])

print(num_true)

print(num_false)

true_percentage = (
    (num_true / (num_true + num_false)) * 100
)

false_percentage = (
    (num_false / (num_true + num_false)) * 100
)

print(true_percentage)

print(false_percentage)


# STEP 3: TRAIN A MODEL

# 1. Train test split

df.columns

input_columns = [
    'num_preg',
    'glucose_conc',
    'diastolic_bp',
    'thickness',
    'insulin',
    'bmi',
    'diab_pred',
    'age'
]

output_columns = ['diabetes']

x = df[input_columns].values

y = df[output_columns].values

print(x)

print(y)


# pyright: reportMissingModuleSource=false
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)


# Checking training and testing shapes

print(x_train.shape)

print(x_test.shape)

print(y_train.shape)

print(y_test.shape)


# Check training and testing percentage

print(
    '{0:0.2f}% in training set'.format(
        (len(x_train) / len(df.index)) * 100
    )
)

print(
    '{0:0.2f}% in testing set'.format(
        (len(x_test) / len(df.index)) * 100
    )
)


# Check training and testing class proportions

print(
    'training true:{0} ({1:0.2f}%)'.format(
        len(y_train[y_train[:] == 1]),
        (len(y_train[y_train[:] == 1]) / len(y_train) * 100)
    )
)

print(
    'training false:{0} ({1:0.2f}%)'.format(
        len(y_train[y_train[:] == 0]),
        (len(y_train[y_train[:] == 0]) / len(y_train) * 100)
    )
)

print(
    'test true:{0} ({1:0.2f}%)'.format(
        len(y_test[y_test[:] == 1]),
        (len(y_test[y_test[:] == 1]) / len(y_test) * 100)
    )
)

print(
    'test false:{0} ({1:0.2f}%)'.format(
        len(y_test[y_test[:] == 0]),
        (len(y_test[y_test[:] == 0]) / len(y_test) * 100)
    )
)


# 2. Post split preparation

df.columns

total_num_preg = len(df.loc[df['num_preg'] == 0])

print(
    f'Number of rows with zero in num_preg: {total_num_preg}'
)

total_glucose_conc = len(df.loc[df['glucose_conc'] == 0])

print(
    f'Number of rows with zero in glucose_conc: {total_glucose_conc}'
)

total_diastolic_bp = len(df.loc[df['diastolic_bp'] == 0])

print(
    f'Number of rows with zero in diastolic_bp: {total_diastolic_bp}'
)

total_insulin = len(df.loc[df['insulin'] == 0])

print(
    f'Number of rows with zero in insulin: {total_insulin}'
)

total_bmi = len(df.loc[df['bmi'] == 0])

print(
    f'Number of rows with zero in bmi: {total_bmi}'
)

total_diab_pred = len(df.loc[df['diab_pred'] == 0])

print(
    f'Number of rows with zero in diab_pred: {total_diab_pred}'
)

total_age = len(df.loc[df['age'] == 0])

print(
    f'Number of rows with zero in age: {total_age}'
)

total_thickness = len(df.loc[df['thickness'] == 0])

print(
    f'Number of rows with zero in thickness: {total_thickness}'
)

total_diabetes = len(df.loc[df['diabetes'] == 0])

print(
    f'Number of rows with diabetes equal to zero: {total_diabetes}'
)


# 3. Handle zero values using SimpleImputer

# fit = learn the data
# transform = apply the learned values
# fit_transform = learn and apply

from sklearn.impute import SimpleImputer

# Zero is invalid for these medical measurements.
# Zero is valid for pregnancies, pedigree function and target.

columns_to_check = [1, 2, 3, 4, 5]

x_train[:, columns_to_check] = np.where(
    x_train[:, columns_to_check] == 0,
    np.nan,
    x_train[:, columns_to_check]
)

x_test[:, columns_to_check] = np.where(
    x_test[:, columns_to_check] == 0,
    np.nan,
    x_test[:, columns_to_check]
)

fill_zeros = SimpleImputer(
    missing_values=np.nan,
    strategy='mean'
)

x_train = fill_zeros.fit_transform(x_train)

x_test = fill_zeros.transform(x_test)

print(x_train[0:5])


# 4. Standardize the data

# Standardization makes mean approximately 0
# and standard deviation approximately 1.

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)

x_test = scaler.transform(x_test)

print(x_train[0:5])


# STEP 4: TRAIN NAIVE BAYES ALGORITHM

from sklearn.naive_bayes import GaussianNB

nb_model = GaussianNB()

nb_model.fit(x_train, y_train.ravel())

# x_train = training input
# y_train = training output

nb_predict_model = nb_model.predict(x_test)

from sklearn import metrics

nb_predict_train = nb_model.predict(x_train)

print(
    f"Predicted accuracy of Naive Bayes model is "
    f"{metrics.accuracy_score(y_train, nb_predict_train)}"
)

nb_predict_test = nb_model.predict(x_test)

print(
    f"Predicted testing accuracy of Naive Bayes model is "
    f"{metrics.accuracy_score(y_test, nb_predict_test)}"
)


# Confusion matrix

print("Confusion matrix")

print(
    "{}".format(
        metrics.confusion_matrix(y_test, nb_predict_test)
    )
)


# Classification report

print("Classification report")

print(
    "{}".format(
        metrics.classification_report(
            y_test,
            nb_predict_test,
            zero_division=0
        )
    )
)


# STEP 5: TRAIN RANDOM FOREST MODEL

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(random_state=42)

rf_model.fit(x_train, y_train.ravel())

rf_predict_train = rf_model.predict(x_train)

print(
    f"Predicted accuracy of Random Forest model is "
    f"{metrics.accuracy_score(y_train, rf_predict_train)}"
)

rf_predict_test = rf_model.predict(x_test)

print(
    f"Predicted testing accuracy of Random Forest model is "
    f"{metrics.accuracy_score(y_test, rf_predict_test)}"
)


# Confusion matrix

print("Confusion matrix")

print(
    "{}".format(
        metrics.confusion_matrix(y_test, rf_predict_test)
    )
)


# Classification report

print("Classification report")

print(
    "{}".format(
        metrics.classification_report(
            y_test,
            rf_predict_test,
            zero_division=0
        )
    )
)


# STEP 6: TRAIN KNN MODEL

from sklearn.neighbors import KNeighborsClassifier

kn_model = KNeighborsClassifier()

kn_model.fit(x_train, y_train.ravel())

kn_predict_train = kn_model.predict(x_train)

print(
    f"Predicted accuracy of KNN model is "
    f"{metrics.accuracy_score(y_train, kn_predict_train)}"
)

kn_predict_test = kn_model.predict(x_test)

print(
    f"Predicted testing accuracy of KNN model is "
    f"{metrics.accuracy_score(y_test, kn_predict_test)}"
)


# Confusion matrix

print("Confusion matrix")

print(
    "{}".format(
        metrics.confusion_matrix(y_test, kn_predict_test)
    )
)


# Classification report

print("Classification report")

print(
    "{}".format(
        metrics.classification_report(
            y_test,
            kn_predict_test,
            zero_division=0
        )
    )
)


# STEP 7: FINAL CONCLUSION

print("\nFINAL MODEL ACCURACY COMPARISON")

print(
    "Naive Bayes Testing Accuracy:",
    metrics.accuracy_score(y_test, nb_predict_test)
)

print(
    "Random Forest Testing Accuracy:",
    metrics.accuracy_score(y_test, rf_predict_test)
)

print(
    "KNN Testing Accuracy:",
    metrics.accuracy_score(y_test, kn_predict_test)
)

print(
    "\nConclusion: Compare the testing accuracy, recall, "
    "precision and F1-score before selecting the final model."
)

# SAVE TRAINED MODELS AND PREPROCESSING OBJECTS

import joblib
import os

os.makedirs("models", exist_ok=True)

model_bundle = {
    "imputer": fill_zeros,
    "scaler": scaler,
    "naive_bayes": nb_model,
    "random_forest": rf_model,
    "knn": kn_model
}

joblib.dump(model_bundle, "models/diabetes_models.pkl")

print("Models saved successfully!")
