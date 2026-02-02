import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


df = pd.read_csv('insurance.csv')

#Duplicates Remove

df.drop_duplicates(inplace=True)

#Outlier Detection

Q1 = df['bmi'].quantile(.25)
Q3 = df['bmi'].quantile(.75)
IQR = Q3 - Q1

upper = Q3 + 1.5* IQR
lower = Q1 - 1.5* IQR

#Outlier Remove

df = df[(df['bmi'] <= upper) & (df['bmi'] >= lower)]

target_col = 'charges'

X = df.drop(columns=target_col)
y = df[target_col]


num_col = X.select_dtypes(include=['int64', 'float64']).columns
cat_col = X.select_dtypes(include=['object']).columns


num_transformer = Pipeline(
    [
        ('scaler', StandardScaler())
    ]
)

cat_transformer = Pipeline(
    [
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]
)


preprocessor = ColumnTransformer(
    [
        ('num_transformer', num_transformer, num_col),
        ('cat_transformer', cat_transformer, cat_col)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

best_param = {'learning_rate': 0.03, 'max_depth': 2, 'n_estimators': 266, 'subsample': 0.7, 'random_state':42}

best_model = GradientBoostingRegressor(**best_param)

best_pipe = Pipeline(
    [
        ('preprocessor', preprocessor),
        ('model', best_model)
    ]
)

best_pipe.fit(X_train, y_train)

y_pred_best = best_pipe.predict(X_test)

# print('R2 Score of Best Model:', r2_score(y_test, y_pred_best))
# print('MAE of Best Model:', mean_absolute_error(y_test, y_pred_best))
# print('RMSE of Best Model:', np.sqrt(mean_squared_error(y_test, y_pred_best)))

import pickle

with open ('gb_model.pkl', 'wb') as file:
    pickle.dump(best_pipe, file)

