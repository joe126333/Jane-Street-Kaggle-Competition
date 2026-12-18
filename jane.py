import numpy as np
import pandas as pd
pd.set_option('display.max_columns', 10)
pd.set_option('display.width', 100)
pd.set_option('display.max_colwidth', 50)

from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

samples = []

path = 'C:\\Users\\joe126\\Dropbox\\Quant\\jane_street\\jane-street-real-time-market-data-forecasting'

for i in range(2):
    file_path = f'{path}/train.parquet/partition_id={i}/part-0.parquet'
    part = pd.read_parquet(file_path, engine = 'pyarrow')
    samples.append(part)

df_train = pd.concat(samples, ignore_index = True).round(4)

df_train = df_train.fillna(0)


X = df_train.filter(regex = '^feature_')
y = df_train[['responder_6']]

X_lag = pd.DataFrame()

for lag in range(1, 4):
    shift = X.shift(lag)
    shift.columns = [x + '_lag_' + str(lag) for x in X.columns]

    shifty = y.shift(lag)
    shifty.columns = [x + '_lag_' + str(lag) for x in y.columns]

    X_lag = pd.concat((X_lag, shift, shifty), axis = 1)

X_lag['Vol_5'] = (y['responder_6'].rolling(5).std()).shift(1)
X_lag['Vol_10'] = (y['responder_6'].rolling(10).std()).shift(1)
X_lag['Vol_20'] = (y['responder_6'].rolling(20).std()).shift(1)

# train, validate, test split
n = len(X_lag)

train_end = int(n * 0.7)
val_end = int(n * 0.85)

X_train = X_lag.iloc[:train_end - 1]
y_train = y.iloc[:train_end - 1]

X_val = X_lag.iloc[train_end:val_end - 1]
y_val = y.iloc[train_end:val_end - 1]

X_test = X_lag.iloc[val_end:]
y_test = y.iloc[val_end:]


# create XGBoost model
model = XGBRegressor(
    n_estimators = 2000,
    max_depth = 10,
    learning_rate = 0.03,
    subsample = 0.8,
    colsample_bytree = 0.8,
    objective = 'reg:squarederror',
    eval_metric = 'rmse',
    early_stopping_rounds = 50,
    random_state = 42
    )

model.fit(X_train, y_train, eval_set = [(X_val, y_val)], verbose = False)

# forecast
forecast = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, forecast))

print('Best Iteration: ', model.best_iteration)
print('RMSE: ', rmse)

# plot
plt.figure(figsize = (10, 5))
plt.ylim(-6, 6)

plt.plot(y_test.index, y_test, label = 'Actual')
plt.plot(y_test.index, forecast, label = 'Forecast')

plt.title('XGBoost Forecast for Responder_6')
plt.legend()
plt.grid()
plt.show()
