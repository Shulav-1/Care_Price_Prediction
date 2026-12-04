# %% Setup
from pathlib import Path
import json
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path('Car_price_2024.csv')
if not DATA_PATH.exists() and '__file__' in globals():
    DATA_PATH = Path(__file__).resolve().parent / DATA_PATH
if not DATA_PATH.exists():
    try:
        from google.colab import files
        uploaded = files.upload()
        DATA_PATH = Path(next(name for name in uploaded if name.endswith('.csv')))
    except ImportError:
        raise FileNotFoundError('Put Car_price_2024.csv beside this script or in the working folder.')

OUTPUT = DATA_PATH.parent / 'coursework_results'
PLOTS = OUTPUT / 'plots'
PLOTS.mkdir(parents=True, exist_ok=True)
sns.set_theme(style='whitegrid', palette='deep')


def save_plot(name):
    plt.tight_layout()
    plt.savefig(PLOTS / f'{name}.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()


def save_table(table, name, index=False):
    table.to_csv(OUTPUT / f'{name}.csv', index=index)


# %% Read and clean the data
raw = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False, encoding='utf-8-sig')
raw.index = pd.RangeIndex(1, len(raw) + 1, name='record_id')
data = raw.apply(lambda col: col.str.strip())
data = data.replace(['', 'NA', 'Na', 'N/A', 'nan', 'NULL', '-'], np.nan)

category_changes = {
    'Fuel_Type': {'Petroll': 'Petrol'},
    'Condition': {'Excellent!': 'Excellent', 'Exc': 'Excellent'},
    'Color': {'Brwn': 'Brown'},
    'Cruise': {'Y': 'Yes'},
    'Insurance': {'3rd Party': 'Third Party', 'No insuran': 'No insurance',
                  'No': 'No insurance', 'Comprehen': 'Comprehensive'},
    'Service_History': {'Full': 'Full Service', 'Partial': 'Partial Service',
                        'Partial Serv': 'Partial Service'},
    'Safety': {'4': '4 stars', 'Not rated/U': 'Unrated'},
    'Transmission': {'AutoNamat': np.nan},
}
for column, replacements in category_changes.items():
    data[column] = data[column].replace(replacements)

data['Cylinder_Numbers'] = data['Cylinder_Numbers'].replace(
    {'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6'}
)
data['Estimated_Mileage'] = data['Estimated_Mileage'].str.replace(r'\s*km$', '', regex=True)
data['TAge'] = data['TAge'].str.replace(r'\s*years?$', '', regex=True)

numeric_columns = [
    'Year', 'DoorsNum', 'Owners', 'Warranty', 'TAge', 'Price',
    'Cylinder_Numbers', 'Credit_History', 'Engine_Size', 'Weight',
    'carlength', 'carwidth', 'Monthly_Mileage', 'peakrpm', 'Estimated_Mileage',
]
for column in numeric_columns:
    data[column] = pd.to_numeric(data[column], errors='coerce')
data = data.replace([np.inf, -np.inf], np.nan)

valid = {
    'DoorsNum': data['DoorsNum'].isin([2, 4]),
    'Owners': data['Owners'].between(0, 10),
    'TAge': data['TAge'].between(0, 20),
    'Year': data['Year'].between(1886, 2024),
    'Warranty': data['Warranty'].ge(0),
    'Cylinder_Numbers': data['Cylinder_Numbers'].isin([2, 3, 4, 5, 6, 8, 10, 12, 16]),
}
for column in ['Price', 'Engine_Size', 'Weight', 'carlength', 'carwidth', 'peakrpm']:
    valid[column] = data[column].gt(0)
for column in ['Monthly_Mileage', 'Estimated_Mileage']:
    valid[column] = data[column].ge(0)

invalid_counts = {}
for column, mask in valid.items():
    invalid_counts[column] = int((data[column].notna() & ~mask).sum())
    data.loc[~mask, column] = np.nan

changes = []
for column in data:
    before = raw[column].astype('string').fillna('<missing>')
    after = data[column].astype('string').fillna('<missing>')
    for record_id in data.index[before.ne(after)]:
        changes.append([record_id, column, raw.at[record_id, column], data.at[record_id, column]])
save_table(pd.DataFrame(changes, columns=['record_id', 'column', 'original', 'cleaned']), 'cleaning_log')
quality = pd.DataFrame({
    'raw_blank_or_marker': raw.isin(['', 'NA', 'Na', 'N/A', 'nan', 'NULL', '-']).sum(),
    'missing_after_cleaning': data.isna().sum(),
    'invalid_numeric_values': pd.Series(invalid_counts),
}).fillna(0).astype(int)
save_table(quality, 'data_quality', index=True)

missing_target = int(data['Price'].isna().sum())
data = data.dropna(subset=['Price'])
duplicate_count = int(data.duplicated().sum())
data = data.drop_duplicates()
save_table(data, 'cleaned_data', index=True)
print(f'Original shape: {raw.shape}; cleaned shape: {data.shape}')
print(f'Missing targets removed: {missing_target}; exact duplicates removed: {duplicate_count}')
print(quality.to_string())


# %% Dataset definitions and example records
definitions = {
    'Model': 'Car brand and model; shortened labels are preserved from the PDF',
    'Year': 'Manufacturing year', 'Fuel_Type': 'Fuel type',
    'Transmission': 'Transmission type', 'DoorsNum': 'Number of doors',
    'Condition': 'Overall condition', 'Color': 'Exterior colour',
    'Cruise': 'Cruise control', 'Leather_Seats': 'Leather seats',
    'Heated_Seats': 'Heated seats', 'Navigation': 'Navigation system',
    'Owners': 'Number of previous owners', 'Insurance': 'Insurance coverage',
    'Service_History': 'Service history', 'Safety': 'Safety rating; Unrated is a separate category',
    'Premium_Sound': 'Premium sound system', 'Multimedia': 'Multimedia system',
    'Bluetooth': 'Bluetooth connectivity', 'Wheel': 'Wheel type', 'Sunroof': 'Sunroof',
    'Warranty': 'Warranty duration in months', 'TAge': 'Tire age, not vehicle age',
    'Price': 'Car price; currency is not supplied', 'Cylinder_Numbers': 'Number of cylinders',
    'Credit_History': 'Previous owner credit history; scale is not explained',
    'Engine_Size': 'Engine size; unit not supplied', 'Weight': 'Car weight; unit not supplied',
    'carlength': 'Car length; unit not supplied', 'carwidth': 'Car width; unit not supplied',
    'Monthly_Mileage': 'Average monthly mileage; distance unit not confirmed',
    'peakrpm': 'Peak engine rpm', 'Estimated_Mileage': 'Estimated annual mileage',
}
dictionary = pd.DataFrame([
    {'variable': column, 'definition': definitions[column],
     'type': 'numeric' if column in numeric_columns else 'categorical',
     'role': 'target' if column == 'Price' else 'candidate predictor'}
    for column in data
])
save_table(dictionary, 'variable_dictionary')
for record_id, row in data.head(2).iterrows():
    print(f"Record {record_id}: a {int(row['Year'])} {row['Model']} with "
          f"{row['Fuel_Type']} fuel, {row['Transmission']} transmission and "
          f"{row['Condition']} condition. Its recorded price is {row['Price']:,.2f}.")


# %% Reserve the test set
X = data.drop(columns='Price')
y = data['Price']
groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
train_position, test_position = next(splitter.split(X, y, groups))
X_train, X_test = X.iloc[train_position].copy(), X.iloc[test_position].copy()
y_train, y_test = y.iloc[train_position], y.iloc[test_position]
train_groups = groups[train_position]
assert set(train_groups).isdisjoint(set(groups[test_position]))
cv = list(GroupKFold(n_splits=5).split(X_train, y_train, train_groups))
save_table(pd.DataFrame({'record_id': X.index,
                        'partition': np.where(X.index.isin(X_train.index), 'train', 'test')}),
           'data_partitions')
print(f'Training records: {len(X_train)}; test records: {len(X_test)}')

train_data = X_train.join(y_train)
save_table(train_data.describe().T, 'training_numeric_summary', index=True)
save_table(train_data.describe(include='object').T, 'training_category_summary', index=True)
outliers = []
for column in train_data.select_dtypes(include='number'):
    values = train_data[column].dropna()
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers.append([column, low, high, int(((values < low) | (values > high)).sum())])
save_table(pd.DataFrame(outliers, columns=['variable', 'lower_fence', 'upper_fence', 'flagged_count']),
           'training_outliers')


# %% Select ten original predictors inside each training fold
def make_preprocessor():
    numbers = Pipeline([
        ('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scale', StandardScaler()),
    ])
    categories = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer([
        ('numeric', numbers, make_column_selector(dtype_include=np.number)),
        ('categorical', categories, make_column_selector(dtype_exclude=np.number)),
    ])


class SelectTen(BaseEstimator, TransformerMixin):
    def __init__(self, n_features=10, random_state=42):
        self.n_features = n_features
        self.random_state = random_state

    def fit(self, X, y):
        candidates = X.drop(columns=['Estimated_Mileage'], errors='ignore')
        self.preprocessor_ = make_preprocessor()
        values = self.preprocessor_.fit_transform(candidates)
        forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                       random_state=self.random_state, n_jobs=1)
        forest.fit(values, y)
        numeric = candidates.select_dtypes(include='number').columns.tolist()
        categorical = candidates.select_dtypes(exclude='number').columns.tolist()
        owners = numeric.copy()
        if categorical:
            encoder = self.preprocessor_.named_transformers_['categorical'].named_steps['encode']
            for column, levels in zip(categorical, encoder.categories_):
                owners.extend([column] * len(levels))
        self.importances_ = (pd.Series(forest.feature_importances_, index=owners)
                             .groupby(level=0).sum().sort_values(ascending=False))
        self.selected_ = self.importances_.head(self.n_features).index.tolist()
        assert len(self.selected_) == self.n_features
        return self

    def transform(self, X):
        return X.loc[:, self.selected_].copy()


class EngineerFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, enabled=False, reference_year=2024):
        self.enabled = enabled
        self.reference_year = reference_year

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = X.copy()
        if self.enabled:
            if 'Year' in result:
                result['Year'] = self.reference_year - result['Year']
            if 'Monthly_Mileage' in result:
                result['Monthly_Mileage'] = np.log1p(result['Monthly_Mileage'])
        return result


def make_model(regressor):
    return Pipeline([
        ('select', SelectTen()),
        ('engineer', EngineerFeatures()),
        ('prepare', make_preprocessor()),
        ('model', regressor),
    ])


selector = SelectTen().fit(X_train, y_train)
selected = selector.selected_
ranking = selector.importances_.rename_axis('predictor').reset_index(name='importance')
ranking['selected'] = ranking['predictor'].isin(selected)
save_table(ranking, 'feature_ranking')
dictionary['selected'] = dictionary['variable'].isin(selected)
save_table(dictionary, 'variable_dictionary')
print('Selected predictors:', ', '.join(selected))
plt.figure(figsize=(8, 5))
sns.barplot(data=ranking.head(15), x='importance', y='predictor', color='steelblue')
plt.title('Training forest importance by original predictor')
save_plot('feature_selection')


# %% Visualize the target and all ten predictors using training data
for column in ['Price'] + selected:
    series = train_data[column]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if pd.api.types.is_numeric_dtype(series):
        sns.histplot(series.dropna(), bins=25, ax=axes[0])
        sns.boxplot(x=series, ax=axes[1])
        axes[0].set_title(f'{column}: distribution')
        axes[1].set_title(f'Median {series.median():,.2f}; IQR {series.quantile(.75)-series.quantile(.25):,.2f}')
    else:
        counts = series.fillna('Missing').value_counts()
        sns.barplot(x=counts.values, y=counts.index, ax=axes[0], color='steelblue')
        axes[0].set_xlabel('Count')
        axes[0].set_title(f'{column}: category counts')
        axes[1].axis('off')
        axes[1].text(.05, .8, f'Observed categories: {series.nunique()}\n'
                     f'Missing: {series.isna().sum()}\nMode: {series.mode().iloc[0]}', va='top')
    save_plot(f'univariate_{column}')

for column in selected:
    plt.figure(figsize=(9, 5))
    if pd.api.types.is_numeric_dtype(train_data[column]):
        sns.scatterplot(data=train_data, x=column, y='Price', alpha=.35, s=20)
    else:
        order = train_data.groupby(column)['Price'].median().sort_values().index
        sns.boxplot(data=train_data, x=column, y='Price', order=order)
        plt.xticks(rotation=45, ha='right')
    plt.title(f'Price versus {column} (training data)')
    save_plot(f'price_vs_{column}')

correlation = train_data[['Price'] + selected].select_dtypes(include='number').corr()
plt.figure(figsize=(9, 7))
sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Numeric correlations in the training set')
save_plot('correlations')
save_table(correlation, 'numeric_correlations', index=True)


# %% Compare and tune models without using the test set
experiments = {
    'Median baseline': (DummyRegressor(strategy='median'), [{}]),
    'Ridge': (Ridge(), {
        'model__alpha': [0.1, 1, 10, 100],
        'engineer__enabled': [False, True],
    }),
    'Random forest': (RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=1), {
        'model__max_depth': [None, 12],
        'model__min_samples_leaf': [1, 4],
        'engineer__enabled': [False, True],
    }),
    'Gradient boosting': (GradientBoostingRegressor(random_state=SEED), {
        'model__n_estimators': [100, 200],
        'model__learning_rate': [.05, .1],
        'model__max_depth': [2, 3],
        'engineer__enabled': [False, True],
    }),
}
searches = {}
comparison = []
cv_details = []
for name, (regressor, parameters) in experiments.items():
    print(f'Fitting {name}...', flush=True)
    search = GridSearchCV(make_model(regressor), parameters, cv=cv,
                          scoring='neg_mean_absolute_error', n_jobs=2,
                          return_train_score=True, error_score='raise')
    search.fit(X_train, y_train)
    searches[name] = search
    scores = pd.DataFrame(search.cv_results_)
    scores.insert(0, 'model', name)
    cv_details.append(scores)
    comparison.append({
        'model': name, 'cv_mae': -search.best_score_,
        'cv_mae_std': scores.loc[search.best_index_, 'std_test_score'],
        'best_parameters': json.dumps(search.best_params_),
    })

comparison = pd.DataFrame(comparison).sort_values('cv_mae')
save_table(pd.concat(cv_details, ignore_index=True), 'all_cv_trials')
best_name = comparison.iloc[0]['model']
best_model = searches[best_name].best_estimator_
assert best_model.named_steps['select'].selected_ == selected
print(f'Model chosen by cross-validation: {best_name}')


# %% Evaluate the frozen models on the reserved test set
def metrics(actual, predicted):
    return {'MAE': mean_absolute_error(actual, predicted),
            'RMSE': np.sqrt(mean_squared_error(actual, predicted)),
            'R2': r2_score(actual, predicted)}


evaluations = []
for name, search in searches.items():
    fitted = search.best_estimator_
    result = {'model': name}
    for partition, features, target in [('train', X_train, y_train), ('test', X_test, y_test)]:
        result.update({f'{partition}_{key}': value for key, value in metrics(target, fitted.predict(features)).items()})
    result['selected_predictors'] = ', '.join(fitted.named_steps['select'].selected_)
    evaluations.append(result)

results = comparison.merge(pd.DataFrame(evaluations), on='model')
results['chosen_by_cv'] = results['model'].eq(best_name)
save_table(results, 'model_comparison')
print(results[['model', 'cv_mae', 'train_MAE', 'test_MAE', 'test_RMSE', 'test_R2']].to_string(index=False))

prediction = best_model.predict(X_test)
errors = pd.DataFrame({'actual_price': y_test, 'predicted_price': prediction}, index=y_test.index)
errors['error'] = errors['predicted_price'] - errors['actual_price']
errors['absolute_error'] = errors['error'].abs()
save_table(errors, 'test_predictions', index=True)
save_table(errors.nlargest(10, 'absolute_error').join(X_test[selected]), 'largest_test_errors', index=True)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.scatterplot(data=errors, x='actual_price', y='predicted_price', ax=axes[0], alpha=.5)
limits = [min(y_test.min(), prediction.min()), max(y_test.max(), prediction.max())]
axes[0].plot(limits, limits, 'r--')
axes[0].set_title('Actual and predicted price')
sns.scatterplot(data=errors, x='predicted_price', y='error', ax=axes[1], alpha=.5)
axes[1].axhline(0, color='red', linestyle='--')
axes[1].set_title('Prediction error versus predicted price')
sns.histplot(errors['error'], bins=25, ax=axes[2])
axes[2].set_title('Signed errors: positive means overprediction')
save_plot('test_diagnostics')

plt.figure(figsize=(9, 4))
sns.barplot(data=results, x='model', y='test_MAE', color='steelblue')
plt.ylabel('Test MAE in recorded price units')
plt.title('Final test comparison (model choice was already fixed by CV)')
save_plot('model_comparison')


# %% Interpretation and stakeholder error costs
importance = permutation_importance(best_model, X_test[selected], y_test,
                                    scoring='neg_mean_absolute_error',
                                    n_repeats=5, random_state=SEED, n_jobs=2)
importance_table = pd.DataFrame({'predictor': selected,
                                'mae_increase': importance.importances_mean,
                                'standard_deviation': importance.importances_std})
importance_table = importance_table.sort_values('mae_increase', ascending=False)
save_table(importance_table, 'test_permutation_importance')
plt.figure(figsize=(8, 5))
plt.barh(importance_table['predictor'], importance_table['mae_increase'],
         xerr=importance_table['standard_deviation'])
plt.xlabel('Increase in test MAE after shuffling the predictor')
plt.gca().invert_yaxis()
save_plot('test_permutation_importance')

costs = []
for stakeholder, over_cost, under_cost in [
    ('Symmetric reference', 1, 1),
    ('Buyer or purchasing dealer', 2, 1),
    ('Seller', 1, 2),
]:
    over = errors['error'].clip(lower=0)
    under = -errors['error'].clip(upper=0)
    costs.append({'scenario': stakeholder, 'overprediction_weight': over_cost,
                  'underprediction_weight': under_cost,
                  'mean_weighted_error': (over_cost * over + under_cost * under).mean()})
save_table(pd.DataFrame(costs), 'illustrative_error_costs')

segment_rows = []
for column in ['Condition', 'Fuel_Type']:
    segment = errors.join(X_test[[column]])
    for label, part in segment.groupby(column, dropna=False):
        segment_rows.append({'variable': column, 'category': label, 'count': len(part),
                             'MAE': part['absolute_error'].mean(), 'mean_error': part['error'].mean()})
save_table(pd.DataFrame(segment_rows), 'test_errors_by_segment')

rng = np.random.default_rng(SEED)
absolute_errors = errors['absolute_error'].to_numpy()
bootstrap = [rng.choice(absolute_errors, size=len(absolute_errors), replace=True).mean()
             for _ in range(2000)]
interval = np.quantile(bootstrap, [.025, .975])
summary = {
    'selected_model': best_name, 'selected_predictors': selected,
    'train_records': len(X_train), 'test_records': len(X_test),
    'test_metrics': metrics(y_test, prediction),
    'test_mae_bootstrap_95_percent_interval': interval.tolist(),
    'python': platform.python_version(), 'scikit_learn': sklearn.__version__,
    'notes': [
        'Model choice uses cross-validation, not test-set results.',
        'Feature selection, imputation and scaling are fitted inside each training fold.',
        'Estimated_Mileage is excluded from selection because it duplicates monthly mileage times 12.',
        'Exactly ten original predictors are selected; one-hot columns do not count as extra original predictors.',
        'Feature engineering replaces Year with age relative to an assumed 2024 snapshot and log-transforms monthly mileage.',
        'Grouped forest impurity importance can favour continuous or high-cardinality variables; test permutation importance is diagnostic only.',
        'IQR outliers are flagged, not automatically deleted. Invalid numeric cells are set missing and imputed within training folds.',
        'Doors restricted to 2 or 4 for this coursework; owners 0-10 and tire age 0-20 are explicit plausibility assumptions.',
        'The cost weights are illustrative assumptions, not measured financial losses.',
        'Bootstrap interval conditions on the fitted model and assumes independent test records.',
        'PDF-truncated labels and numeric precision cannot be restored. Currency and most measurement units are unspecified.',
        'The test partition represents a random held-out sample, not a future-year or external-market evaluation.',
    ],
}
(OUTPUT / 'run_summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print(f'Results and plots saved to {OUTPUT.resolve()}')
