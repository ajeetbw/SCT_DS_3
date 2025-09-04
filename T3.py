import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.impute import SimpleImputer
from ucimlrepo import fetch_ucirepo
import warnings
warnings.filterwarnings('ignore')

# Load the dataset using ucimlrepo
print("Loading Bank Marketing dataset from UCI repository...")
bank_marketing = fetch_ucirepo(id=222)

# Get features and target
X = bank_marketing.data.features
y = bank_marketing.data.targets

# Get dataset information
print("Dataset loaded successfully!")
print(f"Dataset shape: {X.shape}")
print(f"Target variable name: {bank_marketing.variables.iloc[-1, 0]}")
print(f"Number of features: {X.shape[1]}")
print(f"Number of samples: {X.shape[0]}")

# Display basic information
print("\nFirst 5 rows of features:")
print(X.head())

print("\nFirst 5 rows of target:")
print(y.head())

print("\nFeature names:")
print(X.columns.tolist())

print("\nTarget variable distribution:")
print(y['y'].value_counts())

# Combine features and target for easier processing
df = pd.concat([X, y], axis=1)

# Data Preprocessing
print("\nPreprocessing data...")

# Handle categorical variables
categorical_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 
                   'contact', 'month', 'day_of_week', 'poutcome']

# Encode categorical variables
label_encoders = {}
for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

# Encode target variable
df['y'] = df['y'].map({'yes': 1, 'no': 0})

# Check for missing values
print("\nMissing values in each column:")
print(df.isnull().sum())

# Handle missing values if any
if df.isnull().sum().sum() > 0:
    print("Handling missing values...")
    imputer = SimpleImputer(strategy='most_frequent')
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
else:
    df_imputed = df.copy()

# Separate features and target
X = df_imputed.drop('y', axis=1)
y = df_imputed['y']

# Convert feature names to list for plot_tree
feature_names_list = X.columns.tolist()

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                    random_state=42, stratify=y)

# Scale numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Build and train Decision Tree classifier
print("\nTraining Decision Tree Classifier...")

# Initial decision tree
dt_classifier = DecisionTreeClassifier(random_state=42, max_depth=5)
dt_classifier.fit(X_train_scaled, y_train)

# Make predictions
y_pred = dt_classifier.predict(X_test_scaled)

# Evaluate initial model
print("Initial Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Hyperparameter tuning using GridSearchCV
print("\nPerforming Hyperparameter Tuning...")
param_grid = {
    'max_depth': [3, 5, 7, 10, 15],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 5],
    'criterion': ['gini', 'entropy']
}

grid_search = GridSearchCV(DecisionTreeClassifier(random_state=42),
                          param_grid, 
                          cv=5, 
                          scoring='accuracy',
                          n_jobs=-1,
                          verbose=0)

grid_search.fit(X_train_scaled, y_train)

# Best parameters
print("Best parameters:", grid_search.best_params_)
print("Best cross-validation score:", grid_search.best_score_)

# Train final model with best parameters
best_dt = grid_search.best_estimator_
y_pred_best = best_dt.predict(X_test_scaled)

# Evaluate final model
print("\nFinal Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred_best))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best))

# Feature importance
feature_importance = pd.DataFrame({
    'feature': feature_names_list,
    'importance': best_dt.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10))

# Visualization
plt.figure(figsize=(20, 15))

# Confusion Matrix
plt.subplot(2, 2, 1)
cm = confusion_matrix(y_test, y_pred_best)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Purchase', 'Purchase'])
disp.plot(cmap='Blues', ax=plt.gca())
plt.title('Confusion Matrix - Decision Tree Classifier')

# Feature Importance Plot
plt.subplot(2, 2, 2)
top_features = feature_importance.head(10)
plt.barh(top_features['feature'], top_features['importance'], color='skyblue')
plt.title('Top 10 Feature Importance')
plt.xlabel('Importance Score')
plt.gca().invert_yaxis()

# Target variable distribution
plt.subplot(2, 2, 3)
purchase_counts = y.value_counts()
colors = ['lightcoral', 'lightgreen']
plt.pie(purchase_counts, labels=['No Purchase', 'Purchase'], autopct='%1.1f%%', 
        colors=colors, startangle=90)
plt.title('Target Variable Distribution')

# Decision Tree Visualization (simplified) - FIXED THE ERROR HERE
plt.subplot(2, 2, 4)
plot_tree(best_dt, max_depth=3, feature_names=feature_names_list,  # Now using list instead of Index
          class_names=['No Purchase', 'Purchase'], filled=True, rounded=True,
          proportion=True, precision=2)
plt.title('Decision Tree Structure (First 3 Levels)')

plt.tight_layout()
plt.show()

# Additional insights and analysis
print("\n" + "="*50)
print("ADDITIONAL INSIGHTS AND ANALYSIS")
print("="*50)

print(f"\nDataset Information:")
print(f"Total samples: {len(df)}")
print(f"Positive cases (purchases): {y.sum()} ({y.mean()*100:.2f}%)")
print(f"Negative cases (no purchases): {len(y) - y.sum()} ({100 - y.mean()*100:.2f}%)")

print(f"\nModel Performance Summary:")
print(f"Best Accuracy: {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Best Parameters: {grid_search.best_params_}")

print(f"\nKey Influential Features:")
for i, (_, row) in enumerate(feature_importance.head(5).iterrows(), 1):
    print(f"{i}. {row['feature']}: {row['importance']:.4f}")

# Business insights
print(f"\nBusiness Insights:")
print("1. The model can help identify customers most likely to purchase")
print("2. Marketing campaigns can be targeted based on key features")
print("3. Resource allocation can be optimized using prediction results")

# Save the model and preprocessing objects
import joblib
import os

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

joblib.dump(best_dt, 'models/bank_marketing_decision_tree.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(label_encoders, 'models/label_encoders.pkl')

print("\nModel and preprocessing objects saved in 'models/' directory:")
print("- bank_marketing_decision_tree.pkl (trained model)")
print("- scaler.pkl (feature scaler)")
print("- label_encoders.pkl (categorical encoders)")

# Create prediction function for demonstration
def predict_customer_purchase(customer_data):
    """
    Predict whether a customer will purchase based on their data
    """
    # Load saved objects
    model = joblib.load('models/bank_marketing_decision_tree.pkl')
    scaler = joblib.load('models/scaler.pkl')
    label_encoders = joblib.load('models/label_encoders.pkl')
    
    # Preprocess the input data
    processed_data = customer_data.copy()
    
    # Encode categorical variables
    for col, le in label_encoders.items():
        if col in processed_data.columns:
            processed_data[col] = le.transform([processed_data[col]])[0]
    
    # Scale the features
    scaled_data = scaler.transform([processed_data])
    
    # Make prediction
    prediction = model.predict(scaled_data)[0]
    probability = model.predict_proba(scaled_data)[0]
    
    return {
        'prediction': 'Purchase' if prediction == 1 else 'No Purchase',
        'probability': probability[1] if prediction == 1 else probability[0],
        'confidence': f"{max(probability)*100:.2f}%"
    }

print("\nPrediction function ready to use!")
print("Example usage: predict_customer_purchase(customer_data_dict)")

# Example of how to create sample customer data for prediction
print("\nExample customer data structure:")
sample_customer = {
    'age': 30,
    'job': 'admin.',
    'marital': 'married',
    'education': 'university.degree',
    'default': 'no',
    'balance': 1000,
    'housing': 'yes',
    'loan': 'no',
    'contact': 'cellular',
    'day_of_week': 'mon',
    'month': 'may',
    'duration': 300,
    'campaign': 2,
    'pdays': -1,
    'previous': 0,
    'poutcome': 'unknown'
}

print(sample_customer)