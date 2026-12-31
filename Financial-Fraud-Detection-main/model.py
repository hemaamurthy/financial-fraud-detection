"""
Fraud Detection Model Module
Provides training, loading, and prediction functionality for the Flask app.
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix,
)

warnings.filterwarnings('ignore')

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "ieee-fraud-detection")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Model files
MODEL_FILES = {
    'logistic_regression': 'logistic_regression.pkl',
    'random_forest': 'random_forest.pkl',
    'gradient_boosting': 'gradient_boosting.pkl',
    'isolation_forest': 'isolation_forest.pkl',
}


class FraudDetector:
    """Fraud Detection model wrapper for training and prediction."""

    def __init__(self):
        self.models = {}
        self.scaler = None
        self.imputer = None
        self.feature_names = None
        self.class_weight = None
        self.is_trained = False

    def load_data(self, sample_size=None):
        """Load and merge the IEEE-CIS Fraud Detection dataset.
        
        Args:
            sample_size: If specified, randomly sample this many rows (for memory efficiency)
        """
        train_tr_path = os.path.join(DATA_DIR, "train_transaction.csv")

        if not os.path.exists(train_tr_path):
            raise FileNotFoundError(
                f"Dataset not found at {train_tr_path}. "
                "Please place the IEEE-CIS files in data/ieee-fraud-detection/"
            )

        print("Loading dataset...")

        # If sample_size specified, sample rows while reading
        if sample_size:
            # Count total rows
            total_rows = sum(1 for _ in open(train_tr_path, encoding='utf-8')) - 1  # -1 for header
            skip_rows = max(1, total_rows // sample_size)
            
            # Read every Nth row to get approximately sample_size rows
            train_tr = pd.read_csv(
                train_tr_path, 
                skiprows=lambda x: x > 0 and x % skip_rows != 0,
                low_memory=False
            )
            print(f"Loaded {len(train_tr)} rows (sampled from {total_rows})")
        else:
            train_tr = pd.read_csv(train_tr_path, low_memory=False)

        # Skip identity merge to save memory - transactions have enough features
        return train_tr

    def preprocess_data(self, df, fit=True):
        """Preprocess the data for model training or prediction."""
        target_col = 'isFraud'
        id_col = 'TransactionID'

        if target_col in df.columns:
            y = df[target_col].astype(int)
        else:
            y = None

        # Select numeric features only
        X_num = df.drop(columns=[target_col], errors='ignore').select_dtypes(include=[np.number])
        if id_col in X_num.columns:
            X_num = X_num.drop(columns=[id_col])

        # Replace inf values
        X_num = X_num.replace([np.inf, -np.inf], np.nan)

        if fit:
            self.feature_names = list(X_num.columns)

            # Drop all-NaN columns
            all_nan_cols = X_num.columns[X_num.isna().all()].tolist()
            if all_nan_cols:
                X_num = X_num.drop(columns=all_nan_cols)
                self.feature_names = [c for c in self.feature_names if c not in all_nan_cols]

            # Fit imputer and scaler
            self.imputer = SimpleImputer(strategy='median')
            X_imputed = self.imputer.fit_transform(X_num).astype(np.float32)

            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X_imputed.copy())

            return X_imputed, X_scaled, y
        else:
            # For prediction, ensure same columns
            missing_cols = set(self.feature_names) - set(X_num.columns)
            for col in missing_cols:
                X_num[col] = np.nan
            X_num = X_num[self.feature_names]

            X_imputed = self.imputer.transform(X_num).astype(np.float32)
            X_scaled = self.scaler.transform(X_imputed.copy())

            return X_imputed, X_scaled, y

    def train(self, test_size=0.3, random_state=42, sample_size=100000):
        """Train all fraud detection models.
        
        Args:
            test_size: Fraction of data to use for testing
            random_state: Random seed for reproducibility
            sample_size: Number of samples to use (default 100K to avoid memory issues)
        """
        print("Loading data...")
        df = self.load_data(sample_size=sample_size)

        print("Preprocessing data...")
        X_tree, X_scaled, y = self.preprocess_data(df, fit=True)

        # Train-test split
        X_train_tree, X_test_tree, y_train, y_test = train_test_split(
            X_tree, y, test_size=test_size, random_state=random_state, stratify=y
        )
        X_train_scaled, X_test_scaled, _, _ = train_test_split(
            X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Compute class weights
        classes = np.unique(y_train)
        weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
        self.class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
        print(f"Class weights: {self.class_weight}")

        results = {}

        # 1. Logistic Regression
        print("Training Logistic Regression...")
        lr = LogisticRegression(
            solver='liblinear',
            class_weight=self.class_weight,
            max_iter=2000,
            random_state=random_state
        )
        lr.fit(X_train_scaled, y_train)
        self.models['logistic_regression'] = lr
        results['logistic_regression'] = self._evaluate(lr, X_test_scaled, y_test)

        # 2. Random Forest
        print("Training Random Forest...")
        rf = RandomForestClassifier(
            n_estimators=300,
            class_weight=self.class_weight,
            random_state=random_state,
            n_jobs=-1,
            max_features='sqrt',
        )
        rf.fit(X_train_tree, y_train)
        self.models['random_forest'] = rf
        results['random_forest'] = self._evaluate(rf, X_test_tree, y_test)

        # 3. Gradient Boosting
        print("Training Gradient Boosting...")
        gb = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=random_state,
        )
        sample_weight = compute_sample_weight(class_weight='balanced', y=y_train)
        gb.fit(X_train_tree, y_train, sample_weight=sample_weight)
        self.models['gradient_boosting'] = gb
        results['gradient_boosting'] = self._evaluate(gb, X_test_tree, y_test)

        # 4. Isolation Forest
        print("Training Isolation Forest...")
        contamination = float(y_train.mean())
        iso = IsolationForest(
            n_estimators=300,
            contamination=contamination,
            random_state=random_state,
            max_samples=1024,
        )
        iso.fit(X_train_tree)
        self.models['isolation_forest'] = iso
        results['isolation_forest'] = self._evaluate_isolation_forest(iso, X_test_tree, y_test)

        self.is_trained = True
        print("Training complete!")
        return results

    def _evaluate(self, model, X_test, y_test):
        """Evaluate a supervised model."""
        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test)[:, 1]
        return self._compute_metrics(y_test, y_pred, y_score)

    def _evaluate_isolation_forest(self, model, X_test, y_test):
        """Evaluate Isolation Forest."""
        y_pred = (model.predict(X_test) == -1).astype(int)
        y_score = -model.decision_function(X_test)
        return self._compute_metrics(y_test, y_pred, y_score)

    def _compute_metrics(self, y_true, y_pred, y_score):
        """Compute fraud detection metrics."""
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_true, y_score)
        pr_auc = average_precision_score(y_true, y_score)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        return {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4),
            'roc_auc': round(roc_auc, 4),
            'pr_auc': round(pr_auc, 4),
            'fpr': round(fpr, 6),
            'confusion_matrix': cm.tolist(),
        }

    def predict(self, transaction_data, model_name='random_forest'):
        """
        Predict fraud probability for a transaction.
        
        Args:
            transaction_data: dict or DataFrame with transaction features
            model_name: which model to use for prediction
            
        Returns:
            dict with prediction results
        """
        if not self.is_trained and not self.models:
            raise ValueError("Model not trained. Call train() or load_models() first.")

        if isinstance(transaction_data, dict):
            df = pd.DataFrame([transaction_data])
        else:
            df = transaction_data.copy()

        X_tree, X_scaled, _ = self.preprocess_data(df, fit=False)

        model = self.models.get(model_name)
        if model is None:
            raise ValueError(f"Model '{model_name}' not found. Available: {list(self.models.keys())}")

        if model_name == 'logistic_regression':
            X = X_scaled
        else:
            X = X_tree

        if model_name == 'isolation_forest':
            prediction = int(model.predict(X)[0] == -1)
            probability = float(-model.decision_function(X)[0])
            # Normalize probability to 0-1 range (approximate)
            probability = max(0, min(1, (probability + 0.5)))
        else:
            prediction = int(model.predict(X)[0])
            probability = float(model.predict_proba(X)[0, 1])

        return {
            'is_fraud': bool(prediction),
            'fraud_probability': round(probability, 4),
            'model_used': model_name,
            'risk_level': self._get_risk_level(probability),
        }

    def _get_risk_level(self, probability):
        """Categorize risk level based on fraud probability."""
        if probability < 0.3:
            return 'Low'
        elif probability < 0.6:
            return 'Medium'
        elif probability < 0.8:
            return 'High'
        else:
            return 'Critical'

    def save_models(self, path=None):
        """Save trained models to disk."""
        if path is None:
            path = MODELS_DIR

        os.makedirs(path, exist_ok=True)

        # Save models
        for name, model in self.models.items():
            model_path = os.path.join(path, MODEL_FILES[name])
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)

        # Save preprocessors and metadata
        meta = {
            'scaler': self.scaler,
            'imputer': self.imputer,
            'feature_names': self.feature_names,
            'class_weight': self.class_weight,
        }
        with open(os.path.join(path, 'metadata.pkl'), 'wb') as f:
            pickle.dump(meta, f)

        print(f"Models saved to {path}")

    def load_models(self, path=None):
        """Load trained models from disk."""
        if path is None:
            path = MODELS_DIR

        # Load metadata
        meta_path = os.path.join(path, 'metadata.pkl')
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Model metadata not found at {meta_path}")

        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)

        self.scaler = meta['scaler']
        self.imputer = meta['imputer']
        self.feature_names = meta['feature_names']
        self.class_weight = meta['class_weight']

        # Load models
        for name, filename in MODEL_FILES.items():
            model_path = os.path.join(path, filename)
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self.models[name] = pickle.load(f)

        self.is_trained = True
        print(f"Loaded {len(self.models)} models from {path}")

    def get_feature_importance(self, model_name='random_forest', top_n=15):
        """Get feature importance for a model."""
        model = self.models.get(model_name)
        if model is None:
            return []

        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            fi = sorted(
                zip(self.feature_names, importances),
                key=lambda x: x[1],
                reverse=True
            )[:top_n]
            return [{'feature': f, 'importance': round(i, 4)} for f, i in fi]

        return []


# Singleton instance for the Flask app
detector = FraudDetector()


def get_detector():
    """Get the fraud detector instance."""
    return detector
