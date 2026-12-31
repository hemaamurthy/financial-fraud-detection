"""
Flask Application for Fraud Detection
Provides REST API and web interface for fraud detection.
"""

import os
import io
import pandas as pd
from flask import Flask, render_template, request, jsonify
from model import get_detector, FraudDetector

app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size

# Initialize detector
detector = get_detector()


@app.route('/')
def index():
    """Render the main page."""
    models_available = list(detector.models.keys()) if detector.is_trained else []
    return render_template('index.html', 
                         models_available=models_available,
                         is_trained=detector.is_trained)


@app.route('/api/train', methods=['POST'])
def train_models():
    """Train all fraud detection models."""
    try:
        results = detector.train()
        detector.save_models()
        return jsonify({
            'success': True,
            'message': 'Models trained and saved successfully',
            'results': results
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/load', methods=['POST'])
def load_models():
    """Load pre-trained models."""
    try:
        detector.load_models()
        return jsonify({
            'success': True,
            'message': f'Loaded {len(detector.models)} models',
            'models': list(detector.models.keys())
        })
    except FileNotFoundError as e:
        return jsonify({
            'success': False,
            'error': 'No saved models found. Please train models first.'
        }), 404
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict fraud for a transaction."""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No data provided'
            }), 400

        model_name = data.pop('model', 'random_forest')
        
        # Handle the transaction data
        transaction = data.get('transaction', data)
        
        result = detector.predict(transaction, model_name=model_name)
        
        return jsonify({
            'success': True,
            'prediction': result
        })
    except ValueError as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    """Predict fraud for multiple transactions."""
    try:
        data = request.get_json()
        
        if not data or 'transactions' not in data:
            return jsonify({
                'success': False,
                'error': 'No transactions provided'
            }), 400

        model_name = data.get('model', 'random_forest')
        transactions = data['transactions']
        
        results = []
        for i, transaction in enumerate(transactions):
            try:
                result = detector.predict(transaction, model_name=model_name)
                result['transaction_id'] = i
                results.append(result)
            except Exception as e:
                results.append({
                    'transaction_id': i,
                    'error': str(e)
                })
        
        fraud_count = sum(1 for r in results if r.get('is_fraud', False))
        
        return jsonify({
            'success': True,
            'total_transactions': len(transactions),
            'fraud_detected': fraud_count,
            'predictions': results
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/models', methods=['GET'])
def get_models():
    """Get available models and their status."""
    return jsonify({
        'success': True,
        'is_trained': detector.is_trained,
        'models': list(detector.models.keys()),
        'feature_count': len(detector.feature_names) if detector.feature_names else 0
    })


@app.route('/api/feature-importance', methods=['GET'])
def get_feature_importance():
    """Get feature importance for a model."""
    model_name = request.args.get('model', 'random_forest')
    top_n = int(request.args.get('top_n', 15))
    
    try:
        importance = detector.get_feature_importance(model_name, top_n)
        return jsonify({
            'success': True,
            'model': model_name,
            'feature_importance': importance
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/predict/compare', methods=['POST'])
def predict_compare():
    """Predict fraud using all models and compare results."""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No data provided'
            }), 400

        transaction = data.get('transaction', data)
        
        results = {}
        for model_name in detector.models.keys():
            try:
                result = detector.predict(transaction, model_name=model_name)
                results[model_name] = result
            except Exception as e:
                results[model_name] = {'error': str(e)}
        
        # Find the model with highest fraud probability
        max_prob = 0
        recommended_model = None
        for name, result in results.items():
            if 'fraud_probability' in result:
                if result['fraud_probability'] > max_prob:
                    max_prob = result['fraud_probability']
                    recommended_model = name
        
        # Calculate consensus
        fraud_votes = sum(1 for r in results.values() if r.get('is_fraud', False))
        total_models = len(results)
        
        return jsonify({
            'success': True,
            'comparison': results,
            'consensus': {
                'fraud_votes': fraud_votes,
                'total_models': total_models,
                'majority_fraud': fraud_votes > total_models / 2,
                'highest_probability': round(max_prob, 4),
                'highest_probability_model': recommended_model
            }
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/features', methods=['GET'])
def get_features():
    """Get the list of features used by the model."""
    if not detector.feature_names:
        return jsonify({
            'success': False,
            'error': 'Model not trained. Feature names not available.'
        }), 400
    
    return jsonify({
        'success': True,
        'features': detector.feature_names,
        'count': len(detector.feature_names)
    })


@app.route('/api/predict/csv', methods=['POST'])
def predict_csv():
    """Predict fraud for transactions from a CSV file."""
    try:
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No file provided'
            }), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            }), 400

        if not file.filename.endswith('.csv'):
            return jsonify({
                'success': False,
                'error': 'Only CSV files are supported'
            }), 400

        model_name = request.form.get('model', 'random_forest')
        compare_all = request.form.get('compare_all', 'false').lower() == 'true'

        # Read CSV file
        content = file.read().decode('utf-8')
        df = pd.read_csv(io.StringIO(content))
        
        print(f"Processing CSV with {len(df)} rows and {len(df.columns)} columns")

        # Check if this is test data format (has TransactionID but no isFraud)
        has_transaction_id = 'TransactionID' in df.columns
        
        results = []
        for idx, row in df.iterrows():
            transaction = row.to_dict()
            transaction_id = transaction.get('TransactionID', idx)
            
            try:
                if compare_all:
                    # Compare all models
                    model_results = {}
                    for mname in detector.models.keys():
                        try:
                            result = detector.predict(transaction, model_name=mname)
                            model_results[mname] = {
                                'is_fraud': result['is_fraud'],
                                'fraud_probability': result['fraud_probability'],
                                'risk_level': result['risk_level']
                            }
                        except Exception as e:
                            model_results[mname] = {'error': str(e)}
                    
                    # Calculate consensus
                    fraud_votes = sum(1 for r in model_results.values() if r.get('is_fraud', False))
                    avg_prob = sum(r.get('fraud_probability', 0) for r in model_results.values()) / len(model_results)
                    
                    results.append({
                        'transaction_id': transaction_id,
                        'row_index': idx,
                        'models': model_results,
                        'consensus_fraud_votes': fraud_votes,
                        'consensus_total_models': len(model_results),
                        'average_probability': round(avg_prob, 4),
                        'consensus_is_fraud': fraud_votes > len(model_results) / 2
                    })
                else:
                    # Single model prediction
                    result = detector.predict(transaction, model_name=model_name)
                    results.append({
                        'transaction_id': transaction_id,
                        'row_index': idx,
                        'is_fraud': result['is_fraud'],
                        'fraud_probability': result['fraud_probability'],
                        'risk_level': result['risk_level'],
                        'model_used': model_name
                    })
            except Exception as e:
                results.append({
                    'transaction_id': transaction_id,
                    'row_index': idx,
                    'error': str(e)
                })

        # Summary statistics
        if compare_all:
            fraud_count = sum(1 for r in results if r.get('consensus_is_fraud', False))
        else:
            fraud_count = sum(1 for r in results if r.get('is_fraud', False))
        
        error_count = sum(1 for r in results if 'error' in r)

        return jsonify({
            'success': True,
            'total_transactions': len(df),
            'fraud_detected': fraud_count,
            'errors': error_count,
            'fraud_rate': round(fraud_count / len(df) * 100, 2) if len(df) > 0 else 0,
            'model_used': 'all_models' if compare_all else model_name,
            'predictions': results
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'models_loaded': detector.is_trained
    })


# Error handlers
@app.errorhandler(404)
def not_found(e):
    if request.path.startswith('/api/'):
        return jsonify({'success': False, 'error': 'Endpoint not found'}), 404
    return render_template('index.html', error='Page not found'), 404


@app.errorhandler(500)
def server_error(e):
    if request.path.startswith('/api/'):
        return jsonify({'success': False, 'error': 'Internal server error'}), 500
    return render_template('index.html', error='Server error'), 500


if __name__ == '__main__':
    # Try to load pre-trained models on startup
    try:
        detector.load_models()
        print("Pre-trained models loaded successfully!")
    except FileNotFoundError:
        print("No pre-trained models found. Train models via /api/train endpoint.")
    except Exception as e:
        print(f"Error loading models: {e}")

    app.run(debug=True, host='0.0.0.0', port=5000)
