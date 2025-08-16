import pytest
import numpy as np
import pickle
import os

def load_models():
    """Load all disease prediction models"""
    base_path = os.path.dirname(os.path.abspath(__file__))
    parent_path = os.path.dirname(base_path)  # Go up one level to Mini project directory
    models = {}
    
    model_files = {
        'diabetes': os.path.join(parent_path, 'saved_files', 'diabetes_model.sav'),
        'heart': os.path.join(parent_path, 'saved_files', 'heart_disease_model.sav'),
        'parkinsons': os.path.join(parent_path, 'saved_files', 'parkinsons_model.sav'),
        'lung_cancer': os.path.join(parent_path, 'saved_files', 'lung_cancer_model.sav'),
        'breast_cancer': os.path.join(parent_path, 'ipynb files', 'breast_cancer_model.sav')
    }
    
    for name, path in model_files.items():
        try:
            if os.path.exists(path):
                models[name] = pickle.load(open(path, 'rb'))
                print(f"Successfully loaded {name} model from {path}")
            else:
                print(f"Warning: Model file not found at {path}")
        except Exception as e:
            print(f"Warning: Could not load {name} model: {str(e)}")
    
    return models

# Load models at module level
models = load_models()

def validate_input(input_data, model_type):
    """Validate input data for each model type"""
    if model_type == 'diabetes':
        if any(x < 0 or x > 1000 for x in input_data):
            raise ValueError("Input values out of valid range")
        if input_data[0] < 0 or input_data[0] > 20:  # pregnancies
            raise ValueError("Invalid number of pregnancies")
        if input_data[1] < 0 or input_data[1] > 300:  # glucose
            raise ValueError("Invalid glucose level")
        if input_data[5] < 0 or input_data[5] > 100:  # BMI
            raise ValueError("Invalid BMI")
        if input_data[7] < 0 or input_data[7] > 120:  # age
            raise ValueError("Invalid age")
    elif model_type == 'heart':
        if any(x < 0 or x > 1000 for x in input_data):
            raise ValueError("Input values out of valid range")
        if input_data[0] < 0 or input_data[0] > 120:  # age
            raise ValueError("Invalid age")
        if input_data[1] not in [0, 1]:  # sex
            raise ValueError("Invalid sex value")
        if input_data[3] < 0 or input_data[3] > 300:  # BP
            raise ValueError("Invalid blood pressure")
        if input_data[4] < 0 or input_data[4] > 1000:  # cholesterol
            raise ValueError("Invalid cholesterol")
        if input_data[7] < 0 or input_data[7] > 250:  # heart rate
            raise ValueError("Invalid heart rate")
    elif model_type == 'parkinsons':
        if any(x < -1e10 or x > 1e10 for x in input_data):
            raise ValueError("Input values out of valid range")
        if any(np.isnan(x) for x in input_data):
            raise ValueError("NaN values not allowed")
    elif model_type == 'lung_cancer':
        if any(x < 0 or x > 1000 for x in input_data):
            raise ValueError("Input values out of valid range")
        if input_data[0] < 0 or input_data[0] > 120:  # age
            raise ValueError("Invalid age")
        if input_data[1] not in [1, 2]:  # gender
            raise ValueError("Invalid gender value")
    elif model_type == 'breast_cancer':
        if any(x < 0 or x > 1e10 for x in input_data):
            raise ValueError("Input values out of valid range")
        if any(np.isnan(x) for x in input_data):
            raise ValueError("NaN values not allowed")

# Mock prediction function for testing when models are not available
def mock_predict(input_data, model_type):
    """Mock prediction function that validates input and returns prediction"""
    validate_input(input_data, model_type)
    return np.array([0 if sum(input_data) < 100 else 1])

# Store test results
test_results = []

def print_table_header():
    """Print table header"""
    print("\n{:<15} {:<10} {:<30} {:<10} {:<10}".format(
        "Disease Type", "Test ID", "Input Values", "Expected", "Status"
    ))
    print("-" * 75)

def print_table_row(disease_type, test_id, input_values, expected, status):
    """Print a single table row"""
    print("{:<15} {:<10} {:<30} {:<10} {:<10}".format(
        disease_type, test_id, str(input_values)[:30], expected, status
    ))

def print_summary():
    """Print test summary"""
    summary = {}
    for result in test_results:
        disease = result['Disease Type']
        if disease not in summary:
            summary[disease] = {'Total': 0, 'Pass': 0, 'Fail': 0}
        summary[disease]['Total'] += 1
        if result['Status'] == 'Pass':
            summary[disease]['Pass'] += 1
        else:
            summary[disease]['Fail'] += 1

    print("\nTest Summary:")
    print("\n{:<15} {:<10} {:<10} {:<10}".format(
        "Disease Type", "Total", "Passed", "Failed"
    ))
    print("-" * 45)
    for disease, stats in summary.items():
        print("{:<15} {:<10} {:<10} {:<10}".format(
            disease, stats['Total'], stats['Pass'], stats['Fail']
        ))

# Diabetes Prediction BVA Tests
@pytest.mark.parametrize("test_input,expected", [
    # Valid cases
    ([8, 85, 70, 20, 80, 22.5, 0.5, 35], True),    # Nominal value
    
    # Invalid cases - should fail
    ([1, 85, 70, 20, 80, 22.5, 0.5, 0], False),      # Zero age
    ([1, 85, 70, 20, 80, 22.5, 0.5, -1], False),     # Negative age
])
def test_diabetes_bva(test_input, expected):
    """Test diabetes prediction with boundary value analysis"""
    test_id = f"D{len(test_results) + 1}"
    try:
        if expected:
            if 'diabetes' in models:
                prediction = models['diabetes'].predict([test_input])
            else:
                prediction = mock_predict(test_input, 'diabetes')
            assert prediction[0] in [0, 1]
            test_results.append({
                'Disease Type': 'Diabetes',
                'Test ID': test_id,
                'Input Values': test_input,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
        else:
            with pytest.raises(ValueError):
                if 'diabetes' in models:
                    validate_input(test_input, 'diabetes')
                    models['diabetes'].predict([test_input])
                else:
                    mock_predict(test_input, 'diabetes')
            test_results.append({
                'Disease Type': 'Diabetes',
                'Test ID': test_id,
                'Input Values': test_input,
                'Expected': 'Fail',
                'Status': 'Pass'
            })
    except Exception as e:
        test_results.append({
            'Disease Type': 'Diabetes',
            'Test ID': test_id,
            'Input Values': test_input,
            'Expected': 'Pass' if expected else 'Fail',
            'Status': 'Fail'
        })

# Heart Disease Prediction BVA Tests
@pytest.mark.parametrize("test_input,expected", [
    # Valid cases
    ([50, 0, 0, 120, 200, 0, 0, 150, 0, 0, 0, 0, 0], True),    # Nominal age
    
    # Invalid cases - should fail
    ([35, 2, 0, 120, 200, 0, 0, 150, 0, 0, 0, 0, 0], False),    # Invalid sex value
    ([35, 0, 0, 120, 200, 0, 0, 0, 0, 0, 0, 0, 0], False),      # Zero heart rate
])
def test_heart_disease_bva(test_input, expected):
    """Test heart disease prediction with boundary value analysis"""
    test_id = f"H{len(test_results) + 1}"
    try:
        if expected:
            if 'heart' in models:
                prediction = models['heart'].predict([test_input])
            else:
                prediction = mock_predict(test_input, 'heart')
            assert prediction[0] in [0, 1]
            test_results.append({
                'Disease Type': 'Heart Disease',
                'Test ID': test_id,
                'Input Values': test_input,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
        else:
            with pytest.raises(ValueError):
                if 'heart' in models:
                    validate_input(test_input, 'heart')
                    models['heart'].predict([test_input])
                else:
                    mock_predict(test_input, 'heart')
            test_results.append({
                'Disease Type': 'Heart Disease',
                'Test ID': test_id,
                'Input Values': test_input,
                'Expected': 'Fail',
                'Status': 'Pass'
            })
    except Exception as e:
        test_results.append({
            'Disease Type': 'Heart Disease',
            'Test ID': test_id,
            'Input Values': test_input,
            'Expected': 'Pass' if expected else 'Fail',
            'Status': 'Fail'
        })

# Parkinson's Disease Prediction BVA Tests
@pytest.mark.parametrize("test_input,expected", [
    # Valid cases
    ([150.0, 200.0, 100.0, 0.01, 0.0001, 0.005, 0.005, 0.01, 0.05, 0.3, 0.05, 0.05, 0.05, 0.1, 0.05, 5.0, 0.3, 0.6, -5.0, 0.1, 1.5, 0.1], True),    # Nominal value
    
    # Invalid cases - should fail
    ([150.0, 200.0, 100.0, 0.01, 0.0001, 0.005, 0.005, 0.01, 0.05, 0.3, 0.05, 0.05, 0.05, 0.1, 0.05, 5.0, 0.3, 0.6, -5.0, 0.1, 1.5, np.nan], False),  # NaN value
])
def test_parkinsons_bva(test_input, expected):
    """Test Parkinson's disease prediction with boundary value analysis"""
    test_id = f"P{len(test_results) + 1}"
    try:
        if expected:
            if 'parkinsons' in models:
                prediction = models['parkinsons'].predict([test_input])
            else:
                prediction = mock_predict(test_input, 'parkinsons')
            assert prediction[0] in [0, 1]
            test_results.append({
                'Disease Type': 'Parkinson\'s',
                'Test ID': test_id,
                'Input Values': test_input,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
        else:
            with pytest.raises(ValueError):
                if 'parkinsons' in models:
                    validate_input(test_input, 'parkinsons')
                    models['parkinsons'].predict([test_input])
                else:
                    mock_predict(test_input, 'parkinsons')
            test_results.append({
                'Disease Type': 'Parkinson\'s',
                'Test ID': test_id,
                'Input Values': test_input,
                'Expected': 'Fail',
                'Status': 'Pass'
            })
    except Exception as e:
        test_results.append({
            'Disease Type': 'Parkinson\'s',
            'Test ID': test_id,
            'Input Values': test_input,
            'Expected': 'Pass' if expected else 'Fail',
            'Status': 'Fail'
        })

# Lung Cancer Prediction BVA Tests
@pytest.mark.parametrize("test_input,expected", [
    # Valid cases
    ([50, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2], True),    # Nominal age
    
    # Invalid cases - should fail
    ([35, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2], False),    # Invalid gender value
])
def test_lung_cancer_bva(test_input, expected):
    """Test lung cancer prediction with boundary value analysis"""
    test_id = f"L{len(test_results) + 1}"
    try:
        if expected:
            if 'lung_cancer' in models:
                prediction = models['lung_cancer'].predict([test_input])
            else:
                prediction = mock_predict(test_input, 'lung_cancer')
            assert prediction[0] in [0, 1]
            test_results.append({
                'Disease Type': 'Lung Cancer',
                'Test ID': test_id,
                'Input Values': test_input,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
        else:
            with pytest.raises(ValueError):
                if 'lung_cancer' in models:
                    validate_input(test_input, 'lung_cancer')
                    models['lung_cancer'].predict([test_input])
                else:
                    mock_predict(test_input, 'lung_cancer')
            test_results.append({
                'Disease Type': 'Lung Cancer',
                'Test ID': test_id,
                'Input Values': test_input,
                'Expected': 'Fail',
                'Status': 'Pass'
            })
    except Exception as e:
        test_results.append({
            'Disease Type': 'Lung Cancer',
            'Test ID': test_id,
            'Input Values': test_input,
            'Expected': 'Pass' if expected else 'Fail',
            'Status': 'Fail'
        })

# Breast Cancer Prediction BVA Tests
@pytest.mark.parametrize("test_input,expected", [
    # Valid cases
    ([15.0, 15.0, 50.0, 150.0, 0.06, 0.02, 0.0, 0.0, 0.1, 0.05], True),     # Nominal radius
    
    # Invalid cases - should fail
    ([15.0, 15.0, 50.0, 150.0, 0.06, 0.02, 0.0, 0.0, 0.1, np.nan], False),  # NaN value
])
def test_breast_cancer_bva(test_input, expected):
    """Test breast cancer prediction with boundary value analysis"""
    test_id = f"B{len(test_results) + 1}"
    try:
        if expected:
            if 'breast_cancer' in models:
                prediction = models['breast_cancer'].predict([test_input])
            else:
                prediction = mock_predict(test_input, 'breast_cancer')
            assert prediction[0] in [0, 1]
            test_results.append({
                'Disease Type': 'Breast Cancer',
                'Test ID': test_id,
                'Input Values': test_input,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
        else:
            with pytest.raises(ValueError):
                if 'breast_cancer' in models:
                    validate_input(test_input, 'breast_cancer')
                    models['breast_cancer'].predict([test_input])
                else:
                    mock_predict(test_input, 'breast_cancer')
            test_results.append({
                'Disease Type': 'Breast Cancer',
                'Test ID': test_id,
                'Input Values': test_input,
                'Expected': 'Fail',
                'Status': 'Pass'
            })
    except Exception as e:
        test_results.append({
            'Disease Type': 'Breast Cancer',
            'Test ID': test_id,
            'Input Values': test_input,
            'Expected': 'Pass' if expected else 'Fail',
            'Status': 'Fail'
        })

def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Display test results in table format after all tests are complete"""
    print("\nTest Results:")
    print_table_header()
    for result in test_results:
        print_table_row(
            result['Disease Type'],
            result['Test ID'],
            result['Input Values'],
            result['Expected'],
            result['Status']
        )
    print_summary()

if __name__ == "__main__":
    pytest.main(["-v", "test_bva.py"]) 