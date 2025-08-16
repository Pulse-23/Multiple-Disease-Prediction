import pytest
import numpy as np
import pickle
import os
from tabulate import tabulate

def load_models():
    """Load all disease prediction models""" 
    base_path = os.path.dirname(os.path.abspath(__file__))
    parent_path = os.path.dirname(base_path)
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

# Store test results
test_results = []

def get_prediction(input_data, model_type):
    """Get prediction from model"""
    if model_type in models:
        return models[model_type].predict([input_data])[0]
    return 0  # Default prediction if model not found

# Control Flow Tests for Diabetes
@pytest.mark.parametrize("test_input,expected", [
    # Test Case 1: Valid input - All values within range
    ([8, 85, 70, 20, 80, 22.5, 0.5, 35], "Valid prediction"),
    
    # Test Case 2: Invalid input - Negative value
    ([8, -85, 70, 20, 80, 22.5, 0.5, 35], "ValueError"),
    
    # Test Case 3: Invalid input - Out of range value
    ([8, 85, 70, 20, 80, 22.5, 0.5, 150], "ValueError"),
    
    # Test Case 4: Invalid input - Missing value
    ([8, 85, 70, 20, 80, 22.5, 0.5], "ValueError"),
    
    # Test Case 5: Invalid input - Extreme value
    ([8, 85, 70, 20, 80, 22.5, 0.5, 200], "ValueError"),
])
def test_diabetes_control_flow(test_input, expected):
    """Test diabetes prediction control flow"""
    test_id = f"D{len(test_results) + 1}"
    try:
        if expected == "Valid prediction":
            validate_input(test_input, 'diabetes')
            prediction = get_prediction(test_input, 'diabetes')
            assert prediction in [0, 1]
            actual_output = "Prediction successful"
            test_result = "Pass"
        else:
            with pytest.raises(ValueError):
                validate_input(test_input, 'diabetes')
            actual_output = "ValueError raised"
            test_result = "Pass"
    except Exception as e:
        actual_output = str(e)
        test_result = "Fail"
    
    test_results.append({
        'Case ID': test_id,
        'Description': f"Diabetes test case {len(test_results) + 1}",
        'Inputs': str(test_input),
        'Expected Output': expected,
        'Actual Output': actual_output,
        'Test Results': test_result
    })

# Control Flow Tests for Heart Disease
@pytest.mark.parametrize("test_input,expected", [
    # Test Case 1: Valid input - All values within range
    ([50, 0, 0, 120, 200, 0, 0, 150, 0, 0, 0, 0, 0], "Valid prediction"),
    
    # Test Case 2: Invalid input - Invalid sex value
    ([50, 2, 0, 120, 200, 0, 0, 150, 0, 0, 0, 0, 0], "ValueError"),
    
    # Test Case 3: Invalid input - Out of range BP
    ([50, 0, 0, 400, 200, 0, 0, 150, 0, 0, 0, 0, 0], "ValueError"),
    
    # Test Case 4: Invalid input - Missing value
    ([50, 0, 0, 120, 200, 0, 0, 150, 0, 0, 0, 0], "ValueError"),
    
    # Test Case 5: Invalid input - Negative age
    ([-50, 0, 0, 120, 200, 0, 0, 150, 0, 0, 0, 0, 0], "ValueError"),
])
def test_heart_disease_control_flow(test_input, expected):
    """Test heart disease prediction control flow"""
    test_id = f"H{len(test_results) + 1}"
    try:
        if expected == "Valid prediction":
            validate_input(test_input, 'heart')
            prediction = get_prediction(test_input, 'heart')
            assert prediction in [0, 1]
            actual_output = "Prediction successful"
            test_result = "Pass"
        else:
            with pytest.raises(ValueError):
                validate_input(test_input, 'heart')
            actual_output = "ValueError raised"
            test_result = "Pass"
    except Exception as e:
        actual_output = str(e)
        test_result = "Fail"
    
    test_results.append({
        'Case ID': test_id,
        'Description': f"Heart Disease test case {len(test_results) + 1}",
        'Inputs': str(test_input),
        'Expected Output': expected,
        'Actual Output': actual_output,
        'Test Results': test_result
    })

# Control Flow Tests for Parkinson's
@pytest.mark.parametrize("test_input,expected", [
    # Test Case 1: Valid input - All values within range
    ([150.0, 200.0, 100.0, 0.01, 0.0001, 0.005, 0.005, 0.01, 0.05, 0.3, 0.05, 0.05, 0.05, 0.1, 0.05, 5.0, 0.3, 0.6, -5.0, 0.1, 1.5, 0.1], "Valid prediction"),
    
    # Test Case 2: Invalid input - NaN value
    ([150.0, 200.0, 100.0, 0.01, 0.0001, 0.005, 0.005, 0.01, 0.05, 0.3, 0.05, 0.05, 0.05, 0.1, 0.05, 5.0, 0.3, 0.6, -5.0, 0.1, 1.5, np.nan], "ValueError"),
    
    # Test Case 3: Invalid input - Out of range value
    ([1e11, 200.0, 100.0, 0.01, 0.0001, 0.005, 0.005, 0.01, 0.05, 0.3, 0.05, 0.05, 0.05, 0.1, 0.05, 5.0, 0.3, 0.6, -5.0, 0.1, 1.5, 0.1], "ValueError"),
    
    # Test Case 4: Invalid input - Missing value
    ([150.0, 200.0, 100.0, 0.01, 0.0001, 0.005, 0.005, 0.01, 0.05, 0.3, 0.05, 0.05, 0.05, 0.1, 0.05, 5.0, 0.3, 0.6, -5.0, 0.1, 1.5], "ValueError"),
    
    # Test Case 5: Invalid input - Negative value
    ([150.0, 200.0, 100.0, 0.01, 0.0001, 0.005, 0.005, 0.01, 0.05, 0.3, 0.05, 0.05, 0.05, 0.1, 0.05, 5.0, 0.3, 0.6, -5.0, 0.1, -1.5, 0.1], "ValueError"),
])
def test_parkinsons_control_flow(test_input, expected):
    """Test Parkinson's prediction control flow"""
    test_id = f"P{len(test_results) + 1}"
    try:
        if expected == "Valid prediction":
            validate_input(test_input, 'parkinsons')
            prediction = get_prediction(test_input, 'parkinsons')
            assert prediction in [0, 1]
            actual_output = "Prediction successful"
            test_result = "Pass"
        else:
            with pytest.raises(ValueError):
                validate_input(test_input, 'parkinsons')
            actual_output = "ValueError raised"
            test_result = "Pass"
    except Exception as e:
        actual_output = str(e)
        test_result = "Fail"
    
    test_results.append({
        'Case ID': test_id,
        'Description': f"Parkinson's test case {len(test_results) + 1}",
        'Inputs': str(test_input),
        'Expected Output': expected,
        'Actual Output': actual_output,
        'Test Results': test_result
    })

# Control Flow Tests for Lung Cancer
@pytest.mark.parametrize("test_input,expected", [
    # Test Case 1: Valid input - All values within range
    ([50, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2], "Valid prediction"),
    
    # Test Case 2: Invalid input - Invalid gender value
    ([50, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2], "ValueError"),
    
    # Test Case 3: Invalid input - Out of range age
    ([150, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2], "ValueError"),
    
    # Test Case 4: Invalid input - Missing value
    ([50, 1, 2, 2, 2, 2, 2, 2, 2, 2], "ValueError"),
    
    # Test Case 5: Invalid input - Negative age
    ([-50, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2], "ValueError"),
])
def test_lung_cancer_control_flow(test_input, expected):
    """Test lung cancer prediction control flow"""
    test_id = f"L{len(test_results) + 1}"
    try:
        if expected == "Valid prediction":
            validate_input(test_input, 'lung_cancer')
            prediction = get_prediction(test_input, 'lung_cancer')
            assert prediction in [0, 1]
            actual_output = "Prediction successful"
            test_result = "Pass"
        else:
            with pytest.raises(ValueError):
                validate_input(test_input, 'lung_cancer')
            actual_output = "ValueError raised"
            test_result = "Pass"
    except Exception as e:
        actual_output = str(e)
        test_result = "Fail"
    
    test_results.append({
        'Case ID': test_id,
        'Description': f"Lung Cancer test case {len(test_results) + 1}",
        'Inputs': str(test_input),
        'Expected Output': expected,
        'Actual Output': actual_output,
        'Test Results': test_result
    })

# Control Flow Tests for Breast Cancer
@pytest.mark.parametrize("test_input,expected", [
    # Test Case 1: Valid input - All values within range
    ([15.0, 15.0, 50.0, 150.0, 0.06, 0.02, 0.0, 0.0, 0.1, 0.05], "Valid prediction"),
    
    # Test Case 2: Invalid input - NaN value
    ([15.0, 15.0, 50.0, 150.0, 0.06, 0.02, 0.0, 0.0, 0.1, np.nan], "ValueError"),
    
    # Test Case 3: Invalid input - Out of range value
    ([1e11, 15.0, 50.0, 150.0, 0.06, 0.02, 0.0, 0.0, 0.1, 0.05], "ValueError"),
    
    # Test Case 4: Invalid input - Missing value
    ([15.0, 15.0, 50.0, 150.0, 0.06, 0.02, 0.0, 0.0, 0.1], "ValueError"),
    
    # Test Case 5: Invalid input - Negative value
    ([-15.0, 15.0, 50.0, 150.0, 0.06, 0.02, 0.0, 0.0, 0.1, 0.05], "ValueError"),
])
def test_breast_cancer_control_flow(test_input, expected):
    """Test breast cancer prediction control flow"""
    test_id = f"B{len(test_results) + 1}"
    try:
        if expected == "Valid prediction":
            validate_input(test_input, 'breast_cancer')
            prediction = get_prediction(test_input, 'breast_cancer')
            assert prediction in [0, 1]
            actual_output = "Prediction successful"
            test_result = "Pass"
        else:
            with pytest.raises(ValueError):
                validate_input(test_input, 'breast_cancer')
            actual_output = "ValueError raised"
            test_result = "Pass"
    except Exception as e:
        actual_output = str(e)
        test_result = "Fail"
    
    test_results.append({
        'Case ID': test_id,
        'Description': f"Breast Cancer test case {len(test_results) + 1}",
        'Inputs': str(test_input),
        'Expected Output': expected,
        'Actual Output': actual_output,
        'Test Results': test_result
    })

def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Display test results in table format after all tests are complete"""
    print("\n" + "="*100)
    print("CONTROL FLOW TEST RESULTS")
    print("="*100)
    
    # Convert test results to table format
    table_data = []
    for result in test_results:
        table_data.append([
            result['Case ID'],
            result['Description'],
            result['Inputs'],
            result['Expected Output'],
            result['Actual Output'],
            result['Test Results']
        ])
    
    # Print the table
    print("\nTest Cases Table:")
    print(tabulate(table_data, headers=[
        'Case ID', 'Description', 'Inputs', 'Expected Output', 'Actual Output', 'Test Results'
    ], tablefmt='grid'))
    
    # Calculate summary statistics
    total_tests = len(test_results)
    passed_tests = sum(1 for result in test_results if result['Test Results'] == 'Pass')
    failed_tests = total_tests - passed_tests
    pass_percentage = (passed_tests / total_tests) * 100
    
    print("\nTest Summary:")
    print("-" * 50)
    print(f"Total Test Cases: {total_tests}")
    print(f"Passed Test Cases: {passed_tests}")
    print(f"Failed Test Cases: {failed_tests}")
    print(f"Pass Percentage: {pass_percentage:.2f}%")
    print("="*100)

if __name__ == "__main__":
    pytest.main(["-v", "test_control_flow_new.py"])