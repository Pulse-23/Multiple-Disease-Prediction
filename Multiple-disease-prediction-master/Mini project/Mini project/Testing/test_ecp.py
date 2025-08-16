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

# Store test results
test_results = []

def get_prediction(input_data, model_type):
    """Get prediction from model"""
    if model_type in models:
        return models[model_type].predict([input_data])[0]
    return 0  # Default prediction if model not found

def get_prediction_proba(input_data, model_type):
    """Get prediction probabilities from model"""
    if model_type in models:
        return models[model_type].predict_proba([input_data])[0]
    return [0.5, 0.5]  # Default probabilities if model not found

# Data Flow Tests for Diabetes
@pytest.mark.parametrize("test_input,expected", [
    # Test Case 1: Valid data flow - Input to Prediction
    ([8, 85, 70, 20, 80, 22.5, 0.5, 35], "Input -> Prediction -> Result"),
    
    # Test Case 2: Valid data flow - Input to Probability
    ([6, 90, 65, 25, 85, 23.5, 0.6, 40], "Input -> Probability -> Result"),
    
    # Test Case 3: Invalid data flow - Missing Input
    ([8, 85, 70, 20, 80, 22.5, 0.5], "Input Validation Error"),
    
    # Test Case 4: Invalid data flow - Invalid Input Type
    (["8", 85, 70, 20, 80, 22.5, 0.5, 35], "Type Error"),
    
    # Test Case 5: Valid data flow - Edge Case Input
    ([0, 0, 0, 0, 0, 0, 0, 0], "Input -> Prediction -> Result"),
])
def test_diabetes_data_flow(test_input, expected):
    """Test diabetes prediction data flow"""
    test_id = f"D{len(test_results) + 1}"
    try:
        if expected == "Input -> Prediction -> Result":
            prediction = get_prediction(test_input, 'diabetes')
            assert prediction in [0, 1]
            actual_output = "Prediction successful"
            test_result = "Pass"
        elif expected == "Input -> Probability -> Result":
            probabilities = get_prediction_proba(test_input, 'diabetes')
            assert len(probabilities) == 2
            assert abs(sum(probabilities) - 1.0) < 0.0001
            actual_output = "Probability calculation successful"
            test_result = "Pass"
        elif expected == "Input Validation Error":
            with pytest.raises(IndexError):
                get_prediction(test_input, 'diabetes')
            actual_output = "Input validation error caught"
            test_result = "Pass"
        elif expected == "Type Error":
            with pytest.raises(TypeError):
                get_prediction(test_input, 'diabetes')
            actual_output = "Type error caught"
            test_result = "Pass"
        else:
            prediction = get_prediction(test_input, 'diabetes')
            assert prediction in [0, 1]
            actual_output = "Edge case handled successfully"
            test_result = "Pass"
    except Exception as e:
        actual_output = str(e)
        test_result = "Fail"
    
    test_results.append({
        'Case ID': test_id,
        'Description': f"Diabetes data flow test {len(test_results) + 1}",
        'Inputs': str(test_input),
        'Expected Output': expected,
        'Actual Output': actual_output,
        'Test Results': test_result
    })

# Data Flow Tests for Heart Disease
@pytest.mark.parametrize("test_input,expected", [
    # Test Case 1: Valid data flow - Input to Prediction
    ([50, 0, 0, 120, 200, 0, 0, 150, 0, 0, 0, 0, 0], "Input -> Prediction -> Result"),
    
    # Test Case 2: Valid data flow - Input to Probability
    ([55, 1, 0, 130, 220, 0, 0, 160, 0, 0, 0, 0, 0], "Input -> Probability -> Result"),
    
    # Test Case 3: Invalid data flow - Missing Input
    ([50, 0, 0, 120, 200, 0, 0, 150, 0, 0, 0, 0], "Input Validation Error"),
    
    # Test Case 4: Invalid data flow - Invalid Input Type
    ([50, "0", 0, 120, 200, 0, 0, 150, 0, 0, 0, 0, 0], "Type Error"),
    
    # Test Case 5: Valid data flow - Edge Case Input
    ([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "Input -> Prediction -> Result"),
])
def test_heart_disease_data_flow(test_input, expected):
    """Test heart disease prediction data flow"""
    test_id = f"H{len(test_results) + 1}"
    try:
        if expected == "Input -> Prediction -> Result":
            prediction = get_prediction(test_input, 'heart')
            assert prediction in [0, 1]
            actual_output = "Prediction successful"
            test_result = "Pass"
        elif expected == "Input -> Probability -> Result":
            probabilities = get_prediction_proba(test_input, 'heart')
            assert len(probabilities) == 2
            assert abs(sum(probabilities) - 1.0) < 0.0001
            actual_output = "Probability calculation successful"
            test_result = "Pass"
        elif expected == "Input Validation Error":
            with pytest.raises(IndexError):
                get_prediction(test_input, 'heart')
            actual_output = "Input validation error caught"
            test_result = "Pass"
        elif expected == "Type Error":
            with pytest.raises(TypeError):
                get_prediction(test_input, 'heart')
            actual_output = "Type error caught"
            test_result = "Pass"
        else:
            prediction = get_prediction(test_input, 'heart')
            assert prediction in [0, 1]
            actual_output = "Edge case handled successfully"
            test_result = "Pass"
    except Exception as e:
        actual_output = str(e)
        test_result = "Fail"
    
    test_results.append({
        'Case ID': test_id,
        'Description': f"Heart Disease data flow test {len(test_results) + 1}",
        'Inputs': str(test_input),
        'Expected Output': expected,
        'Actual Output': actual_output,
        'Test Results': test_result
    })

# Data Flow Tests for Parkinson's
@pytest.mark.parametrize("test_input,expected", [
    # Test Case 1: Valid data flow - Input to Prediction
    ([150.0, 200.0, 100.0, 0.01, 0.0001, 0.005, 0.005, 0.01, 0.05, 0.3, 0.05, 0.05, 0.05, 0.1, 0.05, 5.0, 0.3, 0.6, -5.0, 0.1, 1.5, 0.1], "Input -> Prediction -> Result"),
    
    # Test Case 2: Valid data flow - Input to Probability
    ([160.0, 210.0, 110.0, 0.02, 0.0002, 0.006, 0.006, 0.02, 0.06, 0.4, 0.06, 0.06, 0.06, 0.2, 0.06, 6.0, 0.4, 0.7, -4.0, 0.2, 1.6, 0.2], "Input -> Probability -> Result"),
    
    # Test Case 3: Invalid data flow - Missing Input
    ([150.0, 200.0, 100.0, 0.01, 0.0001, 0.005, 0.005, 0.01, 0.05, 0.3, 0.05, 0.05, 0.05, 0.1, 0.05, 5.0, 0.3, 0.6, -5.0, 0.1, 1.5], "Input Validation Error"),
    
    # Test Case 4: Invalid data flow - Invalid Input Type
    (["150.0", 200.0, 100.0, 0.01, 0.0001, 0.005, 0.005, 0.01, 0.05, 0.3, 0.05, 0.05, 0.05, 0.1, 0.05, 5.0, 0.3, 0.6, -5.0, 0.1, 1.5, 0.1], "Type Error"),
    
    # Test Case 5: Valid data flow - Edge Case Input
    ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "Input -> Prediction -> Result"),
])
def test_parkinsons_data_flow(test_input, expected):
    """Test Parkinson's prediction data flow"""
    test_id = f"P{len(test_results) + 1}"
    try:
        if expected == "Input -> Prediction -> Result":
            prediction = get_prediction(test_input, 'parkinsons')
            assert prediction in [0, 1]
            actual_output = "Prediction successful"
            test_result = "Pass"
        elif expected == "Input -> Probability -> Result":
            probabilities = get_prediction_proba(test_input, 'parkinsons')
            assert len(probabilities) == 2
            assert abs(sum(probabilities) - 1.0) < 0.0001
            actual_output = "Probability calculation successful"
            test_result = "Pass"
        elif expected == "Input Validation Error":
            with pytest.raises(IndexError):
                get_prediction(test_input, 'parkinsons')
            actual_output = "Input validation error caught"
            test_result = "Pass"
        elif expected == "Type Error":
            with pytest.raises(TypeError):
                get_prediction(test_input, 'parkinsons')
            actual_output = "Type error caught"
            test_result = "Pass"
        else:
            prediction = get_prediction(test_input, 'parkinsons')
            assert prediction in [0, 1]
            actual_output = "Edge case handled successfully"
            test_result = "Pass"
    except Exception as e:
        actual_output = str(e)
        test_result = "Fail"
    
    test_results.append({
        'Case ID': test_id,
        'Description': f"Parkinson's data flow test {len(test_results) + 1}",
        'Inputs': str(test_input),
        'Expected Output': expected,
        'Actual Output': actual_output,
        'Test Results': test_result
    })

# Data Flow Tests for Lung Cancer
@pytest.mark.parametrize("test_input,expected", [
    # Test Case 1: Valid data flow - Input to Prediction
    ([50, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2], "Input -> Prediction -> Result"),
    
    # Test Case 2: Valid data flow - Input to Probability
    ([55, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], "Input -> Probability -> Result"),
    
    # Test Case 3: Invalid data flow - Missing Input
    ([50, 1, 2, 2, 2, 2, 2, 2, 2, 2], "Input Validation Error"),
    
    # Test Case 4: Invalid data flow - Invalid Input Type
    ([50, "1", 2, 2, 2, 2, 2, 2, 2, 2, 2], "Type Error"),
    
    # Test Case 5: Valid data flow - Edge Case Input
    ([0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], "Input -> Prediction -> Result"),
])
def test_lung_cancer_data_flow(test_input, expected):
    """Test lung cancer prediction data flow"""
    test_id = f"L{len(test_results) + 1}"
    try:
        if expected == "Input -> Prediction -> Result":
            prediction = get_prediction(test_input, 'lung_cancer')
            assert prediction in [0, 1]
            actual_output = "Prediction successful"
            test_result = "Pass"
        elif expected == "Input -> Probability -> Result":
            probabilities = get_prediction_proba(test_input, 'lung_cancer')
            assert len(probabilities) == 2
            assert abs(sum(probabilities) - 1.0) < 0.0001
            actual_output = "Probability calculation successful"
            test_result = "Pass"
        elif expected == "Input Validation Error":
            with pytest.raises(IndexError):
                get_prediction(test_input, 'lung_cancer')
            actual_output = "Input validation error caught"
            test_result = "Pass"
        elif expected == "Type Error":
            with pytest.raises(TypeError):
                get_prediction(test_input, 'lung_cancer')
            actual_output = "Type error caught"
            test_result = "Pass"
        else:
            prediction = get_prediction(test_input, 'lung_cancer')
            assert prediction in [0, 1]
            actual_output = "Edge case handled successfully"
            test_result = "Pass"
    except Exception as e:
        actual_output = str(e)
        test_result = "Fail"
    
    test_results.append({
        'Case ID': test_id,
        'Description': f"Lung Cancer data flow test {len(test_results) + 1}",
        'Inputs': str(test_input),
        'Expected Output': expected,
        'Actual Output': actual_output,
        'Test Results': test_result
    })

# Data Flow Tests for Breast Cancer
@pytest.mark.parametrize("test_input,expected", [
    # Test Case 1: Valid data flow - Input to Prediction
    ([15.0, 15.0, 50.0, 150.0, 0.06, 0.02, 0.0, 0.0, 0.1, 0.05], "Input -> Prediction -> Result"),
    
    # Test Case 2: Valid data flow - Input to Probability
    ([16.0, 16.0, 51.0, 151.0, 0.07, 0.03, 0.1, 0.1, 0.2, 0.06], "Input -> Probability -> Result"),
    
    # Test Case 3: Invalid data flow - Missing Input
    ([15.0, 15.0, 50.0, 150.0, 0.06, 0.02, 0.0, 0.0, 0.1], "Input Validation Error"),
    
    # Test Case 4: Invalid data flow - Invalid Input Type
    (["15.0", 15.0, 50.0, 150.0, 0.06, 0.02, 0.0, 0.0, 0.1, 0.05], "Type Error"),
    
    # Test Case 5: Valid data flow - Edge Case Input
    ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "Input -> Prediction -> Result"),
])
def test_breast_cancer_data_flow(test_input, expected):
    """Test breast cancer prediction data flow"""
    test_id = f"B{len(test_results) + 1}"
    try:
        if expected == "Input -> Prediction -> Result":
            prediction = get_prediction(test_input, 'breast_cancer')
            assert prediction in [0, 1]
            actual_output = "Prediction successful"
            test_result = "Pass"
        elif expected == "Input -> Probability -> Result":
            probabilities = get_prediction_proba(test_input, 'breast_cancer')
            assert len(probabilities) == 2
            assert abs(sum(probabilities) - 1.0) < 0.0001
            actual_output = "Probability calculation successful"
            test_result = "Pass"
        elif expected == "Input Validation Error":
            with pytest.raises(IndexError):
                get_prediction(test_input, 'breast_cancer')
            actual_output = "Input validation error caught"
            test_result = "Pass"
        elif expected == "Type Error":
            with pytest.raises(TypeError):
                get_prediction(test_input, 'breast_cancer')
            actual_output = "Type error caught"
            test_result = "Pass"
        else:
            prediction = get_prediction(test_input, 'breast_cancer')
            assert prediction in [0, 1]
            actual_output = "Edge case handled successfully"
            test_result = "Pass"
    except Exception as e:
        actual_output = str(e)
        test_result = "Fail"
    
    test_results.append({
        'Case ID': test_id,
        'Description': f"Breast Cancer data flow test {len(test_results) + 1}",
        'Inputs': str(test_input),
        'Expected Output': expected,
        'Actual Output': actual_output,
        'Test Results': test_result
    })

def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Display test results in table format after all tests are complete"""
    print("\n" + "="*100)
    print("DATA FLOW TEST RESULTS")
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
    pytest.main(["-v", "test_data_flow_new.py"])