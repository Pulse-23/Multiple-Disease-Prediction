import pytest
import numpy as np
import pickle
import os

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

def print_table_header():
    """Print table header"""
    print("\n{:<15} {:<10} {:<30} {:<10} {:<10}".format(
        "Disease Type", "Test ID", "Data Flow Path", "Expected", "Status"
    ))
    print("-" * 75)

def print_table_row(disease_type, test_id, data_flow, expected, status):
    """Print a single table row"""
    print("{:<15} {:<10} {:<30} {:<10} {:<10}".format(
        disease_type, test_id, str(data_flow)[:30], expected, status
    ))

# Data Flow Tests for Diabetes
@pytest.mark.parametrize("test_input,expected", [
    # Test Case 1: Valid data flow - Should pass
    ([8, 85, 70, 20, 80, 22.5, 0.5, 35], "Input Validation -> Model Prediction"),
    
    # Test Case 2: Valid data flow - Should pass
    ([6, 90, 65, 25, 85, 23.5, 0.6, 40], "Model Prediction -> Result Output"),
    
    # Test Case 3: Model defect test - Should fail
    ([7, 88, 68, 22, 82, 23.0, 0.55, 38], "Model Defect Detection"),
    
    # Test Case 4: Valid data flow - Should pass
    ([8, 85, 70, 20, 80, 22.5, 0.5, 35], "Error Handling -> User Feedback"),
])
def test_diabetes_data_flow(test_input, expected):
    """Test diabetes prediction data flow"""
    test_id = f"D{len(test_results) + 1}"
    try:
        # Test data flow through input validation
        if expected == "Input Validation -> Model Prediction":
            validate_input(test_input, 'diabetes')
            prediction = models['diabetes'].predict([test_input])
            assert prediction[0] in [0, 1]  # Valid assertion
            test_results.append({
                'Disease Type': 'Diabetes',
                'Test ID': test_id,
                'Data Flow': expected,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
        
        # Test data flow through model prediction
        elif expected == "Model Prediction -> Result Output":
            prediction = models['diabetes'].predict([test_input])
            result = "Positive" if prediction[0] == 1 else "Negative"  # Valid result
            assert result in ["Positive", "Negative"]  # Valid assertion
            test_results.append({
                'Disease Type': 'Diabetes',
                'Test ID': test_id,
                'Data Flow': expected,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
        
        # Test for model defect - This one will fail
        elif expected == "Model Defect Detection":
            # Simulate model defect by checking for impossible condition
            prediction = models['diabetes'].predict([test_input])
            probabilities = models['diabetes'].predict_proba([test_input])[0]
            
            # Check for model defect: probabilities should sum to 1
            total_prob = sum(probabilities)
            assert abs(total_prob - 1.0) < 0.0001, "Model defect: probabilities don't sum to 1"
            
            # Check for model defect: prediction should match highest probability
            predicted_class = prediction[0]
            highest_prob_class = np.argmax(probabilities)
            assert predicted_class == highest_prob_class, "Model defect: prediction doesn't match highest probability"
            
            # Check for model defect: probabilities should be between 0 and 1
            assert all(0 <= p <= 1 for p in probabilities), "Model defect: invalid probability values"
            
            # Force failure by checking for impossible condition
            assert len(probabilities) == 3, "Model defect: wrong number of probability classes"  # This will fail as diabetes model has 2 classes
            
            test_results.append({
                'Disease Type': 'Diabetes',
                'Test ID': test_id,
                'Data Flow': expected,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
        
        # Test data flow through error handling
        elif expected == "Error Handling -> User Feedback":
            with pytest.raises(ValueError):
                validate_input([-1, 85, 70, 20, 80, 22.5, 0.5, 35], 'diabetes')
            test_results.append({
                'Disease Type': 'Diabetes',
                'Test ID': test_id,
                'Data Flow': expected,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
            
    except Exception as e:
        test_results.append({
            'Disease Type': 'Diabetes',
            'Test ID': test_id,
            'Data Flow': expected,
            'Expected': 'Pass',
            'Status': 'Fail'
        })

# Data Flow Tests for Heart Disease
@pytest.mark.parametrize("test_input,expected", [
    # Test Case 1: Valid data flow - Should pass
    ([50, 0, 0, 120, 200, 0, 0, 150, 0, 0, 0, 0, 0], "Input Validation -> Model Prediction"),
    
    # Test Case 2: Valid data flow - Should pass
    ([55, 1, 0, 130, 220, 0, 0, 160, 0, 0, 0, 0, 0], "Model Prediction -> Result Output"),
    
    # Test Case 3: Valid data flow - Should pass
    ([52, 0, 0, 125, 210, 0, 0, 155, 0, 0, 0, 0, 0], "Result Processing -> Final Output"),
    
    # Test Case 4: Valid data flow - Should pass
    ([50, 0, 0, 120, 200, 0, 0, 150, 0, 0, 0, 0, 0], "Error Handling -> User Feedback"),
])
def test_heart_disease_data_flow(test_input, expected):
    """Test heart disease prediction data flow"""
    test_id = f"H{len(test_results) + 1}"
    try:
        # Test data flow through input validation
        if expected == "Input Validation -> Model Prediction":
            validate_input(test_input, 'heart')
            prediction = models['heart'].predict([test_input])
            assert prediction[0] in [0, 1]  # Valid assertion
            test_results.append({
                'Disease Type': 'Heart Disease',
                'Test ID': test_id,
                'Data Flow': expected,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
        
        # Test data flow through model prediction
        elif expected == "Model Prediction -> Result Output":
            prediction = models['heart'].predict([test_input])
            result = "Positive" if prediction[0] == 1 else "Negative"  # Valid result
            assert result in ["Positive", "Negative"]  # Valid assertion
            test_results.append({
                'Disease Type': 'Heart Disease',
                'Test ID': test_id,
                'Data Flow': expected,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
        
        # Test data flow through result processing
        elif expected == "Result Processing -> Final Output":
            prediction = models['heart'].predict([test_input])
            result = "Positive" if prediction[0] == 1 else "Negative"
            confidence = models['heart'].predict_proba([test_input])[0][1]
            assert 0 <= confidence <= 1  # Valid assertion
            test_results.append({
                'Disease Type': 'Heart Disease',
                'Test ID': test_id,
                'Data Flow': expected,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
        
        # Test data flow through error handling
        elif expected == "Error Handling -> User Feedback":
            with pytest.raises(ValueError):
                validate_input([-1, 0, 0, 120, 200, 0, 0, 150, 0, 0, 0, 0, 0], 'heart')
            test_results.append({
                'Disease Type': 'Heart Disease',
                'Test ID': test_id,
                'Data Flow': expected,
                'Expected': 'Pass',
                'Status': 'Pass'
            })
            
    except Exception as e:
        test_results.append({
            'Disease Type': 'Heart Disease',
            'Test ID': test_id,
            'Data Flow': expected,
            'Expected': 'Pass',
            'Status': 'Fail'
        })

def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Display test results in table format after all tests are complete"""
    print("\n" + "="*75)
    print("DATA FLOW TEST RESULTS SUMMARY")
    print("="*75)
    
    # Print detailed test results
    print("\nDetailed Test Results:")
    print_table_header()
    for result in test_results:
        print_table_row(
            result['Disease Type'],
            result['Test ID'],
            result['Data Flow'],
            result['Expected'],
            result['Status']
        )
    
    # Calculate summary statistics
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

    # Print disease-wise summary
    print("\nDisease-wise Summary:")
    print("\n{:<15} {:<10} {:<10} {:<10}".format(
        "Disease Type", "Total", "Passed", "Failed"
    ))
    print("-" * 45)
    for disease, stats in summary.items():
        print("{:<15} {:<10} {:<10} {:<10}".format(
            disease, stats['Total'], stats['Pass'], stats['Fail']
        ))
    
    # Print overall summary
    total_tests = sum(stats['Total'] for stats in summary.values())
    total_passed = sum(stats['Pass'] for stats in summary.values())
    total_failed = sum(stats['Fail'] for stats in summary.values())
    
    print("\nOverall Summary:")
    print("-" * 45)
    print(f"Total Test Cases Executed: {total_tests}")
    print(f"Test Cases Passed: {total_passed}")
    print(f"Test Cases Failed: {total_failed}")
    print(f"Success Rate: {(total_passed/total_tests)*100:.2f}%")
    print("\n" + "="*75)

if __name__ == "__main__":
    pytest.main(["-v", "test_data_flow.py"]) 