from playwright.sync_api import sync_playwright

def test_diabetes_prediction():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        
        # Launch your Streamlit app locally before running this test
        page.goto("http://localhost:8501")

        # Navigate and interact
        page.click("text=Diabetes Prediction")
        page.fill('input[placeholder="e.g., 2"]', "2")
        page.fill('input[placeholder="e.g., 120"]', "120")
        # Fill other fields as needed...
        
        page.click("text=Diabetes Test Result")

        # Check prediction result
        assert "The person is likely to have diabetes" in page.content() or \
               "The person is not likely to have diabetes" in page.content()

        browser.close()
