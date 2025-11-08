import os
import shutil
import time
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.service import Service
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, r2_score

# Define paths
data_directory = "Your Data Folder Directory Path"
download_directory = "Your score folder directory path"
destination_directory = data_directory
model_path = os.path.join(data_directory, "house_price_model.pkl")
scaler_path = os.path.join(data_directory, "scaler.pkl")

# Ensure directories exist
os.makedirs(download_directory, exist_ok=True)
os.makedirs(destination_directory, exist_ok=True)

# Set Chrome options
options = webdriver.ChromeOptions()
prefs = {
    "download.default_directory": download_directory,
    "download.prompt_for_download": False,
    "download.directory_upgrade": True,
    "safebrowsing.enabled": True,
}
options.add_experimental_option("prefs", prefs)
driver_path = "Your chrome driver path"

# Function to train and save the model using Lasso Regression (L1)
def train_model():
    csv_files = [f for f in os.listdir(data_directory) if f.endswith(".csv")]
    if not csv_files:
        print("No CSV files found. Training skipped.")
        return None, None

    data_frames = [pd.read_csv(os.path.join(data_directory, f)) for f in csv_files]
    df = pd.concat(data_frames, ignore_index=True)

    # Standardize column names
    df.columns = [col.strip().lower().replace(" ", "") for col in df.columns]

    # Ensure required columns exist
    required_columns = {"lotsize", "rooms", "floors", "baths", "price", "saleresult"}
    if not required_columns.issubset(set(df.columns)):
        print(f"Missing required columns: {required_columns - set(df.columns)}. Training skipped.")
        return None, None

    # Filter only sold houses
    df = df[df["saleresult"].str.lower() == "sold"]

    if df.empty:
        print("No sold houses found. Training skipped.")
        return None, None

    # Define features and target
    X = df[["lotsize", "rooms", "floors", "baths"]]
    y = df["price"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Lasso Regression model
    model = Lasso(alpha=1000)  # L1 regularization strength
    model.fit(X_train_scaled, y_train)

    # Evaluate model
    y_pred = model.predict(X_test_scaled)
    print(f"Model trained: MAE={mean_absolute_error(y_test, y_pred):.2f}, R²={r2_score(y_test, y_pred):.2f}")

    # Save model
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    return model, scaler

# Load or train model
if os.path.exists(model_path) and os.path.exists(scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print("Loaded existing model.")
else:
    print("Training new model...")
    model, scaler = train_model()

# Function to predict price
def predict_price(lot_size, rooms, floors, baths):
    if model and scaler:
        input_data = np.array([[lot_size, rooms, floors, baths]])
        input_scaled = scaler.transform(input_data)
        predicted_price = model.predict(input_scaled)[0]
        return round(predicted_price, 2)
    return 250000  # Default if model is unavailable

# Run the macro 10 times
for run in range(1, 11):
    print(f"Starting run {run}...")

    driver = webdriver.Chrome(service=Service(driver_path), options=options)
    driver.get("https://www.gamelytics.net/real-estate-game.html")
    time.sleep(2)

    try:
        email_input = WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.NAME, "login-email")))
        password_input = WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.NAME, "login-password")))
        email_input.send_keys("Your email")  
        password_input.send_keys("Your password")  
        login_button = WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[data-formid="membership-login-form"]'))
        )
        login_button.click()
    except Exception as e:
        print(f"Login failed on run {run}: {e}")
        driver.quit()
        continue

    time.sleep(5)

    for day in range(1, 31):
        try:
            print(f"Processing day {day} of run {run}...")

            lot_size = int(WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.XPATH, "/html/body/div[1]/div[2]/div/div/div/div/div/div/div[5]/div/input[2]"))
            ).get_attribute("value"))

            rooms = int(WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.XPATH, "/html/body/div[1]/div[2]/div/div/div/div/div/div/div[5]/div/input[3]"))
            ).get_attribute("value"))

            floors = int(WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.XPATH, "/html/body/div[1]/div[2]/div/div/div/div/div/div/div[5]/div/input[4]"))
            ).get_attribute("value"))

            baths = int(WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.XPATH, "/html/body/div[1]/div[2]/div/div/div/div/div/div/div[5]/div/input[5]"))
            ).get_attribute("value"))

            predicted_price = predict_price(lot_size, rooms, floors, baths)
            print(f"Predicted Price: ${predicted_price}")

            listing_price_input = WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.XPATH, "/html/body/div[1]/div[2]/div/div/div/div/div/div/div[5]/div/input[6]"))
            )
            listing_price_input.clear()
            listing_price_input.send_keys(str(predicted_price))

            set_price_button = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.XPATH, "/html/body/div[1]/div[2]/div/div/div/div/div/div/div[5]/div/input[7]"))
            )
            set_price_button.click()

            time.sleep(1)

        except Exception as e:
            print(f"Error on Day {day} of run {run}: {e}")
            driver.save_screenshot(f"error_day_{day}_run_{run}.png")
            driver.quit()
            break

    try:
        time.sleep(3)  # Wait before dismissing alert
        WebDriverWait(driver, 15).until(EC.alert_is_present()).dismiss()
        print("Alert dismissed.")

        WebDriverWait(driver, 15).until(
            EC.element_to_be_clickable((By.XPATH, "//button[@onclick='downloadCSV()' and text()='Download']"))
        ).click()
        print("Download button clicked successfully.")
        time.sleep(5)

        downloaded_files = os.listdir(download_directory)
        if downloaded_files:
            print(f"Files in download directory: {downloaded_files}")
        for file_name in downloaded_files:
            if file_name.endswith(".csv"):
                # Generate a unique name using run, day, and timestamp
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                unique_file_name = f"run_{run}_game_data_{timestamp}.csv"
                source_path = os.path.join(download_directory, file_name)
                destination_path = os.path.join(destination_directory, unique_file_name)
                try:
                    shutil.move(source_path, destination_path)
                    print(f"File moved to {destination_path}")
                except Exception as e:
                    print(f"Failed to move file: {e}")

    except Exception as e:
        print(f"Error handling the final download on run {run}: {e}")

    driver.quit()

print("Macro completed successfully for all 10 runs!")
