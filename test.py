import joblib

# Load the saved Random Forest model
random_forest_model = joblib.load('model.pkl')


# Prepare a sample input for prediction
input_data = [[1,1,3,-1.-1.135402,1,0.402568,4,1.335417]] # Example input

# Use the loaded model to make a prediction
predicted_class = random_forest_model.predict(input_data)

print(f"Predicted class: {predicted_class}")