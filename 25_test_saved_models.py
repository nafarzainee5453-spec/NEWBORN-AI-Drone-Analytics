import joblib

binary_model = joblib.load("results/binary_model.pkl")
severity_model = joblib.load("results/severity_svm_model.pkl")

test_message = "The drone camera is not working and the GPS signal keeps disconnecting."

print("BINARY PREDICTION:")
print(binary_model.predict([test_message]))

print("\nSEVERITY PREDICTION:")
print(severity_model.predict([test_message]))
