import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox

# Load the trained model
model = tf.keras.models.load_model('sugarcane_leaf_disease_model.keras')

# Create a Tkinter root window and hide it
root = tk.Tk()
root.withdraw()

# Show a message box to the user
messagebox.showinfo("Image Prediction", "Click OK to select an image file for prediction.")

# Open a file dialog to select an image file
img_path = filedialog.askopenfilename(
    title="Select an image file",
    filetypes=[("Image files", "*.jpg;*.jpeg;*.png")]
)

if not img_path:
    print("No file selected. Exiting.")
    exit()

# Load and preprocess the image
img = image.load_img(img_path, target_size=(64, 64))  # Ensure target_size matches the model input
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

# Make a prediction
prediction = model.predict(img_array)

# Print the raw prediction output
print("Raw prediction output:")
print(prediction)

# If you have class labels
class_labels = ['Healthy', 'Mosaic', 'RedRot', 'RedRush', 'Yellow']  

# Find the index with the highest probability
predicted_class_index = np.argmax(prediction, axis=1)
predicted_class = class_labels[predicted_class_index[0]]

# Print the predicted class
print(f"Predicted class: {predicted_class}")
