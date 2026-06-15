import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Define paths to your dataset directories
train_data_dir = r'C:\Users\punith\Desktop\sugarcane\data\train'
validation_data_dir = r'C:\Users\punith\Desktop\sugarcane\data\test'

# Initialize ImageDataGenerator for training and validation datasets
train_datagen = ImageDataGenerator(
    rescale=1./255,        # Normalize pixel values
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

validation_datagen = ImageDataGenerator(rescale=1./255)

# Create generators for training and validation sets
train_generator = train_datagen.flow_from_directory(
    train_data_dir,
    target_size=(64, 64),  # Adjust based on your model's input size
    batch_size=32,
    class_mode='sparse'    # Use 'categorical' if you have more than two classes
)

validation_generator = validation_datagen.flow_from_directory(
    validation_data_dir,
    target_size=(64, 64),  # Adjust based on your model's input size
    batch_size=32,
    class_mode='sparse'    # Use 'categorical' if you have more than two classes
)

# Build a Convolutional Neural Network model
cnn = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(filters=64, kernel_size=3, activation="relu", input_shape=[64, 64, 3]),
    tf.keras.layers.MaxPool2D(pool_size=2, strides=2),
    tf.keras.layers.Conv2D(filters=64, kernel_size=3, activation="relu"),
    tf.keras.layers.MaxPool2D(pool_size=2, strides=2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(units=32, activation="relu"),
    tf.keras.layers.Dense(units=5, activation="softmax")  # Adjust the number of units based on your classes
])

# Compile the model
cnn.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',  # Use 'categorical_crossentropy' if you have more than two classes
    metrics=['accuracy']
)

# Train the model
history = cnn.fit(
    x=train_generator,
    validation_data=validation_generator,
    epochs=10
)

# Save the trained model
cnn.save('sugarcane_leaf_disease_model.keras')
