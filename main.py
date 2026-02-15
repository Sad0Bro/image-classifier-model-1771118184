import os
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class ImageClassifier:
    def __init__(self, train_dir, test_dir, num_classes):
        self.train_dir = train_dir
        self.test_dir = test_dir
        self.num_classes = num_classes

    def load_data(self):
        train_images = []
        train_labels = []
        test_images = []
        test_labels = []

        for folder in os.listdir(self.train_dir):
            folder_path = os.path.join(self.train_dir, folder)
            for file in os.listdir(folder_path):
                file_path = os.path.join(folder_path, file)
                train_images.append(keras.preprocessing.image.load_img(file_path, target_size=(224, 224)))
                train_labels.append(int(folder))

        for folder in os.listdir(self.test_dir):
            folder_path = os.path.join(self.test_dir, folder)
            for file in os.listdir(folder_path):
                file_path = os.path.join(folder_path, file)
                test_images.append(keras.preprocessing.image.load_img(file_path, target_size=(224, 224)))
                test_labels.append(int(folder))

        train_images = np.array([keras.preprocessing.image.img_to_array(img) for img in train_images])
        test_images = np.array([keras.preprocessing.image.img_to_array(img) for img in test_images])

        return train_images, train_labels, test_images, test_labels

    def build_model(self):
        model = keras.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

        return model

    def train_model(self, model, train_images, train_labels, test_images, test_labels):
        train_images, val_images, train_labels, val_labels = train_test_split(train_images, train_labels, test_size=0.2, random_state=42)

        history = model.fit(train_images, train_labels, epochs=10, validation_data=(val_images, val_labels))

        test_loss, test_acc = model.evaluate(test_images, test_labels)
        print(f'Test accuracy: {test_acc:.2f}')

        return history

    def main(self):
        train_images, train_labels, test_images, test_labels = self.load_data()
        model = self.build_model()
        history = self.train_model(model, train_images, train_labels, test_images, test_labels)

if __name__ == '__main__':
    classifier = ImageClassifier('path/to/train/directory', 'path/to/test/directory', 10)
    classifier.main()