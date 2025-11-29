import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
import os
from utils import plot_training_history, evaluate_model


class GarbageClassifier:
    def __init__(self, data_path, img_size=(224, 224), batch_size=32):
        self.data_path = data_path
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.history = None
        self.class_names = []

    def create_data_generators(self):
        """
        Создание генераторов данных с аугментацией
        """
        # Аугментация для тренировочных данных
        train_datagen = ImageDataGenerator(
            rescale=1. / 255,
            validation_split=0.2,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            shear_range=0.2,
            fill_mode='nearest'
        )

        # Только рескейл для валидации и теста
        test_val_datagen = ImageDataGenerator(rescale=1. / 255)

        # Тренировочные данные
        self.train_generator = train_datagen.flow_from_directory(
            self.data_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )

        # Валидационные данные
        self.validation_generator = train_datagen.flow_from_directory(
            self.data_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )

        # Получаем имена классов
        self.class_names = list(self.train_generator.class_indices.keys())
        self.num_classes = len(self.class_names)

        print(f"Found {self.train_generator.samples} training images")
        print(f"Found {self.validation_generator.samples} validation images")
        print(f"Classes: {self.class_names}")

        return self.train_generator, self.validation_generator

    def create_cnn_model(self):
        """
        Создание CNN модели с нуля
        """
        model = keras.Sequential([
            # Первый сверточный блок
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*self.img_size, 3)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Второй сверточный блок
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Третий сверточный блок
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Четвертый сверточный блок
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Global Average Pooling вместо Flatten
            layers.GlobalAveragePooling2D(),

            # Полносвязные слои
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        return model

    def create_transfer_learning_model(self):
        """
        Создание модели с использованием Transfer Learning (EfficientNet)
        """
        # Базовая модель EfficientNet с предобученными весами
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )

        # Замораживаем базовые слои
        base_model.trainable = False

        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        return model

    def compile_model(self, model, learning_rate=0.001):
        """
        Компиляция модели
        """
        optimizer = Adam(learning_rate=learning_rate)

        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        self.model = model
        return model

    def train_model(self, epochs=30, use_transfer_learning=False):
        """
        Обучение модели
        """
        if self.model is None:
            if use_transfer_learning:
                self.model = self.create_transfer_learning_model()
            else:
                self.model = self.create_cnn_model()
            self.compile_model(self.model)

        # Колбэки для обучения
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                'best_garbage_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]

        # Обучение модели
        self.history = self.model.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.validation_generator,
            callbacks=callbacks,
            verbose=1
        )

        return self.history

    def fine_tune_model(self, epochs=10):
        """
        Тонкая настройка модели (разморозка слоев)
        """
        if self.model is None:
            print("Model not trained yet. Please train first.")
            return

        # Размораживаем последние слои базовой модели
        for layer in self.model.layers[0].layers[-20:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True

        # Перекомпилируем с меньшей скоростью обучения
        self.compile_model(self.model, learning_rate=0.0001)

        # Продолжаем обучение
        fine_tune_history = self.model.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.validation_generator,
            verbose=1
        )

        return fine_tune_history

    def evaluate_model(self):
        """
        Оценка модели
        """
        if self.model is None:
            print("Model not trained yet.")
            return

        # Создаем тестовый генератор
        test_datagen = ImageDataGenerator(rescale=1. / 255)
        test_generator = test_datagen.flow_from_directory(
            self.data_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )

        # Оценка модели
        loss, accuracy = self.model.evaluate(test_generator)
        print(f"Test Loss: {loss:.4f}")
        print(f"Test Accuracy: {accuracy:.4f}")

        # Детальная оценка
        predictions, predicted_classes, true_classes = evaluate_model(
            self.model, test_generator, self.class_names
        )

        return predictions, predicted_classes, true_classes

    def save_model(self, filepath='garbage_classifier_model.h5'):
        """
        Сохранение модели
        """
        if self.model is not None:
            self.model.save(filepath)
            print(f"Model saved to {filepath}")
        else:
            print("No model to save.")

    def plot_history(self):
        """
        Визуализация истории обучения
        """
        if self.history is not None:
            plot_training_history(self.history)
        else:
            print("No training history available.")


def main():
    """
    Основная функция для обучения модели
    """
    # Путь к данным (замени на свой путь)
    data_path = "data/garbage_classification"  # Предполагаемая структура папок

    # Создаем классификатор
    classifier = GarbageClassifier(data_path, img_size=(224, 224), batch_size=32)

    # Создаем генераторы данных
    classifier.create_data_generators()

    # Обучаем модель
    print("Starting model training...")
    history = classifier.train_model(epochs=30, use_transfer_learning=True)

    # Тонкая настройка
    print("Starting fine-tuning...")
    classifier.fine_tune_model(epochs=10)

    # Оценка модели
    print("Evaluating model...")
    classifier.evaluate_model()

    # Сохранение модели
    classifier.save_model()

    # Визуализация результатов
    classifier.plot_history()

    print("Training completed successfully!")


if __name__ == "__main__":
    main()