import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras


def plot_sample_images(data_generator, class_names, num_images=12):
    """
    Визуализация примеров изображений из датасета
    """
    # Получаем один батч данных
    images, labels = next(data_generator)

    # Создаем сетку для отображения
    fig, axes = plt.subplots(3, 4, figsize=(15, 12))
    axes = axes.ravel()

    for i in range(num_images):
        axes[i].imshow(images[i])
        axes[i].set_title(f'{class_names[np.argmax(labels[i])]}')
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()


def plot_training_history(history):
    """
    Визуализация истории обучения модели
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # График точности
    ax1.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # График потерь
    ax2.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(true_labels, predictions, class_names):
    """
    Построение матрицы ошибок
    """
    cm = confusion_matrix(true_labels, predictions)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()


def evaluate_model(model, test_generator, class_names):
    """
    Полная оценка модели
    """
    # Получаем предсказания
    predictions = model.predict(test_generator)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_generator.classes

    # Выводим отчет о классификации
    print("Classification Report:")
    print(classification_report(true_classes, predicted_classes,
                                target_names=class_names))

    # Строим матрицу ошибок
    plot_confusion_matrix(true_classes, predicted_classes, class_names)

    return predictions, predicted_classes, true_classes


def prepare_single_image(image_path, target_size=(224, 224)):
    """
    Подготовка одиночного изображения для предсказания
    """
    img = keras.preprocessing.image.load_img(image_path, target_size=target_size)
    img_array = keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)  # Создаем batch размерность
    img_array /= 255.0  # Нормализация

    return img_array