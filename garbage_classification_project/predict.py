import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from utils import prepare_single_image


class GarbagePredictor:
    def __init__(self, model_path, class_names):
        """
        Инициализация предсказателя
        """
        self.model = keras.models.load_model(model_path)
        self.class_names = class_names

    def predict_image(self, image_path, show_image=True):
        """
        Предсказание для одного изображения
        """
        # Подготовка изображения
        processed_image = prepare_single_image(image_path)

        # Предсказание
        predictions = self.model.predict(processed_image)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = np.max(predictions[0])

        predicted_class = self.class_names[predicted_class_idx]

        # Визуализация результата
        if show_image:
            self._plot_prediction(image_path, predicted_class, confidence)

        return predicted_class, confidence, predictions[0]

    def predict_batch(self, image_folder):
        """
        Предсказание для папки с изображениями
        """
        results = []
        valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp']

        for filename in os.listdir(image_folder):
            if any(filename.lower().endswith(ext) for ext in valid_extensions):
                image_path = os.path.join(image_folder, filename)
                try:
                    predicted_class, confidence, _ = self.predict_image(image_path, show_image=False)
                    results.append({
                        'filename': filename,
                        'predicted_class': predicted_class,
                        'confidence': confidence
                    })
                    print(f"{filename}: {predicted_class} ({confidence:.2%})")
                except Exception as e:
                    print(f"Error processing {filename}: {str(e)}")

        return results

    def _plot_prediction(self, image_path, predicted_class, confidence):
        """
        Визуализация предсказания
        """
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(8, 6))
        plt.imshow(img)
        plt.title(f'Predicted: {predicted_class}\nConfidence: {confidence:.2%}',
                  fontsize=14, fontweight='bold', pad=20)
        plt.axis('off')
        plt.tight_layout()
        plt.show()


def main():
    """
    Пример использования предсказателя
    """
    # Замени на реальные имена классов из твоего датасета
    class_names = [
        'cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash'
    ]

    # Создаем предсказатель
    predictor = GarbagePredictor('garbage_classifier_model.h5', class_names)

    # Пример предсказания для одного изображения
    image_path = "test_image.jpg"  # Замени на путь к твоему изображению

    if os.path.exists(image_path):
        predicted_class, confidence, all_probs = predictor.predict_image(image_path)

        print(f"\nPrediction Results:")
        print(f"Class: {predicted_class}")
        print(f"Confidence: {confidence:.2%}")

        print(f"\nAll probabilities:")
        for class_name, prob in zip(class_names, all_probs):
            print(f"{class_name}: {prob:.2%}")
    else:
        print(f"Image {image_path} not found.")

        # Пример для папки с изображениями
        test_folder = "test_images"
        if os.path.exists(test_folder):
            print(f"\nProcessing folder: {test_folder}")
            results = predictor.predict_batch(test_folder)

            # Статистика по предсказаниям
            print(f"\nSummary:")
            class_counts = {}
            for result in results:
                class_name = result['predicted_class']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1

            for class_name, count in class_counts.items():
                print(f"{class_name}: {count} images")


if __name__ == "__main__":
    main()