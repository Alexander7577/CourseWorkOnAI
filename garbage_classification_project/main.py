"""
Главный файл проекта по классификации мусора
Автор: [Твое имя]
Дата: [Текущая дата]
"""

import os
import argparse
from model_training import GarbageClassifier
from predict import GarbagePredictor
from utils import plot_sample_images


def setup_directories():
    """
    Создание необходимых директорий
    """
    directories = ['data', 'models', 'test_images', 'results']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("Directories setup completed.")


def main():
    """
    Главная функция проекта
    """
    parser = argparse.ArgumentParser(description='Garbage Classification Project')
    parser.add_argument('--mode', type=str, required=True,
                        choices=['train', 'predict', 'setup'],
                        help='Mode: train, predict, or setup')
    parser.add_argument('--data_path', type=str, default='data/garbage_classification',
                        help='Path to dataset directory')
    parser.add_argument('--model_path', type=str, default='models/garbage_classifier_model.h5',
                        help='Path to model file')
    parser.add_argument('--image_path', type=str,
                        help='Path to image for prediction')

    args = parser.parse_args()

    if args.mode == 'setup':
        setup_directories()
        print("Please organize your dataset in the following structure:")
        print("data/garbage_classification/")
        print("├── cardboard/")
        print("├── glass/")
        print("├── metal/")
        print("├── paper/")
        print("├── plastic/")
        print("└── trash/")

    elif args.mode == 'train':
        print("Starting model training...")

        # Создаем и обучаем классификатор
        classifier = GarbageClassifier(args.data_path)
        classifier.create_data_generators()

        # Визуализируем примеры изображений
        plot_sample_images(classifier.train_generator, classifier.class_names)

        # Обучаем модель
        classifier.train_model(epochs=30, use_transfer_learning=True)
        classifier.fine_tune_model(epochs=10)

        # Оцениваем и сохраняем модель
        classifier.evaluate_model()
        classifier.save_model(args.model_path)
        classifier.plot_history()

        print(f"Model training completed and saved to {args.model_path}")

    elif args.mode == 'predict':
        if not args.image_path:
            print("Please provide image path using --image_path argument")
            return

        # Загружаем модель и делаем предсказание
        class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
        predictor = GarbagePredictor(args.model_path, class_names)

        if os.path.isdir(args.image_path):
            # Предсказание для папки
            results = predictor.predict_batch(args.image_path)
            print(f"Processed {len(results)} images")
        else:
            # Предсказание для одного изображения
            predicted_class, confidence, _ = predictor.predict_image(args.image_path)
            print(f"Prediction: {predicted_class} (Confidence: {confidence:.2%})")


if __name__ == "__main__":
    main()