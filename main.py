from config import NUM_CLASSES, EPOCHS, BATCH_SIZE, USE_CLASS_WEIGHT
from data_loader import load_all
from data_generator import create_dataset
from models import get_custom_cnn, get_pretrained
from train import train_model, plot_training_history, evaluate_model, save_comparison_table, plot_accuracy_comparison
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import tensorflow as tf

def main():
    # Загружаем пути и метки
    (train_paths, y_train), (valid_paths, y_valid), (test_paths, y_test) = load_all()
    
    # Создаём Dataset'ы
    train_dataset = create_dataset(train_paths, y_train, BATCH_SIZE, shuffle=True)
    valid_dataset = create_dataset(valid_paths, y_valid, BATCH_SIZE, shuffle=False)
    test_dataset = create_dataset(test_paths, y_test, BATCH_SIZE, shuffle=False)
    
    print(f"Classes: {NUM_CLASSES} (Bird=0, Drone=1)")
    print(f"Train: {len(train_paths)}, Valid: {len(valid_paths)}, Test: {len(test_paths)}")
    
    # Веса классов для балансировки
    class_weight_dict = None
    if USE_CLASS_WEIGHT:
        class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        class_weight_dict = dict(enumerate(class_weights))
        print(f"Class weights: {class_weight_dict}")
    
    # Модели
    models = {
        "Custom_CNN": get_custom_cnn(),
        "VGG19": get_pretrained('vgg19', frozen=True),
        "DenseNet121": get_pretrained('densenet121', frozen=True),
        "EfficientNet-B0": get_pretrained('efficientnetb0', frozen=True)
    }
    
    results = {}
    for name, model in models.items():
        history = train_model(model, name, train_dataset, valid_dataset,
                              EPOCHS, class_weight=class_weight_dict)
        plot_training_history(history, name)
        results[name] = evaluate_model(model, name, test_dataset, y_test, NUM_CLASSES)
        
        # Очистка памяти после каждой модели (на всякий случай)
        del model
        tf.keras.backend.clear_session()
    
    save_comparison_table(results)
    plot_accuracy_comparison(results)
    
    best_model = max(results, key=lambda x: results[x]['accuracy'])
    print(f"\nBest Model: {best_model} (Accuracy: {results[best_model]['accuracy']:.4f})")
    print("Results saved to reports/")

if __name__ == "__main__":
    main()