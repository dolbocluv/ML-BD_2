import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from tensorflow.keras.applications import vgg19, densenet, efficientnet
from config import REPORTS_DIR
import tensorflow as tf

PREPROC_FUNCS = {
    'VGG19': vgg19.preprocess_input,
    'DenseNet121': densenet.preprocess_input,
    'EfficientNet-B0': efficientnet.preprocess_input
}

def apply_preproc(image, label, name):
    if name in PREPROC_FUNCS:
        image = PREPROC_FUNCS[name](image)
    return image, label

def train_model(model, name, train_dataset, valid_dataset, epochs, class_weight=None):
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    # Применяем предобработку для данной модели
    train_ds = train_dataset.map(lambda x, y: apply_preproc(x, y, name))
    valid_ds = valid_dataset.map(lambda x, y: apply_preproc(x, y, name))
    
    print(f"Training {name}...")
    history = model.fit(train_ds, validation_data=valid_ds,
                        epochs=epochs, class_weight=class_weight, verbose=1)
    return history

def plot_training_history(history, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history.history['accuracy'], label='Train Acc')
    axes[0].plot(history.history['val_accuracy'], label='Val Acc')
    axes[0].set_title(f'{name} - Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title(f'{name} - Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(f"{REPORTS_DIR}/{name}_history.png", dpi=150)
    plt.close()

def evaluate_model(model, name, test_dataset, y_test_labels, num_classes):
    # Применяем предобработку
    test_ds = test_dataset.map(lambda x, y: apply_preproc(x, y, name))
    
    # Собираем все предсказания
    y_true = []
    y_pred = []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(labels.numpy())
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    accuracy = np.mean(y_pred == y_true)
    
    print(f"Evaluation {name}:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Bird', 'Drone']))
    
    plt.figure(figsize=(5, 4))
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Blues',
                xticklabels=['Bird', 'Drone'], yticklabels=['Bird', 'Drone'])
    plt.title(f'{name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f"{REPORTS_DIR}/{name}_matrix.png", dpi=150)
    plt.close()
    
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1}

def save_comparison_table(results):
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = []
    for name, metrics in results.items():
        table_data.append([
            name,
            f"{metrics['accuracy']:.4f}",
            f"{metrics['precision']:.4f}",
            f"{metrics['recall']:.4f}",
            f"{metrics['f1']:.4f}"
        ])
    
    table = ax.table(cellText=table_data, colLabels=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score'],
                     cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    plt.title('Model Metrics Comparison', fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(f"{REPORTS_DIR}/metrics_table.png", dpi=150)
    plt.close()

def plot_accuracy_comparison(results):
    names = list(results.keys())
    accuracies = [m['accuracy'] for m in results.values()]
    
    plt.figure(figsize=(10, 5))
    colors = ['skyblue', 'lightgreen', 'salmon', 'plum']
    bars = plt.bar(names, accuracies, color=colors)
    plt.ylabel('Accuracy')
    plt.title('Model Accuracy Comparison')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1.0)
    
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f"{REPORTS_DIR}/accuracy_comparison.png", dpi=150)
    plt.close()