import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from config import DATASET_PATH, IMG_SIZE, REPORTS_DIR

def get_paths_and_labels(split_name):
    images_dir = os.path.join(DATASET_PATH, split_name, "images")
    paths, labels = [], []
    for fname in os.listdir(images_dir):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            if fname.startswith('B'):
                label = 0
            elif fname.startswith('D'):
                label = 1
            else:
                continue
            paths.append(os.path.join(images_dir, fname))
            labels.append(label)
    print(f"{split_name}: found {len(paths)} images")
    return paths, np.array(labels, dtype=np.int32)

def visualize_samples(paths, labels, split_name):
    plt.figure(figsize=(12, 4))
    for i in range(min(10, len(paths))):
        img = cv2.imread(paths[i])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        plt.subplot(2, 5, i+1)
        plt.imshow(img.astype(np.uint8))
        label = "Bird" if labels[i] == 0 else "Drone"
        plt.title(f"Class: {label}")
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"{REPORTS_DIR}/{split_name}_samples.png", dpi=150)
    plt.close()

def plot_class_distribution(y_train, y_valid, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    splits = [(y_train, "Train"), (y_valid, "Valid"), (y_test, "Test")]
    for ax, (y, name) in zip(axes, splits):
        bird_count = np.sum(y == 0)
        drone_count = np.sum(y == 1)
        ax.bar(['Bird', 'Drone'], [bird_count, drone_count], color=['skyblue', 'salmon'])
        ax.set_title(f'{name}: Bird={bird_count}, Drone={drone_count}')
        ax.set_ylabel('Count')
    plt.tight_layout()
    plt.savefig(f"{REPORTS_DIR}/class_distribution.png", dpi=150)
    plt.close()

def load_all():
    print("Loading data paths...")
    train_paths, train_labels = get_paths_and_labels("train")
    valid_paths, valid_labels = get_paths_and_labels("valid")
    test_paths, test_labels = get_paths_and_labels("test")
    
    visualize_samples(train_paths, train_labels, "train")
    plot_class_distribution(train_labels, valid_labels, test_labels)
    
    return (train_paths, train_labels), (valid_paths, valid_labels), (test_paths, test_labels)