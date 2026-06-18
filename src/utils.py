import matplotlib.pyplot as plt

def plot_history(history, title="Training History"):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['val_loss'], label='Validation Loss', color = 'red')
    plt.plot(history.history['loss'], label='Training Loss', color = 'green')
    plt.title(f"{title} - Loss Plot")
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color = 'red')
    plt.plot(history.history['accuracy'], label='Training Accuracy', color = 'green')
    plt.title(f"{title} - Accuracy Plot")
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()

__all__ = ['plot_history']