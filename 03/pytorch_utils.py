import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

import mnist_loader


def load_mnist():
    """MNIST as tensors: 50,000 training, 10,000 validation and 10,000 test images.

    Every image is a vector of 784 pixels in [0, 1], as in the EDF exercises. The validation images are the
    last 10,000 of the 60,000 training images of MNIST.
    """
    images, labels = mnist_loader.load_mnist(section='training')
    test_images, test_labels = mnist_loader.load_mnist(section='testing')
    x = torch.tensor(images.reshape(len(images), -1), dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    test_x = torch.tensor(test_images.reshape(len(test_images), -1), dtype=torch.float32)
    test_y = torch.tensor(test_labels, dtype=torch.long)
    return x[:50000], y[:50000], x[50000:], y[50000:], test_x, test_y


def evaluate(model, x, y):
    """Classification error (in %) and cross-entropy loss of the model on the data x, y."""
    model.eval()   # evaluation mode: batch norm uses the running averages, dropout is switched off
    with torch.no_grad():
        scores = model(x)
        loss = F.cross_entropy(scores, y).item()
        error = 100 * (scores.argmax(dim=1) != y).float().mean().item()
    return error, loss


def plot_curves(histories, key='val_err', ylabel='validation error (%)'):
    """Plots one curve per training run. histories is a dictionary: name of the run -> history."""
    for name, history in histories.items():
        plt.plot(range(1, len(history[key]) + 1), history[key], marker='o', markersize=3, label=name)
    plt.yscale('log')
    if key.endswith('err'):
        plt.ylim(1, 100)
        plt.yticks([1, 2, 5, 10, 20, 50, 100], ['1', '2', '5', '10', '20', '50', '100'])
    plt.xlabel('epochs')
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.legend()
    plt.show()
    plt.close()


def plot_sweep(sweeps, xlabel):
    """Plots the final training and validation loss and error against a hyperparameter.

    sweeps is a dictionary: name -> (list of values of the hyperparameter, list of histories).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, ylabel in [(axes[0], 'loss', 'loss'), (axes[1], 'err', 'error (%)')]:
        for i, (name, (values, histories)) in enumerate(sweeps.items()):
            color = f'C{i}'
            ax.plot(values, [h['val_' + key][-1] for h in histories], marker='o', color=color, label=f'{name}, validation')
            ax.plot(values, [h['train_' + key][-1] for h in histories], marker='o', color=color, linestyle='--', label=f'{name}, training')
        ax.set_xscale('log')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True)
    # errors on a logarithmic axis from 0.1 % to 100 %
    axes[1].set_yscale('log')
    axes[1].set_ylim(0.1, 100)
    axes[1].set_yticks([0.1, 1, 2, 5, 10, 20, 50, 100], ['0.1', '1', '2', '5', '10', '20', '50', '100'])
    axes[0].set_ylim(bottom=0)
    axes[0].legend()
    plt.show()
    plt.close()
