# CIFAR-10 Image Classifier – CNN with PyTorch

Machine learning project with the goal of building, from scratch, a **Convolutional Neural Network (CNN)** capable of classifying images from the **CIFAR-10** dataset into 10 different categories.

The development covered the full pipeline of a machine learning project: exploring the data, preparing it for training, defining the network architecture, training the model, and evaluating it on images it has never seen.

## Technologies

- Python
- PyTorch
- Torchvision
- Matplotlib
- Jupyter Notebook

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) is a classic image classification dataset.

| Property       | Value                  |
|----------------|------------------------|
| Training set   | 50,000 images          |
| Test set       | 10,000 images          |
| Image size     | 32x32 pixels           |
| Channels       | 3 (RGB)                |
| Classes        | 10                     |

| Label | Class      |
|-------|------------|
| 0     | airplane   |
| 1     | automobile |
| 2     | bird       |
| 3     | cat        |
| 4     | deer       |
| 5     | dog        |
| 6     | frog       |
| 7     | horse      |
| 8     | ship       |
| 9     | truck      |

The dataset is downloaded automatically by `torchvision` into the `data/` folder the first time the code runs.

## Repository structure

```
.
├── exploration.ipynb   # Data exploration and analysis
├── dataset.py          # Data preparation (DataLoaders)
├── model.py            # CNN architecture
├── train.py            # Neural network training
├── evaluate.py         # Model evaluation
└── README.md
```

## Code

### `exploration.ipynb`

Notebook used to get to know the data before training anything. It loads CIFAR-10, accesses an image by its index and displays it with `matplotlib`, using the class name as the title.

Each image can be accessed as `treino[i]`, which returns the image and its label.

### `dataset.py`

Function `get_dataloaders()` that prepares the data for the network:

- Converts the images to tensors with `ToTensor()` (pixel values scaled to the 0–1 range).
- Loads the training and test sets from CIFAR-10.
- Returns two `DataLoader`s with **batch size of 100**:
  - Training: `shuffle=True`, so the order changes every epoch.
  - Test: `shuffle=False`.

### `model.py`

Class `CNN`, a small convolutional network with a single block:

| Layer                          | Output shape | Purpose                                  |
|--------------------------------|--------------|------------------------------------------|
| `Conv2d(3, 8, kernel_size=3)`  | 8 x 32 x 32  | Extracts visual patterns (edges, colors) |
| `ReLU`                         | 8 x 32 x 32  | Non-linearity                            |
| `MaxPool2d(2)`                 | 8 x 16 x 16  | Halves the height and width              |
| `Flatten`                      | 2048         | Turns the feature maps into a vector     |
| `Linear(8 * 16 * 16, 10)`      | 10           | One score per class                      |

### `train.py`

Trains the network and saves the result:

- **Loss function:** `CrossEntropyLoss`
- **Optimizer:** `SGD` with `lr=0.001` and `momentum=0.9`
- **Epochs:** configurable through `range(...)` in the training loop

In each batch, the training follows the 5 classic steps of PyTorch:

1. Forward pass (`net(imagens)`)
2. Loss calculation
3. `optimizer.zero_grad()`: clears old gradients
4. `loss.backward()`: computes the gradients
5. `optimizer.step()`: updates the weights

At the end, the trained weights are saved to `modelo.pth`.

### `evaluate.py`

Loads the weights from `modelo.pth` and measures the **accuracy on the test set**, using `net.eval()` and `torch.no_grad()`. For each image, the predicted class is the one with the highest score (`argmax`).

## Results

| Epochs | Test accuracy |
|--------|---------------|
| 5      | 40.1%         |
| 15     | 42.2%         |

Random guessing among 10 classes would give 10%, so the network clearly learned. The gain from training longer was small, which shows that the bottleneck is the **model size** (a single convolutional layer), not the training time.

## How to use

1. Install the dependencies:
   ```bash
   pip install torch torchvision matplotlib
   ```
2. Train the model (creates `modelo.pth`):
   ```bash
   python train.py
   ```
3. Evaluate the trained model:
   ```bash
   python evaluate.py
   ```
4. (Optional) Open `exploration.ipynb` to visualize the data.

> `evaluate.py` needs `modelo.pth` to exist, so always run `train.py` first.

## Possible improvements

- Add more `Conv2d → ReLU → MaxPool2d` blocks (remember to adjust the input size of the `Linear` layer).
- Add `BatchNorm2d` and `Dropout`.
- Normalize the images with `transforms.Normalize`.
- Apply data augmentation (`RandomHorizontalFlip`, `RandomCrop`).
- Show per-class accuracy and a confusion matrix in `evaluate.py`.

## Context

Machine learning study project, developed while learning how convolutional neural networks work.
