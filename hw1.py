"""
Docstring for HW1
hw1.py

Objectives:
    - Using pytorch, implement a simple, shallow neural network that solves mnist
    - Incorporate custom performance metrics to the model evaluation process?
    - Perform a large batch of experiments. This batch will cover the cartesian
      product of rotations through folds and training set sizes
    - Uses W&B to track full set of experiments
    - Implement code that brings results from batch of experiments into a single analysis.
    
    OPTIONAL
    - Use the supercomputer.
"""
# pylint: disable=W0105,C0301

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt

class NeuralNetwork(nn.Module):
    """
    class: NeuralNetwork

    Basic class (inherited from nn.Module) for a deep learning model
    """
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )

        self.learning_rate = 1e-3
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate)

    def forward(self, x):
        """
        Docstring for forward

        :param x: input logits to model
        """
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

    def train_loop(self, dataloader):
        """
        a
        """
        batch_size=64
        size = len(dataloader.dataset)
        self.train() # set to training mode
        for batch, (X, y) in enumerate(dataloader):
            pred = self(X)
            loss = self.loss_fn(pred, y)

            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

            if batch % 100 == 0:
                loss, current = loss.item(), batch * batch_size + len(X)
                print(f'loss: {loss:>7f}  [{current:>5d}/{size:>5d}]')

def load_data(batch_size:int=64):
    """
    Docstring for load_data

    This function creates three dataloader objects from the FashionMNIST
    dataset, implelmented by pytorch. It's in a ((85,15),15) split
    ((train,valid),test).
    """

    # Get the datasets
    full_train_data = datasets.FashionMNIST(
        root='datasets',
        train=True,
        download=True,
        transform=ToTensor()
    )

    test_data = datasets.FashionMNIST(
        root='datasets',
        train=False,
        download=True,
        transform=ToTensor()
    )

    # Display image and label for FashionMNIST.
    labels_map = {
        0: "T-Shirt",
        1: "Trouser",
        2: "Pullover",
        3: "Dress",
        4: "Coat",
        5: "Sandal",
        6: "Shirt",
        7: "Sneaker",
        8: "Bag",
        9: "Ankle Boot",
    }

    """
    Commentary:
        The FashionMNIST dataset from pytorch implements the FashionMNIST common
        dataset. <st>This dataset is in a "iterable/loader" style, which has a __len__
        function implemented. I want to create a train/test split of the data which
        is in a tuple of Tensors (data/label). This solution is to permutate the
        index values, then do a split of those tuples, which perserves the 
        data/label.</st> Turns out all I REALLY need to do is use the random_split
        function in torch.utils.data.
    """

    # Split the training dataset into a train/validation split using a 85/15 split
    # (This is the same as the split ratio used in pytorch)
    len_valid_split = int(0.85 * len(full_train_data))
    train_set, val_set = random_split(
        full_train_data,
        [len_valid_split, len(full_train_data)-len_valid_split])

    # Set up dataloaders for efficient iteration of the images during training
    train_dataloader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    valid_dataloader = DataLoader(val_set, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=True)

    """
    Commentary:
        This implementation of this function only creates dataloaders for
        serving the data for training. This function also contains disabled
        code for displaying the dataset in matplotlib. As new iterations of
        this code are committed, this function will be optimized.
    """

    return train_dataloader, valid_dataloader, test_dataloader, labels_map

def hw1():
    """
    hw1.py
    Primary structure code for hw1.

    Attempts to classify the FashionMNIST dataset with
    a basic, shallow DL network.
    """

    # Get the train/valid/test dataloaders from load_data
    train_dl, valid_dl, test_dl, labels_map = load_data(1)

    # Create the nerual network from a list of hyper-parameters
    model = NeuralNetwork()
    print(model)

    """
    Commentary:
        The dataloaders are created with a batch size parameter, this
        makes the shape of a dataloader: [2, 64, 1, 28, 28]
        2: data/labels (tuple)
        64: batch size, applies to data (64, 1, 28, 28)
            and labels: list[64]
        1, another batch dimension?
        28x28, data structure
        When I sample this data later, I need to grab only a single
        (1,28,28) tensor.
    """

    # Sample an item from the dataloader to verify it's working
    sample = next(iter(train_dl))
    train_sample_data = sample[0]     # data batch
    train_sample_label = sample[1]    # label batch
    train_single_data = train_sample_data[0]
    train_single_label = train_sample_label[0]

    logits = model(train_sample_data)
    print(logits)

    # softmax probs
    softmax = torch.softmax(logits, dim=1)
    print(f"Pred_probs: {softmax}")

    # Prediction on a training sample before/after training
    img = train_single_data[0].squeeze()
    label = train_single_label.item()

    """
    Commentary:
        The preceeding code creates a model and runs one random sample of the
        trainin data, predicting its label. At this point it's almost certainly
        wrong, but NBD. The model will eventually add the actual training.
    """

    for t in range(10):
        print(f'\nepoch: {t+1}\n---------------------')
        model.train_loop(train_dl)

    # Prediction on a training sample after training
    new_logits = model(train_sample_data)
    new_softmax = torch.softmax(new_logits, dim=1)

    plt.title(f"GUESS: {labels_map[int(torch.argmax(softmax).item())]} | NEW GUESS: {labels_map[int(torch.argmax(new_softmax).item())]} | ACTUAL: {labels_map[label]}")
    plt.imshow(img, cmap="gray")
    plt.show()

hw1()
