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
# pylint: disable=W0105

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt

def hw1():
    """
    hw1.py
    Primary structure code for hw1.

    Attempts to classify the FashionMNIST dataset with
    a basic, shallow DL network.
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

    # labels_map = {        
    #     0: "T-Shirt",
    #     1: "Trouser",
    #     2: "Pullover",
    #     3: "Dress",
    #     4: "Coat",
    #     5: "Sandal",
    #     6: "Shirt",
    #     7: "Sneaker",
    #     8: "Bag",
    #     9: "Ankle Boot",
    # }

    # figure = plt.figure(figsize=(8,8))
    # cols, rows = 3, 3
    # for i in range(1, cols * rows + 1):
    #     sample_idx = torch.randint(len(val_set), size=(1,)).item()
    #     img, label = val_set[sample_idx]
    #     figure.add_subplot(rows, cols, i)
    #     plt.title(labels_map[label])
    #     plt.axis("off")
    #     plt.imshow(img.squeeze(), cmap="gray")
    # plt.show()

    # Set up dataloaders for efficient iteration of the images during training
    train_dataloader = DataLoader(train_set, batch_size=64, shuffle=True)
    valid_dataloader = DataLoader(val_set, batch_size=64, shuffle=True)
    test_dataloader = DataLoader(test_data, batch_size=64, shuffle=True)

    # # Display image and label.
    # train_features, train_labels = next(iter(train_dataloader))
    # print(f"Feature batch shape: {train_features.size()}")
    # print(f"Labels batch shape: {train_labels.size()}")
    # img = train_features[0].squeeze()
    # label = train_labels[0]
    # plt.imshow(img, cmap="gray")
    # plt.show()
    # print(f"Label: {label}")

    """
    Commentary:
        This implementation of this function only creates dataloaders for
        serving the data for training. This function also contains disabled
        code for displaying the dataset in matplotlib. As new iterations of
        this code are committed, this function will be optimized.
    """

hw1()
