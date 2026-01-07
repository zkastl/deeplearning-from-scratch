"""
main.py

Entrypoint for the program
"""
import torch

def main():
    """
    Docstring for main
    """
    x = torch.rand(5,3)
    print(x)

    print(torch.cuda.is_available())

main()
