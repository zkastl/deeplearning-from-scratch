"""
Docstring for HW0
HW0.py

Objectives:
    - Using pytorch, implement a shallow DL network capable of learning to 
      reproduce a function.
    - Implement experiment control code that executes a single instance of
      a learning run and reports results to W&B
    
    OPTIONAL
    - Use the supercomputer to execute a set of experiments
    - Use W&B to bring results together from the different experiments so 
      they can be represented as a common set of figures.
"""
import pickle

def hw0():
    """
        Control function for the HW0 work. It's meant to be called by main.py
    """
    with open("./hw0_dataset.pkl", "rb") as fp:
        data = pickle.load(fp)
    
    return
