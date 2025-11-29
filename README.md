# Simple Neural Network (No ML Libraries)

A super simple neural network built from scratch using only Python - no TensorFlow, PyTorch, or any ML libraries

## What is this?

This is a learning project to understand how neural networks actually work under the hood. It implements a basic feedforward neural network with backpropagation.

## Files

- `neural_network.py` - The main neural network class
- `example.py` - Example that trains the network to learn XOR

## How to run

Just run the example:
```
python example.py
```

## What it does

The neural network learns the XOR function:
- Input: [0, 0] → Output: 0
- Input: [0, 1] → Output: 1
- Input: [1, 0] → Output: 1
- Input: [1, 1] → Output: 0

## How it works

1. **Feedforward**: Data goes through the network from input → hidden layer → output
2. **Backpropagation**: The network learns by adjusting weights based on its mistakes
3. **Sigmoid activation**: Keeps neuron outputs between 0 and 1

## What I learned

- How neural networks actually compute predictions
- How backpropagation adjusts weights to minimize error
- Why we need activation functions


## How it works, detailed picture

Let me trace through ONE training iteration: Iteration 1:

1.Weights are random: [0.3, -0.7, 0.2, ...]
2.Input [0, 1], expected output [1]
3.Network guesses: 0.45 (wrong!)
4.Error: 1 - 0.45 = 0.55
5.Adjust weights slightly to make output higher next time
6.New weights: [0.31, -0.68, 0.22, ...]

Iteration 2:
1.Input [0, 1] again
2.Network guesses: 0.52 (better!)
3.Error: 1 - 0.52 = 0.48 (smaller error)
4.Adjust weights again
5.New weights: [0.32, -0.66, 0.24, ...]

After 10,000 iterations:
1.Input [0, 1]
2.Network guesses: 0.9884 (almost perfect!)
3.Error: 1 - 0.9884 = 0.0116 (tiny!)

## Results

![Training Results](Screenshot1.png)
