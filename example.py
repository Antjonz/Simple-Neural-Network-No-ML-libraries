# Example: Training a neural network to learn XOR
# XOR is a classic problem - output is 1 when inputs are different

from neural_network import NeuralNetwork

# create a neural network
# 2 inputs, 4 hidden neurons, 1 output
nn = NeuralNetwork(2, 4, 1)

# training data for XOR
# [0,0] -> 0
# [0,1] -> 1
# [1,0] -> 1
# [1,1] -> 0
training_data = [
    ([0, 0], [0]), # We tell it: when input is [0,0], answer should be 0
    ([0, 1], [1]),
    ([1, 0], [1]),
    ([1, 1], [0])
]

print("Training the neural network...")
print()

# train for 10000 iterations
for epoch in range(10000):
    for inputs, target in training_data:
        nn.train(inputs, target)

    # print progress every 2000 epochs
    if epoch % 2000 == 0:
        print(f"Epoch {epoch}")

print()
print("Training complete!")
print()
print("Testing the network:")
print()

# test the network
for inputs, expected in training_data:
    prediction = nn.feedforward(inputs)
    print(f"Input: {inputs} -> Output: {prediction[0]:.4f} (expected: {expected[0]})")
