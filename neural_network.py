# Simple Neural Network from Scratch
# No machine learning libraries needed!

import random
import math

# activation function - makes the neuron "fire" or not
def sigmoid(x):
    # this keeps the output between 0 and 1
    return 1 / (1 + math.exp(-x))

# derivative of sigmoid for backpropagation
def sigmoid_derivative(x):
    return x * (1 - x)
#Why we need it: Used in backpropagation to figure out how much to adjust weights. 
#The derivative tells us "how sensitive is the output to changes in the input?"


class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        # initialize random weights
        # weights connect neurons from one layer to the next
        self.weights_input_hidden = []
        for i in range(input_size):
            row = []
            for j in range(hidden_size):
                row.append(random.uniform(-1, 1))
            self.weights_input_hidden.append(row)

        self.weights_hidden_output = []
        for i in range(hidden_size):
            row = []
            for j in range(output_size):
                row.append(random.uniform(-1, 1))
            self.weights_hidden_output.append(row)

        # biases help adjust the output
        self.bias_hidden = [random.uniform(-1, 1) for _ in range(hidden_size)]
        self.bias_output = [random.uniform(-1, 1) for _ in range(output_size)]

        #High bias = neuron activates easier
        #Low bias = neuron needs more input to activate

        self.learning_rate = 0.5
        #Controls how big the weight adjustments are during training.
        #Too high (like 10): Network learns fast but might overshoot
        #Too low (like 0.001): Network learns slowly but more accurately
        #0.5 is a good middle ground

    def feedforward(self, inputs):
        # calculate hidden layer
        self.hidden = []
        for j in range(len(self.bias_hidden)): #for each hidden neuron
            sum_value = 0
            for i in range(len(inputs)):
                sum_value += inputs[i] * self.weights_input_hidden[i][j]
            sum_value += self.bias_hidden[j]
            self.hidden.append(sigmoid(sum_value))

            #take inputs, multiply by weights, add bias
            #apply sigmoid to get a value between 0 and 1
            #store in self.hidden

        #same process but now hidden layer values are the inputs
        # calculate output layer
        self.output = []
        for j in range(len(self.bias_output)):
            sum_value = 0
            for i in range(len(self.hidden)):
                sum_value += self.hidden[i] * self.weights_hidden_output[i][j]
            sum_value += self.bias_output[j]
            self.output.append(sigmoid(sum_value))

        return self.output
    
        #The output is the network's guess - which is initially random because weights are random



    def train(self, inputs, target):
        # first get the prediction
        self.feedforward(inputs)

        # calculate output layer error, How wrong was the network?
        output_errors = []
        for i in range(len(self.output)):
            error = target[i] - self.output[i]
            output_errors.append(error)

        # calculate output layer gradients
        #Gradient = How much and in which direction to adjust the weights
        #Uses calculus (the derivative) to figure this out
        #Learning rate (0.5) controls how big the steps are
        output_gradients = []
        for i in range(len(self.output)):
            gradient = output_errors[i] * sigmoid_derivative(self.output[i])
            gradient *= self.learning_rate
            output_gradients.append(gradient)

        # update weights between hidden and output
        for i in range(len(self.hidden)):
            for j in range(len(self.output)):
                delta = output_gradients[j] * self.hidden[i]
                self.weights_hidden_output[i][j] += delta

        # update output biases
        for i in range(len(self.bias_output)):
            self.bias_output[i] += output_gradients[i]

        # calculate hidden layer errors
        #Calculate how much the hidden layer contributed to the error
        hidden_errors = []
        for i in range(len(self.hidden)):
            error = 0
            for j in range(len(self.output)):
                error += output_errors[j] * self.weights_hidden_output[i][j]
            hidden_errors.append(error)

        # calculate hidden layer gradients
        hidden_gradients = []
        for i in range(len(self.hidden)):
            gradient = hidden_errors[i] * sigmoid_derivative(self.hidden[i])
            gradient *= self.learning_rate
            hidden_gradients.append(gradient)

        # update weights between input and hidden
        for i in range(len(inputs)):
            for j in range(len(self.hidden)):
                delta = hidden_gradients[j] * inputs[i]
                self.weights_input_hidden[i][j] += delta

        # update hidden biases
        for i in range(len(self.bias_hidden)):
            self.bias_hidden[i] += hidden_gradients[i]
