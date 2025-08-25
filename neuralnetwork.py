import random
import copy
import math

class Network:

    def __init__(self, layerCount):
        self.layerCount = layerCount
        self.layers = [Layer(layerCount[i], layerCount[i + 1])
                       for i in range(len(layerCount) - 1)]

    def __str__(self):
        layer_strings = [str(layer) for layer in self.layers]
        return "".join(layer_strings)

    def feedforward(self, _input):
        output = _input
        for layer in self.layers:
            output = layer.feedforward(output)
        return output

    def backpropagate(self, x_input, y_target, learning_rate=0.5):
        # --- Forward pass ---
        activations = [x_input]  # store activations layer by layer
        zs = []  # store weighted sums (z = w*input + b)

        current_input = x_input
        for layer in self.layers:
            z = []
            output = []
            for i in range(len(layer.outputs)):
                weighted_sum = sum(current_input[j] * layer.weights[i][j] for j in range(len(current_input))) + layer.biases[i]
                z.append(weighted_sum)
                output.append(sigmoid(weighted_sum))
            zs.append(z)
            activations.append(output)
            current_input = output

        # --- Backward pass ---
        # Initialize delta list
        deltas = [None] * len(self.layers)

        # Output layer delta
        last_layer_index = len(self.layers) - 1
        deltas[last_layer_index] = [
                (activations[-1][i] - y_target[i]) * sigmoid_derivative(zs[-1][i])
                for i in range(len(y_target))
                ]

        # Hidden layers delta
        for l in range(len(self.layers) - 2, -1, -1):  # from second last -> first
            layer = self.layers[l]
            next_layer = self.layers[l + 1]
            delta = []
            for i in range(len(layer.outputs)):
                error = 0
                for j in range(len(next_layer.outputs)):
                    error += next_layer.weights[j][i] * deltas[l + 1][j]
                delta.append(error * sigmoid_derivative(zs[l][i]))
            deltas[l] = delta

        # --- Update weights and biases ---
        for l, layer in enumerate(self.layers):
            for i in range(len(layer.outputs)):
                for j in range(len(layer.inputs)):
                    layer.weights[i][j] -= learning_rate * deltas[l][i] * activations[l][j]
                layer.biases[i] -= learning_rate * deltas[l][i]

class Layer:

    def __init__(self, inputCount, outputCount):
        self.inputs = [None] * inputCount
        self.outputs = [None] * outputCount
        self.biases = [None] * outputCount
        self.weights = [[]] 
        self.randomise()

    def __str__(self):
        return f"""INPUTS:
        {self.inputs}
        OUTPUTS: 
        {self.outputs}
        BIASES:
        {self.biases}
        WEIGHTS:
        {self.weights}"""

    def randomise(self):
        self.biases = [random.random() for x in self.biases]
        self.weights = [[random.random() for x in self.inputs] for y in self.outputs]

    def feedforward(self, _input):
        self.inputs = _input
        for i in range(len(self.outputs)):
            sum = 0
            for j in range(len(self.inputs)):
                sum += self.inputs[j] * self.weights[i][j]
            self.outputs[i] = sigmoid(sum + self.biases[i])
        return self.outputs

class DQN:
    def __init__(self, layers):
        self.buffer = []
        self.batchSize = 8 
        self.epsilon = 1
        self.episodeCount = 0
        self.buffer_max_size = 1000
        self.wins = 0
        self.network = Network(layers)
        self.tNetwork = copy.deepcopy(self.network)
    def get_action(self, state, valid_actions, tol=1e-6):
        q_values = self.network.feedforward(state)
        if random.random() < self.epsilon:
            # Exploration: pick a random valid action
            return random.choice(valid_actions)
        else:
            # Exploitation: pick the action(s) with highest Q-value among valid actions
            max_q = max(q_values[i] for i in valid_actions)
            candidates = [i for i in valid_actions if abs(q_values[i] - max_q) < tol]
            return random.choice(candidates)

    def feedback(self, data):
        self.buffer.append(data)
        if len(self.buffer) > self.buffer_max_size:
            self.buffer.pop()
        if data[4] == True:
            self.epsilon *= 0.995 
            self.episodeCount+=1
            if data[2] == 10:
                self.wins+=1
            if self.episodeCount > 0:
            if self.episodeCount % 20 == 0:
                self.tNetwork = copy.deepcopy(self.network)
        if len(self.buffer) > self.batchSize:
            batch = random.sample(self.buffer, self.batchSize)
            for entry in batch:
                self.compute_batch(entry)
    def compute_batch(self, batch, gamma = 0.95):
        state, action, reward, next_state, done = batch
        predicted_q = self.network.feedforward(state)

        target_q = predicted_q[:]



        if done:
            target_q[action] = reward
        else:
            target_q[action] = reward + gamma * max(self.tNetwork.feedforward(next_state))
        self.network.backpropagate(state, target_q)

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)
