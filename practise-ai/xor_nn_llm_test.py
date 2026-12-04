import math
import random
import time

def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-500, min(500, z))))

def sigmoid_derivative(a):
   
    return a * (1.0 - a)

class TwoLayerXORNet:
    """Двухслойный перцептрон (2 -> 2 -> 1) с обучением методом обратного распространения ошибки."""
    def __init__(self, hidden_size=2, lr=0.5, seed=42):
        random.seed(seed)
        self.lr = lr
        self.hidden_size = hidden_size

 
        self.w1 = [[random.uniform(-1.0, 1.0) for _ in range(2)] for _ in range(hidden_size)]
        self.b1 = [0.0 for _ in range(hidden_size)]
        self.w2 = [random.uniform(-1.0, 1.0) for _ in range(hidden_size)]
        self.b2 = 0.0

    def forward(self, x):
        
        self.h = []
        for j in range(self.hidden_size):
            z1 = self.w1[j][0] * x[0] + self.w1[j][1] * x[1] + self.b1[j]
            self.h.append(sigmoid(z1))

     
        z2 = sum(self.w2[j] * self.h[j] for j in range(self.hidden_size)) + self.b2
        self.out = sigmoid(z2)
        return self.out

    def backward(self, x, y_true):
     
        error_out = self.out - y_true
        delta_out = error_out * sigmoid_derivative(self.out)

     
        delta_hidden = [
            (self.w2[j] * delta_out) * sigmoid_derivative(self.h[j])
            for j in range(self.hidden_size)
        ]

     
        for j in range(self.hidden_size):
            self.w2[j] -= self.lr * delta_out * self.h[j]
        self.b2 -= self.lr * delta_out

        
        for j in range(self.hidden_size):
            self.w1[j][0] -= self.lr * delta_hidden[j] * x[0]
            self.w1[j][1] -= self.lr * delta_hidden[j] * x[1]
            self.b1[j] -= self.lr * delta_hidden[j]

        return 0.5 * (error_out ** 2)

    def train(self, dataset, epochs=10000):
        start_time = time.perf_counter()
        for epoch in range(epochs):
            total_loss = 0.0
            for x, y in dataset:
                self.forward(x)
                total_loss += self.backward(x, y)
            if epoch % 2500 == 0 or epoch == epochs - 1:
                print(f"Эпоха {epoch:5d} | MSE Loss: {total_loss / len(dataset):.6f}")
        return (time.perf_counter() - start_time) * 1000

    def predict(self, x):
        prob = self.forward(x)
        return 1 if prob >= 0.5 else 0, prob

if __name__ == "__main__":
    xor_data = [
        ([0, 0], 0),
        ([0, 1], 1),
        ([1, 0], 1),
        ([1, 1], 0),
    ]

    print("Обучение ручной двухслойной сети (Manual Backprop) ")
    net = TwoLayerXORNet(hidden_size=2, lr=0.5, seed=42)
    elapsed_ms = net.train(xor_data, epochs=10000)

    print(f"\nВремя обучения: {elapsed_ms:.2f} мс")
    print(" Проверка предсказаний на таблице истинности XOR ")
    for x, y in xor_data:
        cls, prob = net.predict(x)
        print(f"Вход: {x} -> Ожидалось: {y} | Предсказано: {cls} (вероятность: {prob:.4f})")
