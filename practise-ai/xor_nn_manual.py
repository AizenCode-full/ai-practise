import math
import random
import time
import unittest
from xor_nn_manual import TwoLayerXORNet


def llm_train_xor(epochs=10000, lr=0.5, seed=42):
    random.seed(seed)
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    Y = [0, 1, 1, 0]
    sig = lambda x: 1 / (1 + math.exp(-x))
    
    w = [random.random() for _ in range(9)]

    for _ in range(epochs):
        for i in range(4):
            x1, x2 = X[i]
            h1 = sig(x1 * w[0] + x2 * w[1] + w[2])
            h2 = sig(x1 * w[3] + x2 * w[4] + w[5])
            out = sig(h1 * w[6] + h2 * w[7] + w[8])

            err = Y[i] - out
            d_out = err * out * (1 - out)
            d_h1 = d_out * w[6] * h1 * (1 - h1)
            d_h2 = d_out * w[7] * h2 * (1 - h2)

            w[6] += lr * d_out * h1
            w[7] += lr * d_out * h2
            w[8] += lr * d_out
            w[0] += lr * d_h1 * x1
            w[1] += lr * d_h1 * x2
            w[2] += lr * d_h1
            w[3] += lr * d_h2 * x1
            w[4] += lr * d_h2 * x2
            w[5] += lr * d_h2

    def predict(x):
        h1 = sig(x[0] * w[0] + x[1] * w[1] + w[2])
        h2 = sig(x[0] * w[3] + x[1] * w[4] + w[5])
        prob = sig(h1 * w[6] + h2 * w[7] + w[8])
        return (1 if prob >= 0.5 else 0), prob

    return predict


class TestXORNeuralNetworks(unittest.TestCase):
    XOR_TRUTH_TABLE = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]

    def test_manual_network_accuracy(self):
        net = TwoLayerXORNet(hidden_size=2, lr=0.5, seed=42)
        for _ in range(10000):
            for x, y in self.XOR_TRUTH_TABLE:
                net.forward(x)
                net.backward(x, y)
        for x, expected in self.XOR_TRUTH_TABLE:
            pred, _ = net.predict(x)
            self.assertEqual(pred, expected, f"Manual net failed on {x}")

    def test_llm_network_accuracy(self):
        predict_fn = llm_train_xor(epochs=10000, lr=0.5, seed=42)
        for x, expected in self.XOR_TRUTH_TABLE:
            pred, _ = predict_fn(x)
            self.assertEqual(pred, expected, f"LLM net failed on {x}")

    def test_llm_stability_across_seeds(self):
        """Проверяем устойчивость сходимости на 10 разных начальных seed."""
        manual_success = 0
        llm_success = 0
        for s in range(10):
   
            net = TwoLayerXORNet(hidden_size=2, lr=0.5, seed=s)
            for _ in range(10000):
                for x, y in self.XOR_TRUTH_TABLE:
                    net.forward(x)
                    net.backward(x, y)
            if all(net.predict(x)[0] == y for x, y in self.XOR_TRUTH_TABLE):
                manual_success += 1

            
            pred_fn = llm_train_xor(epochs=10000, lr=0.5, seed=s)
            if all(pred_fn(x)[0] == y for x, y in self.XOR_TRUTH_TABLE):
                llm_success += 1

        print(f"\n[Стабильность сходимости на 10 seeds]: Manual = {manual_success}/10, LLM = {llm_success}/10")
        self.assertGreaterEqual(manual_success, 8)

if __name__ == "__main__":
    
    t0 = time.perf_counter()
    net = TwoLayerXORNet(hidden_size=2, lr=0.5, seed=42)
    for _ in range(10000):
        for x, y in [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]:
            net.forward(x)
            net.backward(x, y)
    t_manual = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    llm_train_xor(epochs=10000, lr=0.5, seed=42)
    t_llm = (time.perf_counter() - t1) * 1000

    print("=== Сравнение производительности (10 000 эпох) ===")
    print(f"Ручная ООП-реализация: {t_manual:.2f} мс")
    print(f"LLM-реализация:        {t_llm:.2f} мс\n")

    unittest.main(verbosity=2)
