from minisom import MiniSom
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import MinMaxScaler

# 3. Utilizando outro Dataset 
data, target = load_breast_cancer(return_X_y=True)

# É fundamental normalizar os dados para que o cálculo de distância funcione bem
scaler = MinMaxScaler()
data_normalized = scaler.fit_transform(data)

# 1 e 2. Alterando a Topologia, Sigma e Eta
# Experimente mudar topology para 'rectangular', e variar sigma e learning_rate
som = MiniSom(x=12, y=12, input_len=data.shape[1],
              sigma=2.5, learning_rate=0.7, 
              topology='hexagonal', random_seed=42)

# Inicialização e Treinamento
som.random_weights_init(data_normalized)
som.train_random(data_normalized, num_iteration=5000)

# Avaliação do modelo
erro_quantizacao = som.quantization_error(data_normalized)
erro_topografico = som.topographic_error(data_normalized)

print(f"Erro de Quantização: {erro_quantizacao:.4f}")
print(f"Erro Topográfico: {erro_topografico:.4f}")

# Visualização da U-Matrix para ver as separações (clusters)
plt.figure(figsize=(8, 8))

# distance_map() gera a U-Matrix, medindo a distância entre os vizinhos
plt.pcolor(som.distance_map().T, cmap='Blues') 
plt.colorbar(label='Distância Média')
plt.title("U-Matrix (Topologia Hexagonal)")
plt.show()