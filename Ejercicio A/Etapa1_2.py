import numpy as np
import matplotlib.pyplot as plt
import random
import pandas as pd
np.random.seed(42) 


def z_score(a):
    mean = np.mean(a, axis=0)
    ds = np.std(a, axis=0)
    a_norm = (a - mean) / ds
    return a_norm

def normal_equation(x,y):
    """
    Solución analitica para encontrar los pesos de la función.
    """
    w = np.linalg.inv(x.T @ x) @ x.T @ y
    return w

def predecir(x, w):
    return np.dot(x, w)

def mse_loss(x,y,w):
    #Mean squared error= 1/N* (yhat-y)^2

    y_hat = predecir(x,w)
    mse = 0
    for i in range(len(x)):
        mse = mse+((y_hat[i]-y[i])**2)

    return mse/len(x)


def gradiente_mse(x,y,w):
    """
    Calcula el gradiente de la función de pérdida MSE con respecto a w
    """
    # En forma matricial : dJ/dw = (2/N)* XT*(yhat-y)

    y_hat = predecir(x,w)
    error = y_hat - y
    dw = (2/len(x)) * np.dot(x.T, error)
    return dw

def gradient_descent(x,y,w_0,alpha,epochs,imprimir,print_interval=500):
    """
    Optimizacion por gradiente decendiente
    """
    print("Gradiente decendiente: ==========================")

    w = np.copy(w_0)
    mse_history = []  # Para guardar el MSE en cada iteración

    if imprimir:

        print("Iteraciónes de entrenamiento: ==========================")
        print(f"{'Epoch':>6} | {'w':>10} | {'MSE':>15}")
        print("------+------------+------------+-----------------")

    for i in range(epochs):
        dw= gradiente_mse(x,y,w)

        #Actualizacion de pesos:  
        w = w - alpha*dw

        mse = mse_loss(x,y,w)
        mse_history.append(mse)  # Guardar MSE

        if ((i+1) % print_interval == 0 or i == 0) and imprimir:
            print(f"{i+1:6d} | {str(np.round(w, 4)):>30} | {mse:15.4f}")

    print("Entrenamiento completado: ==========================")
    print(f"Modelo final: w = {np.round(w, 4)}")
    return w, mse_history


# 4. Preprocesamiento de datos

# Construir matriz X:
df = pd.read_csv("Ejercicio A/Precio_de_vivienda.csv")
X = df.iloc[:, :-1].values
y = np.array(df.iloc[:, -1].values)

# Variables normalizadas.
# Guardar media y desviación estándar de X para normalizar predicciones después
X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)
X_norm = z_score(X)
X_norm = np.column_stack([np.ones(len(X_norm)), X_norm])

# Guardar media y desviación estándar de y para desnormalizar después
y_mean = np.mean(y)
y_std = np.std(y)
y_norm = z_score(y)

#5. Ecuación normal

w_analitica = np.round(normal_equation(X_norm, y_norm),4)
print(w_analitica)

#6. Gradiente descendiente:
# Valores iniciales: 

w_0 = np.zeros(5)
LR = 0.01
epochs = 5000

#Llamar a la funcion de gradiente descendiente:
w_final, mse_history = gradient_descent(X_norm, y_norm, w_0, LR, epochs, imprimir=True)

#Imprimir Valores finales: 
print(f"Modelo final: w = {np.round(w_final, 4)}")

#Predicción, casa de 120 m2, 3 habitaciones, 10 años de antiguedad, 7km del centro:
datos_pred = np.array([120, 3, 10, 7])  # Valores reales sin el 1 (bias)

# Normalizar los datos de predicción usando la media y desviación del entrenamiento
datos_pred_norm = (datos_pred - X_mean) / X_std

# Agregar el bias (1) al inicio
datos_pred_norm = np.concatenate([[1], datos_pred_norm])

# Hacer la predicción con datos normalizados
Prediccion_norm = np.dot(w_final, datos_pred_norm)

# Desnormalizar el resultado
Prediccion = np.round(Prediccion_norm * y_std + y_mean, 2)

print(f"Prediccion del precio de la vivienda final: {Prediccion} $$")
