# Tensor++

Librería de tensores en C++ para operaciones matemáticas y redes neuronales.

## Compilación

```bash
g++ main.cpp Tensor.cpp -o tensor -std=c++17
```

## Ejecución

```bash
./tensor
```

## Características

- Tensores de hasta 3 dimensiones
- Operaciones: suma, resta, multiplicación
- Funciones de activación: ReLU, Sigmoid
- Multiplicación matricial (matmul)
- Modificación de forma (view, unsqueeze)

## Contenido

- `Tensor.h` - Interfaz
- `Tensor.cpp` - Implementación
- `main.cpp` - Red neuronal demostrativa
- `CMakeLists.txt` - Build



