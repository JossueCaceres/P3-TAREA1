#include "Tensor.h"
#include <iostream>

int main() {
    std::cout << "=== TENSOR++ - Red Neuronal ===" << std::endl;
    std::cout << std::endl;

    try {
        std::cout << "Paso 1: Crear entrada (1000x20x20)" << std::endl;
        Tensor entrada = Tensor::random({1000, 20, 20}, -1.0, 1.0);
        std::cout << "  Forma: (1000, 20, 20)" << std::endl;
        std::cout << std::endl;

        std::cout << "Paso 2: Redimensionar a (1000x400)" << std::endl;
        entrada = entrada.view({1000, 400});
        std::cout << "  Forma: (1000, 400)" << std::endl;
        std::cout << std::endl;

        std::cout << "Paso 3: Multiplicar por pesos W1 (400x100)" << std::endl;
        Tensor pesos1 = Tensor::random({400, 100}, -0.1, 0.1);
        Tensor resultado1 = matmul(entrada, pesos1);
        std::cout << "  Forma: (1000, 100)" << std::endl;
        std::cout << std::endl;

        std::cout << "Paso 4: Agregar sesgo b1 (1x100)" << std::endl;
        Tensor sesgo1 = Tensor::random({1, 100}, -0.01, 0.01);
        std::vector<double> sesgo1_expandido;
        const double* datos_sesgo1 = sesgo1.getData();
        for (size_t i = 0; i < 1000; ++i) {
            for (size_t j = 0; j < 100; ++j) {
                sesgo1_expandido.push_back(datos_sesgo1[j]);
            }
        }
        Tensor sesgo1_exp({1000, 100}, sesgo1_expandido);
        Tensor activacion1 = resultado1 + sesgo1_exp;
        std::cout << "  Forma: (1000, 100)" << std::endl;
        std::cout << std::endl;

        std::cout << "Paso 5: Aplicar ReLU" << std::endl;
        ReLU relu;
        Tensor oculta1 = activacion1.apply(relu);
        std::cout << "  Forma: (1000, 100)" << std::endl;
        std::cout << std::endl;

        std::cout << "Paso 6: Multiplicar por pesos W2 (100x10)" << std::endl;
        Tensor pesos2 = Tensor::random({100, 10}, -0.1, 0.1);
        Tensor resultado2 = matmul(oculta1, pesos2);
        std::cout << "  Forma: (1000, 10)" << std::endl;
        std::cout << std::endl;

        std::cout << "Paso 7: Agregar sesgo b2 (1x10)" << std::endl;
        Tensor sesgo2 = Tensor::random({1, 10}, -0.01, 0.01);
        std::vector<double> sesgo2_expandido;
        const double* datos_sesgo2 = sesgo2.getData();
        for (size_t i = 0; i < 1000; ++i) {
            for (size_t j = 0; j < 10; ++j) {
                sesgo2_expandido.push_back(datos_sesgo2[j]);
            }
        }
        Tensor sesgo2_exp({1000, 10}, sesgo2_expandido);
        Tensor activacion2 = resultado2 + sesgo2_exp;
        std::cout << "  Forma: (1000, 10)" << std::endl;
        std::cout << std::endl;

        std::cout << "Paso 8: Aplicar Sigmoid" << std::endl;
        Sigmoid sigmoid;
        Tensor salida = activacion2.apply(sigmoid);
        std::cout << "  Forma final: (1000, 10)" << std::endl;
        std::cout << std::endl;

        std::cout << "=== Red Neuronal completada ===" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
