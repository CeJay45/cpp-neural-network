#include <iostream>
#include "NeuralNetwork.hpp"
#include <vector>
#include <cstdio>

#include <stdio.h>
#include "device_launch_parameters.h"


template<typename T>
__global__ void MultiplyWithCuda(T* c, const T* a, const T* b, int cols_a, int rows_a, int cols_b) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < cols_b && row < rows_a) {
        T result = 0;
        for (int i = 0; i < cols_a; i++) {
            result += a[row * cols_a + i] * b[i * cols_b + col];
        }
        c[row * cols_b + col] = result;
    }
}

template<typename T>
__global__ void CudaAdd(T* c, const T* a, const T* b, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        c[index] = a[index] + b[index];
    }
}


int main()
{


    std::vector<uint32_t> topology = { 2,50,50,20,1 };
    sp::SimpleNeuralNetwork nn(topology, 0.1);

    std::vector<std::vector<float>> targetInputs = {
        {0.0f, 0.0f},
        {1.0f, 1.0f},
        {1.0f, 0.0f},
        {0.0f, 1.0f}
    };
    std::vector<std::vector<float>> targetOutputs = {
        {0.001f},
        {0.00001f},
        {0.69f},
        {0.000003f}
    };

    uint32_t epoch = 1000000;

    std::cout << "training start\n";

    for (uint32_t i = 0; i < epoch; i++)
    {
        uint32_t index = i % 4;
        nn.feedForword(targetInputs[index]);
        nn.backPropagate(targetOutputs[index]);
    }

    std::cout << "training complete\n";


    for (std::vector<float> input : targetInputs)
    {
        nn.feedForword(input);
        std::vector<float> preds = nn.getPredictions();
        std::cout << input[0] << "," << input[1] << " => " << preds[0] << std::endl;
    }

    

    return 0;
}