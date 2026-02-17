#pragma once
#include <Windows.h>
#include <iostream>
#include <filesystem>
#include <sstream>
#include <cstdio>
#include <list>



using namespace std::filesystem;
using namespace std;


inline static bool doesExists(const string path)
{
    return std::filesystem::exists(path);
}



class CompressionNetwork
{
private:
    vector<std::vector<double>> _weights;
    vector<std::vector<double>> _biases;
    int _hiddenLayers;
    int _inputs;
    double _learningrate;

    double static ouput(vector<double> inputs, vector<double> weights, double bias)
    {
        double num;
        for (int i = 0; i < inputs.size(); i++)
        {
            num = num + (inputs[i] * weights[i]);
        }
        return ReLU(num + bias);
    }
    double static sigmoid(double x) {
        return 1 / (1 + std::exp(-x));
    }

    float static ReLU(float x) {
        return x < 0 ? 0 : x;
    }


public:
    CompressionNetwork(int numInputs, int numHiddenLayers, int layers) {
        _hiddenLayers = layers;
        _inputs = numInputs;
        _learningrate = 0.00001;


        // Initialize weights and biases here
    // This is a simplified example. In practice, you would initialize random values
        _weights.resize(layers + 1); // +1 for the output layer
        _biases.resize(layers + 1);
        for (auto& w : _weights) {
            std::generate(w.begin(), w.end(), []() { return static_cast<double>(rand()) / RAND_MAX; });
        }
        for (auto& b : _biases) {
            b.resize(1); // Only one bias per layer
            std::fill(b.begin(), b.end(), 0.0); // Initialize to zeros
        }
    }


    bool RunCycle(vector<double> input)
    {
        if (input.size() != _inputs)
        {
            printf("sollte %d inputs sein, sind: %s", _inputs, input.size());
            return NULL;
        }

        vector<double> state = input;

        for (int i = 0; i <= _hiddenLayers; i++)
        {
            vector<double> _layerstate;
            for (int b = 0; b <= _inputs; b++)
            {
                _layerstate[b] = ouput(state, _weights[i], _biases[i][b]);
            }
            state = _layerstate;
        }

        return ouput(state, _weights.rbegin()[0], 0.5);

    }


};