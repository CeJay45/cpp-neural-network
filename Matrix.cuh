#pragma once
#include <vector>
#include <iostream>
#include <iomanip>
#include <cassert>
#include <functional>
#include "device_launch_parameters.h"

template<typename T>
__global__ void MultiplyWithCuda(T* c, const T* a, const T* b, int cols_a, int rows_a, int cols_b);

template<typename T>
__global__ void CudaAdd(T* c, const T* a, const T* b, int size);

namespace sp
{



    template<typename T>
    class Matrix
    {
    public:
        uint32_t _cols;
        uint32_t _rows;
        std::vector<T> _vals;


    public:
        Matrix(uint32_t cols, uint32_t rows)
            : _cols(cols),
            _rows(rows),
            _vals({})
        {
            _vals.resize(rows * cols, T());
        }

        Matrix()
            : _cols(0),
            _rows(0),
            _vals({})
        {
        }

        T& at(uint32_t col, uint32_t row)
        {
            return _vals[row * _cols + col];
        }

        bool isSquare()
        {
            return _rows == _cols;
        }


        Matrix negetive()
        {
            Matrix output(_cols, _rows);
            for (uint32_t y = 0; y < output._rows; y++)
                for (uint32_t x = 0; x < output._cols; x++)
                {
                    output.at(x, y) = -at(x, y);
                }
            return output;
        }


        Matrix multiply(Matrix& target)
        {
            assert(_cols == target._rows);
            Matrix output(target._cols, _rows);
            for (uint32_t y = 0; y < output._rows; y++)
                for (uint32_t x = 0; x < output._cols; x++)
                {
                    T result = T();
                    for (uint32_t k = 0; k < _cols; k++)
                        result += at(k, y) * target.at(x, k);
                    output.at(x, y) = result;
                }
            return output;
        }
        
        template<typename T>
        Matrix<T> cudaMultiply(Matrix<T>& target) {
            assert(_cols == target._rows);

            // Allocate device memory
            T* d_a;
            T* d_b;
            T* d_c;
            int totalElementsA = _rows * _cols;
            int totalElementsB = target._rows * target._cols;
            int totalElementsC = _rows * target._cols;

            cudaMalloc((void**)&d_a, totalElementsA * sizeof(T));
            cudaMalloc((void**)&d_b, totalElementsB * sizeof(T));
            cudaMalloc((void**)&d_c, totalElementsC * sizeof(T));

            // Copy data from host to device
            cudaMemcpy(d_a, _vals.data(), totalElementsA * sizeof(T), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b, target._vals.data(), totalElementsB * sizeof(T), cudaMemcpyHostToDevice);

            // Define grid and block dimensions
            dim3 blockSize(16, 16); // You can adjust this based on your needs
            dim3 gridSize((target._cols + blockSize.x - 1) / blockSize.x,
                (_rows + blockSize.y - 1) / blockSize.y);

            // Launch the CUDA kernel
            MultiplyWithCuda << <gridSize, blockSize >> > (d_c, d_a, d_b, target._cols, _rows, target._cols);

            // Check for errors in kernel launch
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
            }

            // Copy the result back to the host
            Matrix<T> output(target._cols, _rows);
            cudaMemcpy(output._vals.data(), d_c, totalElementsC * sizeof(T), cudaMemcpyDeviceToHost);

            // Free device memory
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);

            return output;
        }

        Matrix multiplyElements(Matrix& target)
        {
            assert(_rows == target._rows && _cols == target._cols);
            Matrix output(_cols, _rows);
            for (uint32_t y = 0; y < output._rows; y++)
                for (uint32_t x = 0; x < output._cols; x++)
                {
                    output.at(x, y) = at(x, y) * target.at(x, y);
                }
            return output;
        }


        Matrix add(Matrix& target)
        {
            assert(_rows == target._rows && _cols == target._cols);
            Matrix output(_cols, _rows);
            for (uint32_t y = 0; y < output._rows; y++)
                for (uint32_t x = 0; x < output._cols; x++)
                {
                    output.at(x, y) = at(x, y) + target.at(x, y);
                }
            return output;
        }

        template<typename T>
        Matrix<T> CudaAdd(Matrix<T>& target) {
            assert(_rows == target._rows && _cols == target._cols);

            // Allocate device memory
            T* d_a;
            T* d_b;
            T* d_c;
            int totalElements = _rows * _cols;

            cudaMalloc((void**)&d_a, totalElements * sizeof(T));
            cudaMalloc((void**)&d_b, totalElements * sizeof(T));
            cudaMalloc((void**)&d_c, totalElements * sizeof(T));

            // Copy data from host to device
            cudaMemcpy(d_a, _vals.data(), totalElements * sizeof(T), cudaMemcpyHostToDevice);
            cudaMemcpy(d_b, target._vals.data(), totalElements * sizeof(T), cudaMemcpyHostToDevice);

            // Define grid and block dimensions
            int threadsPerBlock = 256;
            int blocksPerGrid = (totalElements + threadsPerBlock - 1) / threadsPerBlock;

            // Launch the CUDA kernel
            CudaAdd << <blocksPerGrid, threadsPerBlock >> > (d_c, d_a, d_b, totalElements);

            // Check for errors in kernel launch
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
            }

            // Copy the result back to the host
            Matrix<T> output(_cols, _rows);
            cudaMemcpy(output._vals.data(), d_c, totalElements * sizeof(T), cudaMemcpyDeviceToHost);

            // Free device memory
            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);

            return output;
        }

        Matrix applyFunction(std::function<T(const T&)> func)
        {
            Matrix output(_cols, _rows);
            for (uint32_t y = 0; y < output._rows; y++)
                for (uint32_t x = 0; x < output._cols; x++)
                {
                    output.at(x, y) = func(at(x, y));
                }
            return output;
        }

        Matrix multiplyScaler(float s)
        {
            Matrix output(_cols, _rows);
            for (uint32_t y = 0; y < output._rows; y++)
                for (uint32_t x = 0; x < output._cols; x++)
                {
                    output.at(x, y) = at(x, y) * s;
                }
            return output;

        }

        Matrix addScaler(float s)
        {
            Matrix output(_cols, _rows);
            for (uint32_t y = 0; y < output._rows; y++)
                for (uint32_t x = 0; x < output._cols; x++)
                {
                    output.at(x, y) = at(x, y) + s;
                }
            return output;

        }
        Matrix transpose()
        {
            Matrix output(_rows, _cols);
            for (uint32_t y = 0; y < _rows; y++)
                for (uint32_t x = 0; x < _cols; x++)
                {
                    output.at(y, x) = at(x, y);
                }
            return output;
        }

        Matrix cofactor(uint32_t col, uint32_t row)
        {
            Matrix output(_cols - 1, _rows - 1);
            uint32_t i = 0;
            for (uint32_t y = 0; y < _rows; y++)
                for (uint32_t x = 0; x < _cols; x++)
                {
                    if (x == col || y == row) continue;
                    output._vals[i++] = at(x, y);
                }

            return output;
        }

        T determinant()
        {
            assert(_rows == _cols);
            T output = T();
            if (_rows == 1)
            {
                return _vals[0];
            }
            else
            {
                int32_t sign = 1;
                for (uint32_t x = 0; x < _cols; x++)
                {
                    output += sign * at(x, 0) * cofactor(x, 0).determinant();
                    sign *= -1;
                }
            }

            return output;
        }

        Matrix adjoint()
        {
            assert(_rows == _cols);
            Matrix output(_cols, _rows);
            int32_t sign = 1;
            for (uint32_t y = 0; y < _rows; y++)
                for (uint32_t x = 0; x < _cols; x++)
                {
                    output.at(x, y) = sign * cofactor(x, y).determinant();
                    sign *= -1;
                }
            output = output.transpose();

            return output;
        }

        Matrix inverse()
        {
            Matrix adj = adjoint();
            T factor = determinant();
            for (uint32_t y = 0; y < adj._cols; y++)
                for (uint32_t x = 0; x < adj._rows; x++)
                {
                    adj.at(x, y) = adj.at(x, y) / factor;
                }
            return adj;
        }



    }; // class Matrix2D

    template<typename T>
    void LogMatrix2D(Matrix<T>& mat)
    {
        for (uint32_t y = 0; y < mat._rows; y++)
        {
            for (uint32_t x = 0; x < mat._cols; x++)
                std::cout << std::setw(10) << mat.at(x, y) << " ";
            std::cout << std::endl;
        }
    }

}