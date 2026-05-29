# CUDA-Based Batch Image Processing using GPU Acceleration

# Description
This project focuses on performing batch image processing using GPU acceleration with NVIDIA CUDA. The main objective is to process a large number of images efficiently by utilizing parallel computing on the GPU instead of traditional CPU processing

# Objectives
1. To perform image processing using GPU acceleration with CUDA.

2. To implement grayscale image conversion using CUDA kernels.

3. To process multiple images efficiently using parallel computing.

4. To demonstrate the performance advantages of GPU computing over CPU processing.

5. To understand CUDA programming concepts such as threads, blocks, and memory management.

6. To develop a batch image processing application using CUDA C++.

# Technologies Used
1. CUDA C++
2. NVIDIA CUDA Toolkit
3. GPU Parallel Computing
4. CUDA Runtime Library
5. C++ Programming Language
6. Linux Command Line
7. Makefile Build System
8. GitHub for Code Repository


Program:
```
#include <iostream>
#include <fstream>
#include <vector>
#include <cuda_runtime.h>

using namespace std;

__global__ void grayscale(unsigned char* input,
                          unsigned char* output,
                          int width,
                          int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < width && y < height)
    {
        int idx = (y * width + x) * 3;

        unsigned char gray =
            (input[idx] +
             input[idx+1] +
             input[idx+2]) / 3;

        output[idx] = gray;
        output[idx+1] = gray;
        output[idx+2] = gray;
    }
}

int main()
{
    int width = 256;
    int height = 256;

    int size = width * height * 3;

    vector<unsigned char> h_input(size, 120);
    vector<unsigned char> h_output(size);

    unsigned char *d_input, *d_output;

    cudaMalloc((void**)&d_input, size);
    cudaMalloc((void**)&d_output, size);

    cudaMemcpy(d_input,
               h_input.data(),
               size,
               cudaMemcpyHostToDevice);

    dim3 threads(16,16);
    dim3 blocks((width+15)/16,
                (height+15)/16);

    grayscale<<<blocks, threads>>>(d_input,
                                   d_output,
                                   width,
                                   height);

    cudaMemcpy(h_output.data(),
               d_output,
               size,
               cudaMemcpyDeviceToHost);

    ofstream out("output/out1.ppm", ios::binary);

    out << "P6\n"
        << width << " "
        << height << "\n255\n";

    out.write((char*)h_output.data(), size);

    out.close();

    cudaFree(d_input);
    cudaFree(d_output);

    cout << "Processed image successfully using GPU" << endl;

    return 0;
}
```


Example Input Files:
images/img1.ppm
images/img2.ppm
images/img3.ppm
# OUTPUT
<img width="1672" height="941" alt="output image" src="https://github.com/user-attachments/assets/dfdf9429-3f1b-42ac-b64a-ce85fe1b534d" />

## RESULT

Thus the CUDA-Based Batch Image Processing using GPU Acceleration can be processed successfully.
