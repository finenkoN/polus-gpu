ARCH ?= sm_60
HOST_COMP ?= mpicc
LINKER ?= mpicxx

NVCC = nvcc
NVCCFLAGS = -O2 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP)

all: solver_gpu

gpu_main.o: gpu_main.cu
	$(NVCC) $(NVCCFLAGS) -c gpu_main.cu -o gpu_main.o

solver_gpu: gpu_main.o
	$(NVCC) -arch=$(ARCH) -ccbin $(LINKER) gpu_main.o -o solver_gpu

clean:
	rm -f solver_gpu gpu_main.o