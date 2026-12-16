ARCH = sm_60
HOST_COMP = mpicc

NVCC = nvcc
MPI_CXX = mpicxx
CUDA_HOME ?= $(abspath $(dir $(shell command -v $(NVCC)))/..)

NVCC_HOST = $(shell $(HOST_COMP) --showme:command)
MPI_FLAGS = $(shell $(HOST_COMP) --showme:compile)
MPI_INCLUDES = $(filter -I%,$(MPI_FLAGS))
MPI_THREAD_FLAG = $(if $(filter -pthread,$(MPI_FLAGS)),-Xcompiler=-pthread)

skm_cuda: skm_cuda.o
	$(MPI_CXX) $< -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -o $@

skm_cuda.o: skm_cuda.cu Makefile
	$(NVCC) -O3 -std=c++11 -arch=$(ARCH) -ccbin=$(NVCC_HOST) \
	    $(MPI_INCLUDES) $(MPI_THREAD_FLAG) -DOMPI_SKIP_MPICXX=1 -c $< -o $@