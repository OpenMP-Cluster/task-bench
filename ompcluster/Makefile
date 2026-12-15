DEBUG ?= 0
CUDA ?= 1
CUDA_ARCH ?= sm_60,sm_70
ROCM_ARCH ?= gfx90a
BACKEND ?= $(if $(filter 1,$(CUDA)),cuda,cpu)

ifeq ($(BACKEND),cuda)
OFFLOAD_FLAGS = -fopenmp -fopenmp-targets=nvptx64-nvidia-cuda --offload-arch=$(CUDA_ARCH)
else ifeq ($(BACKEND),rocm)
OFFLOAD_FLAGS = -fopenmp -fopenmp-targets=amdgcn-amd-amdhsa --offload-arch=$(ROCM_ARCH)
else ifeq ($(BACKEND),cpu)
OFFLOAD_FLAGS = -fopenmp -fopenmp-targets=x86_64-pc-linux-gnu -fno-openmp-new-driver
else
$(error Unsupported BACKEND=$(BACKEND))
endif

# Explicit heterogeneous CPU/GPU compilation.
HETEROGENEOUS ?= 0

ifeq ($(HETEROGENEOUS),1)
ifeq ($(BACKEND),cuda)
OFFLOAD_FLAGS = -fopenmp -fopenmp-targets=x86_64-pc-linux-gnu,nvptx64-nvidia-cuda -Xopenmp-target=nvptx64-nvidia-cuda --offload-arch=$(CUDA_ARCH)
else ifeq ($(BACKEND),rocm)
OFFLOAD_FLAGS = -fopenmp -fopenmp-targets=x86_64-pc-linux-gnu,amdgcn-amd-amdhsa -Xopenmp-target=amdgcn-amd-amdhsa --offload-arch=$(ROCM_ARCH)
else
$(error HETEROGENEOUS=1 requires a GPU backend)
endif
endif

CXXFLAGS = $(OFFLOAD_FLAGS)
LDFLAGS = $(OFFLOAD_FLAGS)

ifeq ($(strip $(DEBUG)),1)
CXXFLAGS += -g -O0
LDFLAGS  += -g -O0
else
CXXFLAGS += -O3
LDFLAGS  += -O3
endif

# Include directories
INC        = -I../core -I$(OMPC_RUNTIMES_BUILD)/openmp/runtime/src -I$(OMPC_LLVM_INSTALL)/include
INC_EXT    = 

# Location of the libraries.
LIB        = -L../core -lcore_s
ifeq ($(BACKEND),cuda)
LIB       += -L$(CUDA_HOME)/lib64/stubs -lcuda
endif
LIB_EXT    = 

INC := $(INC) $(INC_EXT)
LIB := $(LIB) $(LIB_EXT)

CXXFLAGS += $(INC) 

include ../core/make_blas.mk

TARGET = main main_no_datamap main_multidevice
ifneq ($(filter cuda rocm,$(BACKEND)),)
TARGET += main_gpu_auto main_taskwait main_taskwait_tdg
endif
all: $(TARGET)

.PRECIOUS: %.cc %.o

main.o: main.cc ../core/timer.h
	$(CXX) -c $(CXXFLAGS) $<

main: main.o
	$(CXX) $^ $(LIB) $(LDFLAGS) -o $@

main_no_datamap.o: main_no_datamap.cc ../core/timer.h
	$(CXX) -c $(CXXFLAGS) $<

main_no_datamap: main_no_datamap.o
	$(CXX) $^ $(LIB) $(LDFLAGS) -o $@

main_multidevice.o: main_multidevice.cc ../core/timer.h
	$(CXX) -c $(CXXFLAGS) $<

main_multidevice: main_multidevice.o
	$(CXX) $^ $(LIB) $(LDFLAGS) -o $@

main_gpu_auto.o: main_gpu_auto.cc ../core/timer.h
	$(CXX) -c $(CXXFLAGS) $< -o $@

main_gpu_auto: main_gpu_auto.o
	$(CXX) $^ $(LIB) $(LDFLAGS) -o $@

main_taskwait.o: main_taskwait.cc
	$(CXX) -c $(CXXFLAGS) $< -o $@

main_taskwait: main_taskwait.o
	$(CXX) $^ $(LIB) $(LDFLAGS) -o $@

main_taskwait_tdg.o: main_taskwait_tdg.cc
	$(CXX) -c $(CXXFLAGS) $< -o $@

main_taskwait_tdg: main_taskwait_tdg.o
	$(CXX) $^ $(LIB) $(LDFLAGS) -o $@

clean:
	rm -f *.o
	rm -f $(TARGET)

.PHONY: all clean
