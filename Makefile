# ---------------------------------------------------------------------------
#  CUDA at Scale - Independent Project
#  Build:  make
#  Run  :  ./run.sh          (or ./bin/cudaBatchProcess --help)
#  Clean:  make clean
#
#  If your lab image has an unusual CUDA location:   make CUDA_PATH=/opt/cuda
#  If the gencode list is rejected by an older nvcc:  make GENCODE=
# ---------------------------------------------------------------------------

CUDA_PATH ?= /usr/local/cuda
NVCC      ?= $(shell command -v nvcc 2>/dev/null || echo $(CUDA_PATH)/bin/nvcc)

TARGET := bin/cudaBatchProcess
SRCS   := src/main.cu
HDRS   := src/pgm.h

GENCODE ?= -gencode arch=compute_60,code=sm_60 \
           -gencode arch=compute_70,code=sm_70 \
           -gencode arch=compute_75,code=sm_75 \
           -gencode arch=compute_80,code=sm_80 \
           -gencode arch=compute_80,code=compute_80

NVCCFLAGS := -O3 -std=c++14 $(GENCODE) -I$(CUDA_PATH)/include -Isrc
LDFLAGS   := -L$(CUDA_PATH)/lib64
LIBS      := -lnppc -lnppial -lnppicc -lnppidei -lnppif -lnppig -lnppim \
             -lnppist -lnppisu -lnppitc -lcudart

.PHONY: all clean run data dirs

all: $(TARGET)

dirs:
	@mkdir -p bin data/input data/output

$(TARGET): $(SRCS) $(HDRS) | dirs
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRCS) $(LDFLAGS) $(LIBS)
	@echo "Built $@"

# Generate a synthetic 400-image dataset if you have no images to hand.
data:
	python3 tools/prepare_data.py --synth 400 --out data/input

run: all
	./run.sh

clean:
	rm -f $(TARGET)
	@echo "Cleaned binaries (outputs in data/output left untouched)"
