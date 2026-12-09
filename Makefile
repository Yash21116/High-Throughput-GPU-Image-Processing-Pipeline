NVCC = nvcc
CFLAGS = -O3 -std=c++17 -arch=sm_75
TARGET = image_pipeline
SRC = src/main.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(CFLAGS) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET)
