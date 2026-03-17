CC = gcc
CXX = g++
CFLAGS = -g -O3 -march=native -Wall -Wextra -pthread -mf16c -mavx2 -fopenmp -DGGML_BITNET_X86_TL2
CXXFLAGS = -g -O3 -march=native -Wall -Wextra -pthread -mf16c -mavx2 -fopenmp -DGGML_BITNET_X86_TL2
LDFLAGS = -lpthread -lm -lgomp

CSRCS = ninja_loader.c ninja_block_rnn.c ninja_block_attn.c ninja_block_mlp.c ninja_main.c ninja_utils.c
CXXSRCS = ninja_kernels.cpp
OBJS = $(CSRCS:.c=.o) $(CXXSRCS:.cpp=.o)

all: ninja_engine

debug: CFLAGS = -g -O0 -Wall -Wextra -pthread -mf16c -mavx2 -fopenmp -DGGML_BITNET_X86_TL2
debug: CXXFLAGS = -g -O0 -Wall -Wextra -pthread -mf16c -mavx2 -fopenmp -DGGML_BITNET_X86_TL2
debug: clean ninja_engine

ninja_engine: $(OBJS)
	$(CXX) $(CXXFLAGS) $(OBJS) -o ninja_engine $(LDFLAGS)

%.o: %.c ninja_engine.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.cpp ninja_engine.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f ninja_engine *.o
