CC = gcc
CFLAGS = -g -O3 -march=native -Wall -Wextra -pthread -mf16c -mavx2 -fopenmp
LDFLAGS = -lpthread -lm -lgomp

SRCS = ninja_loader.c ninja_kernels.c ninja_block_rnn.c ninja_block_attn.c ninja_block_mlp.c ninja_main.c ninja_utils.c
OBJS = $(SRCS:.c=.o)

all: ninja_engine

debug: CFLAGS = -g -g -O0 -Wall -Wextra -pthread -mf16c -mavx2 -fopenmp
debug: clean ninja_engine

ninja_engine: $(OBJS)
	$(CC) $(CFLAGS) $(OBJS) -o ninja_engine $(LDFLAGS)

%.o: %.c ninja_engine.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f ninja_engine *.o
