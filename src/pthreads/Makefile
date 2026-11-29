CC      = gcc
CFLAGS  = -O3 -Wall -pthread -I.. -I../../starter
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)
LDFLAGS = -pthread $(MATIO_LIBS) -lm

TARGET     = tsne_pthreads
OPT_TARGET = tsne_pthreads_opt
COMMON     = ../common.c pthreads_sol.c ../../starter/data.c
HEADERS    = ../common.h pthreads_sol.h ../../starter/data.h

all: $(TARGET) $(OPT_TARGET)

$(TARGET): main.c $(COMMON) $(HEADERS)
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ main.c $(COMMON) $(LDFLAGS)

$(OPT_TARGET): main_optional.c $(COMMON) $(HEADERS)
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ main_optional.c $(COMMON) $(LDFLAGS)

clean:
	rm -f $(TARGET) $(OPT_TARGET)

.PHONY: all clean
