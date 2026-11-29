CC      = gcc
CFLAGS  = -O3 -Wall -I.. -I../../starter
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)
LDFLAGS = $(MATIO_LIBS) -lm

TARGET     = tsne_seq
OPT_TARGET = tsne_seq_opt
COMMON     = ../common.c seq_sol.c ../../starter/data.c
HEADERS    = ../common.h seq_sol.h ../../starter/data.h

all: $(TARGET) $(OPT_TARGET)

$(TARGET): main.c $(COMMON) $(HEADERS)
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ main.c $(COMMON) $(LDFLAGS)

$(OPT_TARGET): main_optional.c $(COMMON) $(HEADERS)
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ main_optional.c $(COMMON) $(LDFLAGS)

clean:
	rm -f $(TARGET) $(OPT_TARGET)

.PHONY: all clean
