ifeq ($(origin CC),default)
CC := $(shell if [ -x /opt/opencilk-3.0.0/bin/clang ]; then echo /opt/opencilk-3.0.0/bin/clang; else echo clang; fi)
endif
CFLAGS  = -O3 -Wall -fopencilk -I.. -I../../starter
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)
LDFLAGS = -fopencilk $(MATIO_LIBS) -lm

TARGET     = tsne_cilk
OPT_TARGET = tsne_cilk_opt
COMMON     = ../common.c cilk_sol.c ../../starter/data.c
HEADERS    = ../common.h cilk_sol.h ../../starter/data.h

all: $(TARGET) $(OPT_TARGET)

$(TARGET): main.c $(COMMON) $(HEADERS)
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ main.c $(COMMON) $(LDFLAGS)

$(OPT_TARGET): main_optional.c $(COMMON) $(HEADERS)
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ main_optional.c $(COMMON) $(LDFLAGS)

clean:
	rm -f $(TARGET) $(OPT_TARGET)

.PHONY: all clean
