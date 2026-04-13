CC = gcc
CFLAGS = -Wall -Wextra -O2 -fPIC
LDFLAGS = -lm

OPENBLAS_DIR = OpenBLAS
OPENBLAS_LIB = $(OPENBLAS_DIR)/libopenblas.a

all: test_openblas test_fake

test_openblas: test_cblas_level1.c $(OPENBLAS_LIB)
	$(CC) $(CFLAGS) -DUSE_OPENBLAS -I$(OPENBLAS_DIR) \
		-o $@ test_cblas_level1.c $(OPENBLAS_LIB) $(LDFLAGS)

libfake_cblas.so: fake_cblas.c
	$(CC) $(CFLAGS) -shared -o $@ $<

test_fake: test_cblas_level1.c libfake_cblas.so
	$(CC) $(CFLAGS) -I. -L. -lfake_cblas -Wl,-rpath,. \
		-o $@ test_cblas_level1.c -lm

run_openblas: test_openblas
	./test_openblas

run_fake: test_fake
	./test_fake

$(OPENBLAS_LIB):
	cd $(OPENBLAS_DIR) && make -j4

clean:
	rm -f test_openblas test_fake libfake_cblas.so
	rm -f *.o

.PHONY: all run_openblas run_fake clean