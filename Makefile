CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined -g -Iinclude

all: test_runner

test_runner: tests/test_tensor.cpp include/tetf/tetf.hpp
	$(CXX) $(CXXFLAGS) -o test_runner tests/test_tensor.cpp -lm

test: test_runner
	./test_runner

example_mnist: examples/mnist.cpp include/tetf/tetf.hpp
	$(CXX) $(CXXFLAGS) -o example_mnist examples/mnist.cpp -lm

example_transformer: examples/tiny_transformer.cpp include/tetf/tetf.hpp
	$(CXX) $(CXXFLAGS) -o example_transformer examples/tiny_transformer.cpp -lm

clean:
	rm -f test_runner example_mnist *.dot *.png *.svg

.PHONY: all test clean
