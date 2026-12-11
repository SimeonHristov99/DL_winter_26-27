# API reference

- [API reference](#api-reference)
  - [Week 01](#week-01)
    - [importlib](#importlib)
    - [argparse](#argparse)
    - [time](#time)
    - [numpy](#numpy)
    - [matplotlib](#matplotlib)
    - [torch](#torch)
    - [unittest](#unittest)
    - [pytest](#pytest)
  - [Week 04](#week-04)
    - [graphviz](#graphviz)
  - [Week 06](#week-06)
    - [torch](#torch-1)
    - [matplotlib](#matplotlib-1)
  - [Week 08](#week-08)
    - [torch](#torch-2)
    - [torchvision](#torchvision)
  - [Week 09](#week-09)
    - [json](#json)
    - [os](#os)
    - [typing](#typing)
    - [random](#random)
    - [pathlib](#pathlib)
    - [torch](#torch-3)
    - [torchvision](#torchvision-1)
    - [PIL](#pil)
    - [matplotlib](#matplotlib-2)
    - [tqdm](#tqdm)
    - [torchmetrics](#torchmetrics)
    - [unittest](#unittest-1)
  - [Week 11](#week-11)
    - [os](#os-1)
    - [time](#time-1)
    - [functools](#functools)
    - [inspect](#inspect)
    - [collections.abc](#collectionsabc)
    - [contextlib](#contextlib)
    - [typing](#typing-1)
    - [tempfile](#tempfile)
    - [dataclasses](#dataclasses)
    - [math](#math)
    - [torch](#torch-4)
    - [torchvision](#torchvision-2)
    - [PIL](#pil-1)
    - [matplotlib](#matplotlib-3)
    - [unittest](#unittest-2)
    - [unittest.mock](#unittestmock)

## Week 01

### importlib

- [`importlib.import_module`](https://docs.python.org/3/library/importlib.html#importlib.import_module) - Imports a module given its dotted name as a string and returns the module object; useful when the module to load is only known at runtime.

```python
import importlib

math_module = importlib.import_module("math")
print(math_module.sqrt(16))
```

```text
4.0
```

### argparse

- [`argparse.ArgumentParser`](https://docs.python.org/3/library/argparse.html#argparse.ArgumentParser) - Builds a command-line argument parser that arguments are registered on and command lines are parsed with.
- [`argparse.ArgumentParser.add_argument`](https://docs.python.org/3/library/argparse.html#argparse.ArgumentParser.add_argument) - Registers one command-line argument on the parser, including its flags, type, and default value.
- [`argparse.ArgumentParser.parse_args`](https://docs.python.org/3/library/argparse.html#argparse.ArgumentParser.parse_args) - Parses a list of command-line argument strings (`sys.argv` by default) into a `Namespace` object with one attribute per registered argument.

```python
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("-w", "--week", type=int, default=1)
args = parser.parse_args(["--week", "5"])
print(args.week)
```

```text
5
```

### time

- [`time.time`](https://docs.python.org/3/library/time.html#time.time) - Returns the current time in seconds since the epoch, as a float; subtracting two calls measures elapsed wall-clock time.

```python
import time

start = time.time()
total = sum(range(1_000_000))
elapsed = time.time() - start
print(total)
print(elapsed >= 0)
```

```text
499999500000
True
```

### numpy

> [!NOTE]
> A third-party package; install it with `pip install numpy` before importing.

- [`numpy.array`](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array) - Creates an array from a Python sequence (or nested sequences), inferring shape and dtype.

```python
import numpy as np

print(np.array([1, 2, 3]))
```

```text
[1 2 3]
```

- [`numpy.ndarray.shape`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.shape.html#numpy.ndarray.shape) - The length of the array along each axis, as a tuple.
- [`numpy.ndarray.dtype`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.dtype.html#numpy.ndarray.dtype) - The data type of the array's elements.
- [`numpy.ndarray.ndim`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.ndim.html#numpy.ndarray.ndim) - The number of axes (dimensions) of the array.
- [`numpy.ndarray.size`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.size.html#numpy.ndarray.size) - The total number of elements in the array, across all axes.

```python
import numpy as np

m = np.array([[1, 2, 3], [4, 5, 6]])
print(m.shape, m.dtype, m.ndim, m.size)
```

```text
(2, 3) int64 2 6
```

- [`numpy.arange`](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange) - Returns evenly spaced values within a half-open interval, like `range` but as an array.

```python
import numpy as np

print(np.arange(5))
```

```text
[0 1 2 3 4]
```

- [`numpy.ndarray.T`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.T.html#numpy.ndarray.T) - The array with its axes transposed (rows and columns swapped, for a 2D array).

```python
import numpy as np

m = np.array([[1, 2, 3], [4, 5, 6]])
print(m.T)
```

```text
[[1 4]
 [2 5]
 [3 6]]
```

- [`numpy.ndarray.reshape`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.reshape.html#numpy.ndarray.reshape) - Returns the same data in a new shape, without copying when possible.

```python
import numpy as np

print(np.arange(6).reshape(2, 3))
```

```text
[[0 1 2]
 [3 4 5]]
```

- [`numpy.ndarray.mean`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.mean.html#numpy.ndarray.mean) - The arithmetic mean of the array's elements, over the whole array or along an axis.
- [`numpy.ndarray.std`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.std.html#numpy.ndarray.std) - The standard deviation of the array's elements, over the whole array or along an axis.
- [`numpy.ndarray.min`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.min.html#numpy.ndarray.min) - The smallest element of the array, over the whole array or along an axis.
- [`numpy.ndarray.max`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.max.html#numpy.ndarray.max) - The largest element of the array, over the whole array or along an axis.
- [`numpy.ndarray.sum`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.sum.html#numpy.ndarray.sum) - The sum of the array's elements, over the whole array or along an axis.

```python
import numpy as np

v = np.array([1.0, 2.0, 3.0, 4.0])
print(v.mean(), v.std(), v.min(), v.max(), v.sum())
```

```text
2.5 1.118033988749895 1.0 4.0 10.0
```

- [`numpy.linspace`](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace) - Returns a fixed number of evenly spaced values between two endpoints, inclusive of both by default.

```python
import numpy as np

print(np.linspace(0, 1, 5))
```

```text
[0.   0.25 0.5  0.75 1.  ]
```

- [`numpy.sin`](https://numpy.org/doc/stable/reference/generated/numpy.sin.html#numpy.sin) - Elementwise sine, in radians.
- [`numpy.cos`](https://numpy.org/doc/stable/reference/generated/numpy.cos.html#numpy.cos) - Elementwise cosine, in radians.

```python
import numpy as np

angles = np.array([0.0, 1.0, 2.0])
print(np.sin(angles))
print(np.cos(angles))
```

```text
[0.         0.84147098 0.90929743]
[ 1.          0.54030231 -0.41614684]
```

- [`numpy.random.default_rng`](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng) - Creates a new, independently seedable random number generator; the modern replacement for the legacy global `numpy.random` state.
- [`numpy.random.Generator.uniform`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html#numpy.random.Generator.uniform) - Draws samples from a uniform distribution over `[low, high)`.
- [`numpy.random.Generator.normal`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html#numpy.random.Generator.normal) - Draws samples from a normal (Gaussian) distribution with the given mean and standard deviation.
- [`numpy.random.Generator.exponential`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.exponential.html#numpy.random.Generator.exponential) - Draws samples from an exponential distribution with the given scale.

```python
import numpy as np

rng = np.random.default_rng(seed=42)
print(rng.uniform(0, 1, 3))
print(rng.normal(0, 1, 3))
print(rng.exponential(1.0, 3))
```

```text
[0.77395605 0.43887844 0.85859792]
[ 0.94056472 -1.95103519 -1.30217951]
[1.40996069 3.12429596 0.0792942 ]
```

- [`numpy.zeros_like`](https://numpy.org/doc/stable/reference/generated/numpy.zeros_like.html#numpy.zeros_like) - Returns an array of zeros with the same shape and dtype as the input.

```python
import numpy as np

print(np.zeros_like(np.array([1.0, 2.0])))
```

```text
[0. 0.]
```

- [`numpy.testing.assert_allclose`](https://numpy.org/doc/stable/reference/generated/numpy.testing.assert_allclose.html#numpy.testing.assert_allclose) - Raises `AssertionError` unless two arrays are equal within a relative and absolute tolerance.

```python
import numpy as np

np.testing.assert_allclose(np.array([1.0]), np.array([1.0]))
print("arrays match")
```

```text
arrays match
```

### matplotlib

> [!NOTE]
> A third-party package; install it with `pip install matplotlib` before importing.

- [`matplotlib.axes.Axes.scatter`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html#matplotlib.axes.Axes.scatter) - Draws a marker at each `(x, y)` point, unconnected; the way to show individual samples rather than a trend line.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.scatter([1, 2, 3, 4, 5], [2, 4, 5, 4, 6])
```

Without: ![before](assets/w01_cheatsheet_scatter_before.png)
With:    ![after](assets/w01_cheatsheet_scatter_after.png)

- [`matplotlib.axes.Axes.hist`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.hist.html#matplotlib.axes.Axes.hist) - Bins a sequence of values and draws a bar per bin; the way to show a distribution's shape.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(seed=42)
figure, axis = plt.subplots()
axis.hist(rng.normal(size=1000), bins=30)
```

Without: ![before](assets/w01_cheatsheet_hist_before.png)
With:    ![after](assets/w01_cheatsheet_hist_after.png)

- [`matplotlib.axes.Axes.grid`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.grid.html#matplotlib.axes.Axes.grid) - Toggles gridlines at the axis tick positions, making values easier to read off a plot.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.plot([0, 1, 2, 3], [1.0, 0.6, 0.35, 0.2])
axis.grid(True)
```

Without: ![before](assets/w01_cheatsheet_grid_before.png)
With:    ![after](assets/w01_cheatsheet_grid_after.png)

- [`matplotlib.pyplot.subplots`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots) - Creates a figure and a grid of axes in one call, returning `(figure, axes)`; `figsize` sets the size in inches.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axes = plt.subplots(1, 3, figsize=(12, 4))
print(axes.shape)
```

```text
(3,)
```

- [`matplotlib.axes.Axes.plot`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html#matplotlib.axes.Axes.plot) - Draws a line through the `(x, y)` points on the axes; the way to show a quantity over a sequence such as a value per epoch.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.plot([0, 1, 2, 3], [1.0, 0.6, 0.35, 0.2])
```

Without: ![before](assets/w01_cheatsheet_plot_before.png)
With:    ![after](assets/w01_cheatsheet_plot_after.png)

- [`matplotlib.axes.Axes.legend`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.legend.html#matplotlib.axes.Axes.legend) - Draws a key mapping each line's `label` to its colour, so multiple series on one axes can be told apart.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.plot([0, 1, 2, 3], [1.0, 0.6, 0.35, 0.2], label="train")
axis.plot([0, 1, 2, 3], [0.9, 0.7, 0.55, 0.5], label="validation")
axis.legend()
```

Without: ![before](assets/w01_cheatsheet_legend_before.png)
With:    ![after](assets/w01_cheatsheet_legend_after.png)

- [`matplotlib.axes.Axes.set_title`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_title.html#matplotlib.axes.Axes.set_title) - Sets the title drawn above the axes.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.plot([0, 1, 2, 3], [1.0, 0.6, 0.35, 0.2])
axis.set_title("Training loss")
```

Without: ![before](assets/w01_cheatsheet_set_title_before.png)
With:    ![after](assets/w01_cheatsheet_set_title_after.png)

- [`matplotlib.axes.Axes.set_xlabel`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlabel.html#matplotlib.axes.Axes.set_xlabel) - Sets the label drawn under the x-axis.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.plot([0, 1, 2, 3], [1.0, 0.6, 0.35, 0.2])
axis.set_xlabel("epoch")
```

Without: ![before](assets/w01_cheatsheet_set_xlabel_before.png)
With:    ![after](assets/w01_cheatsheet_set_xlabel_after.png)

- [`matplotlib.axes.Axes.set_ylabel`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_ylabel.html#matplotlib.axes.Axes.set_ylabel) - Sets the label drawn beside the y-axis.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.plot([0, 1, 2, 3], [1.0, 0.6, 0.35, 0.2])
axis.set_ylabel("loss")
```

Without: ![before](assets/w01_cheatsheet_set_ylabel_before.png)
With:    ![after](assets/w01_cheatsheet_set_ylabel_after.png)

- [`matplotlib.figure.Figure.tight_layout`](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.tight_layout.html#matplotlib.figure.Figure.tight_layout) - Adjusts the spacing between subplots so titles and labels no longer overlap.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axes = plt.subplots(2, 2)
for axis in axes.flat:
    axis.plot([0, 1, 2, 3], [1.0, 0.6, 0.35, 0.2])
    axis.set_title("a fairly long subplot title")
    axis.set_ylabel("vertical axis label")
figure.tight_layout()
```

Without: ![before](assets/w01_cheatsheet_tight_layout_before.png)
With:    ![after](assets/w01_cheatsheet_tight_layout_after.png)

- [`matplotlib.pyplot.show`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show) - Displays all open figures in a window; under a non-interactive backend such as `'Agg'` it is a no-op.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.plot([0, 1, 2, 3], [1.0, 0.6, 0.35, 0.2])
plt.show()
print("show() returned without opening a window under the Agg backend")
```

```text
show() returned without opening a window under the Agg backend
```

### torch

> [!NOTE]
> A third-party package; install it with `pip install torch` before importing.

- [`torch.from_numpy`](https://pytorch.org/docs/stable/generated/torch.from_numpy.html#torch.from_numpy) - Wraps a NumPy array in a tensor that shares the same underlying memory, without copying.
- [`torch.Tensor.dtype`](https://pytorch.org/docs/stable/generated/torch.Tensor.dtype.html#torch.Tensor.dtype) - The data type of the tensor's elements.

```python
import numpy as np
import torch

array = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
tensor = torch.from_numpy(array)
print(tensor)
print(tensor.dtype)
```

```text
tensor([[1., 2., 3.],
        [4., 5., 6.]], dtype=torch.float64)
torch.float64
```

- [`torch.Tensor.shape`](https://pytorch.org/docs/stable/generated/torch.Tensor.shape.html#torch.Tensor.shape) - The size of the tensor along each dimension, as a `torch.Size`; index it (e.g. `shape[0]`) to read one dimension such as the batch size.

```python
import torch

print(torch.zeros(2, 3).shape)
```

```text
torch.Size([2, 3])
```

- [`torch.device`](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch-device) - The device on which a tensor is or will be allocated.

```python
import torch

# NVIDIA GPU / CUDA
print("CUDA available:", torch.cuda.is_available())

# Apple Silicon GPU / MPS
print("MPS available:", torch.backends.mps.is_available())

# Pick the best available device
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Using:", device)
```

- [`torch.Tensor.device`](https://pytorch.org/docs/stable/generated/torch.Tensor.device.html#torch.Tensor.device) - The device a tensor currently lives on; read it to create new tensors on the same device.

```python
import torch

print(torch.zeros(3).device)
```

```text
cpu
```

- [`torch.Tensor.to`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.to.html#torch.Tensor.to) - Returns a tensor converted to the specified device and/or data type.

```python
tensor = tensor.to(device)
print(tensor.device)
```

### unittest

Each entry shows the function under test in one block and, in a second block, a `unittest.TestCase` exercising it - following the course's Given-When-Then structure, `expected_*`/`actual_*` naming, and `test_when_..._then_...` test names. Run the tests with `pytest`.

- [`unittest.TestCase`](https://docs.python.org/3/library/unittest.html#unittest.TestCase) - Base class for tests; subclass it, add `test_*` methods, and use its `assert*` helpers to check conditions.

```python
# calculator.py
def add(first: int, second: int) -> int:
    """Add two integers.

    :param int first: the first addend
    :param int second: the second addend
    :return int: their sum
    """
    return first + second
```

```python
# tests/test_calculator.py
import unittest

from calculator import add


class TestAdd(unittest.TestCase):
    def test_when_the_operands_are_positive_then_it_returns_their_sum(self):
        # Given: two positive operands
        first = 2
        second = 3
        expected_sum = 5

        # When: we add them
        actual_sum = add(first, second)

        # Then: it returns their sum
        self.assertEqual(actual_sum, expected_sum)
```

- [`unittest.TestCase.setUp`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.setUp) - Runs immediately before every test method in the class; the place to build state a test needs, such as saving a value that a test is about to mutate.

```python
# feature_flags.py
_FLAGS: dict[str, bool] = {"debug": False}


def set_flag(name: str, value: bool) -> None:
    """Set a named feature flag.

    :param str name: the flag to set
    :param bool value: the new value for the flag
    :return None:
    """
    _FLAGS[name] = value


def get_flag(name: str) -> bool:
    """Read a named feature flag.

    :param str name: the flag to read
    :return bool: the flag's current value
    """
    return _FLAGS[name]
```

```python
# tests/test_feature_flags.py
import unittest

from feature_flags import get_flag, set_flag


class TestSetFlag(unittest.TestCase):
    def setUp(self) -> None:
        # Given: the flag's original value, saved so it can be restored
        self.original_value = get_flag("debug")

    def tearDown(self) -> None:
        set_flag("debug", self.original_value)

    def test_when_the_flag_is_set_to_true_then_get_flag_returns_true(self):
        # Given: the flag under test
        flag_name = "debug"
        expected_value = True

        # When: we set it to True
        set_flag(flag_name, expected_value)
        actual_value = get_flag(flag_name)

        # Then: reading it back returns True
        self.assertEqual(actual_value, expected_value)
```

- [`unittest.TestCase.tearDown`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.tearDown) - Runs immediately after every test method, even if it failed; the place to undo state a test changed, such as restoring a saved value.

```python
# feature_flags.py
_FLAGS: dict[str, bool] = {"debug": False}


def set_flag(name: str, value: bool) -> None:
    """Set a named feature flag.

    :param str name: the flag to set
    :param bool value: the new value for the flag
    :return None:
    """
    _FLAGS[name] = value


def get_flag(name: str) -> bool:
    """Read a named feature flag.

    :param str name: the flag to read
    :return bool: the flag's current value
    """
    return _FLAGS[name]
```

```python
# tests/test_feature_flags.py
import unittest

from feature_flags import get_flag, set_flag


class TestSetFlag(unittest.TestCase):
    def setUp(self) -> None:
        self.original_value = get_flag("debug")

    def tearDown(self) -> None:
        # Then: the flag is restored regardless of the test's outcome
        set_flag("debug", self.original_value)

    def test_when_the_flag_is_set_to_true_then_get_flag_returns_true(self):
        # Given: the flag under test
        flag_name = "debug"
        expected_value = True

        # When: we set it to True
        set_flag(flag_name, expected_value)
        actual_value = get_flag(flag_name)

        # Then: reading it back returns True
        self.assertEqual(actual_value, expected_value)
```

- [`unittest.TestCase.assertEqual`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertEqual) - Fails the test unless the two arguments are equal (`==`).

```python
# calculator.py
def add(first: int, second: int) -> int:
    """Add two integers.

    :param int first: the first addend
    :param int second: the second addend
    :return int: their sum
    """
    return first + second
```

```python
# tests/test_calculator.py
import unittest

from calculator import add


class TestAdd(unittest.TestCase):
    def test_when_the_operands_are_positive_then_it_returns_their_sum(self):
        # Given: two positive operands
        first = 2
        second = 3
        expected_sum = 5

        # When: we add them
        actual_sum = add(first, second)

        # Then: it returns their sum
        self.assertEqual(actual_sum, expected_sum)
```

- [`unittest.TestCase.assertIn`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertIn) - Fails the test unless the member is found in the container.

```python
# tokenizer.py
def tokenize(text: str) -> list[str]:
    """Split text into whitespace-separated tokens.

    :param str text: the text to tokenize
    :return list[str]: the tokens, in order
    """
    return text.split()
```

```python
# tests/test_tokenizer.py
import unittest

from tokenizer import tokenize


class TestTokenize(unittest.TestCase):
    def test_when_the_text_contains_a_word_then_that_word_is_among_the_tokens(self):
        # Given: text containing the word "world"
        text = "hello world"
        expected_token = "world"

        # When: we tokenize it
        actual_tokens = tokenize(text)

        # Then: the word is among the tokens
        self.assertIn(expected_token, actual_tokens)
```

- [`unittest.TestCase.assertAlmostEqual`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertAlmostEqual) - Fails the test unless the two numbers are equal after rounding the difference to a number of decimal places (7 by default), tolerating float rounding error.

```python
# stats.py
def mean(values: list[float]) -> float:
    """Compute the arithmetic mean of a list of numbers.

    :param list[float] values: the numbers to average
    :return float: their arithmetic mean
    """
    return sum(values) / len(values)
```

```python
# tests/test_stats.py
import unittest

from stats import mean


class TestMean(unittest.TestCase):
    def test_when_given_three_values_then_it_returns_their_average(self):
        # Given: three values whose average is not exactly representable
        values = [0.1, 0.2, 0.3]
        expected_mean = 0.2

        # When: we compute the mean
        actual_mean = mean(values)

        # Then: it equals the average within floating-point tolerance
        self.assertAlmostEqual(actual_mean, expected_mean)
```

### pytest

> [!NOTE]
> A third-party package; install it with `pip install pytest` before importing.

Each entry shows the function under test in one block and, in a second block, a `unittest.TestCase` exercising it via a `pytest` API - following the course's Given-When-Then structure, `expected_*`/`actual_*` naming, and `test_when_..._then_...` test names. Run the tests with `pytest`.

- [`pytest.fixture`](https://docs.pytest.org/en/stable/reference/reference.html#pytest.fixture) - Marks a function as a fixture factory that pytest injects into a test by matching the test's parameter name; `autouse=True` injects it into every test in the class without being requested by name.

```python
# greeting.py
def greet(name: str) -> None:
    """Print a friendly greeting to standard output.

    :param str name: the name to greet
    :return None:
    """
    print(f"Hello, {name}!")
```

```python
# tests/test_greeting.py
import unittest

import pytest

from greeting import greet


class TestGreet(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def inject_fixtures(self, capsys):
        # Given: pytest's capsys fixture, made available on self
        self.capsys = capsys

    def test_when_called_with_a_name_then_it_prints_a_greeting(self):
        # Given: a name to greet
        name = "Ada"
        expected_greeting = "Hello, Ada!"

        # When: we greet it
        greet(name)
        actual_output = self.capsys.readouterr().out

        # Then: the greeting appears on standard output
        self.assertIn(expected_greeting, actual_output)
```

- [`pytest.CaptureFixture.readouterr`](https://docs.pytest.org/en/stable/reference/reference.html#pytest.CaptureFixture.readouterr) - Reads everything written to standard output and standard error since the last call (or the test's start), resetting the internal buffer; the `capsys` fixture returns an object with this method.

```python
# greeting.py
def greet(name: str) -> None:
    """Print a friendly greeting to standard output.

    :param str name: the name to greet
    :return None:
    """
    print(f"Hello, {name}!")
```

```python
# tests/test_greeting.py
import unittest

import pytest

from greeting import greet


class TestGreet(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def inject_fixtures(self, capsys):
        self.capsys = capsys

    def test_when_called_with_a_name_then_it_prints_a_greeting(self):
        # Given: a name to greet
        name = "Ada"
        expected_greeting = "Hello, Ada!"

        # When: we greet it, then read what was captured
        greet(name)
        actual_output = self.capsys.readouterr().out

        # Then: the greeting appears on standard output
        self.assertIn(expected_greeting, actual_output)
```

- [`pytest.raises`](https://docs.pytest.org/en/stable/reference/reference.html#pytest.raises) - Context manager that fails the test unless the code inside its block raises an exception of the given type.

```python
# divider.py
def divide(numerator: float, denominator: float) -> float:
    """Divide one number by another.

    :param float numerator: the value to divide
    :param float denominator: the value to divide by
    :return float: the quotient
    :raises ZeroDivisionError: if denominator is zero
    """
    return numerator / denominator
```

```python
# tests/test_divider.py
import unittest

import pytest

from divider import divide


class TestDivide(unittest.TestCase):
    def test_when_denominator_is_zero_then_zero_division_error_is_raised(self):
        # Given: a denominator of zero
        numerator = 4.0
        denominator = 0.0

        # When/Then: dividing by it raises ZeroDivisionError
        with pytest.raises(ZeroDivisionError) as exc:
            divide(numerator, denominator)

        # Then: validate the text of the error in some way
        self.assertEqual(exc.value, "Cannot divide by 0!")
```

## Week 04

### graphviz

> [!NOTE]
> A third-party package; install it with `pip install graphviz` before importing.

- [`graphviz.Digraph`](https://graphviz.readthedocs.io/en/stable/api.html#graphviz.Digraph) - Builds a directed graph; `node()` adds a node, `edge()` adds a directed edge, and `graph_attr={"rankdir": "LR"}` lays the graph out left-to-right.
- [`Digraph.pipe`](https://graphviz.readthedocs.io/en/stable/api.html#graphviz.Digraph.pipe) - Renders the graph in memory and returns the raw bytes of the requested `format` (for example `"svg"`), without writing any intermediate file to disk.

```python
import graphviz

dot = graphviz.Digraph(graph_attr={"rankdir": "LR"})
dot.node(name="a", label="a", shape="record")
dot.node(name="b", label="b", shape="record")
dot.node(name="a+b", label="+")
dot.edge("a", "a+b")
dot.edge("b", "a+b")

svg_bytes = dot.pipe(format="svg")
print(type(svg_bytes).__name__)
print(svg_bytes[:15])
```

```text
bytes
b'<?xml version="'
```

## Week 06

### torch

- [`torch.linspace`](https://pytorch.org/docs/stable/generated/torch.linspace.html#torch.linspace) - Returns a 1-D tensor of evenly spaced values between the given start and end, inclusive, with the given number of steps.

```python
import torch

print(torch.linspace(-1.0, 1.0, 5))
```

```text
tensor([-1.0000, -0.5000,  0.0000,  0.5000,  1.0000])
```

- [`torch.meshgrid`](https://pytorch.org/docs/stable/generated/torch.meshgrid.html#torch.meshgrid) - Builds coordinate grids from 1-D coordinate tensors, returning one tensor per input broadcast to the full grid shape; `indexing='xy'` matches the Cartesian (x horizontal, y vertical) convention.

```python
import torch

grid_x, grid_y = torch.meshgrid(
    torch.tensor([0.0, 1.0, 2.0]), torch.tensor([10.0, 20.0]), indexing="xy"
)
print(grid_x)
print(grid_y)
```

```text
tensor([[0., 1., 2.],
        [0., 1., 2.]])
tensor([[10., 10., 10.],
        [20., 20., 20.]])
```

### matplotlib

- [`matplotlib.axes.Axes.contour`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.contour.html#matplotlib.axes.Axes.contour) - Draws contour lines of a 2-D scalar field over a coordinate grid, connecting points of equal value; closer-spaced lines mark a steeper gradient.

A contour plot needs a value $z = f(x, y)$ at every point of a 2-D grid, then draws lines connecting points of equal $z$.

To create one we'll use the following procedure:

1. Build the grid of $(x, y)$ coordinates with [`torch.meshgrid`](https://docs.pytorch.org/docs/stable/generated/torch.meshgrid.html), passing the two axes' coordinate ranges (e.g. from `torch.linspace`) and `indexing="xy"` so the first returned tensor varies along columns (x) and the second along rows (y), matching how `contour` expects them.
2. Evaluate the function on the whole grid at once (it is just tensor arithmetic, e.g. `10 * grid_x**2 + 0.1 * grid_y**2`) to get `grid_z`.
3. Call [`ax.contour(grid_x, grid_y, grid_z, levels=..., cmap=...)`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.contour.html) to draw the lines; `levels` controls how many lines (more levels = finer detail), and `cmap` colors them (e.g. `"Greys"` for a neutral background that does not compete with the trajectory plotted on top).
4. Overlay the optimizer's recorded trajectory as a normal `ax.plot(...)` call on the same axes.

Closer-spaced lines mark a steeper gradient - this is exactly why the ravine's contours in Task 04 look like a narrow stack of vertical bands: the function is far steeper across x than along y.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

grid_x, grid_y = torch.meshgrid(
    torch.linspace(-4.5, 4.5, 200), torch.linspace(-4.5, 4.5, 200), indexing="xy"
)
grid_z = 10 * grid_x**2 + 0.1 * grid_y**2

figure, axis = plt.subplots()
axis.plot([0, 1], [0, 1])
axis.contour(grid_x, grid_y, grid_z, levels=30, cmap="Greys")
```

Without: ![before](assets/w06_cheatsheet_contour_before.png)
With:    ![after](assets/w06_cheatsheet_contour_after.png)

## Week 08

### torch

> [!NOTE]
> A third-party package; install it with `pip install torch` before importing.

- [`torch.nn.Conv1d`](https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html#torch.nn.Conv1d) - Slides a learnable kernel along a 1-D sequence, computing a weighted sum over each window plus a bias; `stride` and `padding` control the step size and edge handling.

```python
import torch
from torch import nn

torch.manual_seed(0)
layer = nn.Conv1d(1, 1, kernel_size=3, stride=1, padding=1)
print(layer(torch.ones(1, 1, 5)).shape)
```

```text
torch.Size([1, 1, 5])
```

- [`torch.nn.Conv2d`](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html#torch.nn.Conv2d) - A 2-D convolution layer sliding learnable kernels over an image; `stride=2` halves the spatial size while `padding` keeps the arithmetic clean.

```python
import torch
from torch import nn

torch.manual_seed(0)
layer = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
print(layer(torch.ones(1, 3, 8, 8)).shape)
```

```text
torch.Size([1, 16, 4, 4])
```

- [`torch.nn.MaxPool2d`](https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html#torch.nn.MaxPool2d) - Slides a window over a 4-D image batch and keeps the maximum value in each window, downsampling while keeping the strongest activation.

```python
import torch
from torch import nn

layer = nn.MaxPool2d(kernel_size=2, stride=2)
x = torch.arange(16.0).reshape(1, 1, 4, 4)
print(x)
print(layer(x))
```

```text
tensor([[[[ 0.,  1.,  2.,  3.],
          [ 4.,  5.,  6.,  7.],
          [ 8.,  9., 10., 11.],
          [12., 13., 14., 15.]]]])
tensor([[[[ 5.,  7.],
          [13., 15.]]]])
```

- [`torch.nn.Flatten`](https://pytorch.org/docs/stable/generated/torch.nn.Flatten.html#torch.nn.Flatten) - Collapses every dimension after the batch dimension into one, turning a `(batch, C, H, W)` feature map into a `(batch, C*H*W)` vector for a fully-connected layer.

```python
import torch
from torch import nn

x = torch.randn(2, 3, 4, 4)
flatten = nn.Flatten()
print(flatten(x).shape)
```

```text
torch.Size([2, 48])
```

### torchvision

> [!NOTE]
> A third-party package; install it with `pip install torchvision` before importing.

- [`torchvision.datasets.FashionMNIST`](https://pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html#torchvision.datasets.FashionMNIST) - Downloads (if needed) and loads the Fashion-MNIST dataset of 28x28 grayscale clothing photos, one of 10 classes each.

```python
import torchvision

dataset = torchvision.datasets.FashionMNIST(
    root="DATA/fashion_mnist", train=True, download=True
)
print(len(dataset))
image, label = dataset[0]
print(image.size, dataset.classes[label])
```

```text
60000
(28, 28) Ankle boot
```

- [`torchvision.transforms.v2.Compose`](https://pytorch.org/vision/stable/generated/torchvision.transforms.v2.Compose.html#torchvision.transforms.v2.Compose) - Chains transforms into one callable, applied left to right; this is the v2 transforms API (the modern replacement for `torchvision.transforms`), used here to convert a PIL image to a scaled float tensor and resize it in one pipeline.

```python
import torch
import torchvision
from torchvision.transforms import v2

transform = v2.Compose(
    [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Resize([64, 64], antialias=True),
    ]
)
dataset = torchvision.datasets.FashionMNIST(
    root="DATA/fashion_mnist", train=True, download=True, transform=transform
)
image, label = dataset[0]
print(image.shape, image.dtype, round(image.max().item(), 4))
```

```text
torch.Size([1, 64, 64]) torch.float32 0.9817
```

- [`torchvision.models.alexnet`](https://pytorch.org/vision/stable/models/generated/torchvision.models.alexnet.html#torchvision.models.alexnet) - Builds a real AlexNet, optionally with ImageNet-pretrained weights; here constructed with random weights and a custom `num_classes` as a structural reference to compare a from-scratch AlexNet against.

```python
import torch
import torchvision

torch.manual_seed(0)
model = torchvision.models.alexnet(num_classes=10)
x = torch.randn(2, 3, 64, 64)
print(model(x).shape)
```

```text
torch.Size([2, 10])
```

- [`torchvision.datasets.CIFAR10`](https://pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html#torchvision.datasets.CIFAR10) - Downloads (if needed) and loads the CIFAR-10 dataset of 32x32 RGB photos, one of 10 classes each; already 3-channel, unlike `FashionMNIST`.

```python
import torchvision

dataset = torchvision.datasets.CIFAR10(root="DATA/cifar10", train=True, download=True)
print(len(dataset))
image, label = dataset[0]
print(image.size, dataset.classes[label])
```

```text
50000
(32, 32) frog
```

- [`torchvision.datasets.ImageFolder`](https://pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html#torchvision.datasets.ImageFolder) - Loads raw images from a directory of per-class subfolders; unlike `FashionMNIST`/`CIFAR10` there is no `download=True`, so the directory must already exist on disk. Classes are assigned label indices in sorted folder-name order.

```python
import torchvision

dataset = torchvision.datasets.ImageFolder("DATA/clouds/clouds_train")
print(len(dataset))
image, label = dataset[0]
print(image.size, dataset.classes[label])
```

```text
474
(256, 256) cirriform clouds
```

## Week 09

### json

- [`json.load`](https://docs.python.org/3/library/json.html#json.load) - Reads a JSON document from a text file object and returns it as the corresponding Python objects (dicts, lists, scalars).

```python
import io
import json

handle = io.StringIO('{"classes": ["cat", "dog"], "n": 2}')
payload = json.load(handle)
print(payload["classes"])
print(payload["n"])
```

```text
['cat', 'dog']
2
```

### os

- [`os.path.join`](https://docs.python.org/3/library/os.path.html#os.path.join) - Joins one or more path components with the OS-specific separator.

```python
import os

print(os.path.join("DATA", "voc_detection", "annotations.json"))
```

```text
DATA/voc_detection/annotations.json
```

### typing

- [`typing.cast`](https://docs.python.org/3/library/typing.html#typing.cast) - Tells a static type checker to treat a value as a given type; at runtime it returns the value unchanged and does no conversion.

```python
import typing

value = typing.cast(int, "7")
print(value)
print(type(value).__name__)
```

```text
7
str
```

### random

- [`random.Random`](https://docs.python.org/3/library/random.html#random.Random) - A standalone random-number generator instance; seed it for a private, reproducible stream independent of the global one.

```python
import random

rng = random.Random(42)
print([rng.randint(1, 100) for _ in range(5)])
```

```text
[82, 15, 4, 95, 36]
```

- [`random.Random.sample`](https://docs.python.org/3/library/random.html#random.Random.sample) - Returns a list of `k` unique elements chosen from a population without replacement, leaving the population unchanged.

```python
import random

rng = random.Random(42)
print(rng.sample(["a", "b", "c", "d", "e"], k=3))
```

```text
['a', 'e', 'c']
```

### pathlib

- [`pathlib.Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path) - Object-oriented filesystem path that carries the read/write and path-manipulation helpers as methods.

```python
import pathlib as pl

path = pl.Path("assets") / "w09_model_report.txt"
print(path.name)
print(path.suffix)
```

```text
w09_model_report.txt
.txt
```

- [`pathlib.Path.write_text`](https://docs.python.org/3/library/pathlib.html#pathlib.Path.write_text) - Opens the file in text mode, writes the given string, closes it, and returns the number of characters written.

```python
import pathlib as pl
import tempfile

with tempfile.TemporaryDirectory() as directory:
    path = pl.Path(directory) / "report.txt"
    written = path.write_text("map_50: 0.05\n")
    print(written)
    print(path.read_text())
```

```text
13
map_50: 0.05

```

### torch

- [`torch.manual_seed`](https://pytorch.org/docs/stable/generated/torch.manual_seed.html#torch.manual_seed) - Seeds the global RNG so subsequent random draws are reproducible.

```python
import torch

torch.manual_seed(42)
print(torch.rand(2))
```

```text
tensor([0.8823, 0.9150])
```

- [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html#torch.Generator) - A seedable random-number-generator object that can be passed to random ops for reproducible draws; `.manual_seed(n)` fixes its stream.

```python
import torch

gen = torch.Generator().manual_seed(42)
print(torch.rand(2, generator=gen))
```

```text
tensor([0.8823, 0.9150])
```

- [`torch.device`](https://pytorch.org/docs/stable/tensor_attributes.html#torch.device) - Identifies the hardware a tensor lives on (`'cpu'`, `'cuda'`, `'mps'`, ...); pass it to `.to(...)` to place computation there.

```python
import torch

device = torch.device("cpu")
print(device)
print(torch.tensor([1.0, 2.0]).to(device).device)
```

```text
cpu
cpu
```

- [`torch.backends.mps.is_available`](https://pytorch.org/docs/stable/backends.html#torch.backends.mps.is_available) - Reports whether the Apple-Silicon Metal (MPS) GPU backend is present and usable, so code can fall back to the CPU when it is not.

```python
import torch

print(isinstance(torch.backends.mps.is_available(), bool))
```

```text
True
```

- [`torch.tensor`](https://pytorch.org/docs/stable/generated/torch.tensor.html#torch.tensor) - Builds a tensor from Python data (nested lists, scalars), inferring shape and dtype.

```python
import torch

print(torch.tensor([1, 2, 3]))
```

```text
tensor([1, 2, 3])
```

- [`torch.arange`](https://pytorch.org/docs/stable/generated/torch.arange.html#torch.arange) - Returns a 1-D tensor of evenly spaced integers over a half-open range, like `range` but as a tensor.

```python
import torch

print(torch.arange(6))
```

```text
tensor([0, 1, 2, 3, 4, 5])
```

- [`torch.zeros`](https://pytorch.org/docs/stable/generated/torch.zeros.html#torch.zeros) - Allocates a tensor of a given shape filled with zeros.

```python
import torch

print(torch.zeros(3))
```

```text
tensor([0., 0., 0.])
```

- [`torch.zeros_like`](https://pytorch.org/docs/stable/generated/torch.zeros_like.html#torch.zeros_like) - Returns a tensor of zeros with the same shape, dtype, and device as the input.

```python
import torch

print(torch.zeros_like(torch.ones(2, 3)))
```

```text
tensor([[0., 0., 0.],
        [0., 0., 0.]])
```

- [`torch.rand`](https://pytorch.org/docs/stable/generated/torch.rand.html#torch.rand) - Returns a tensor of the given shape filled with random floats drawn uniformly from `[0, 1)`.

```python
import torch

torch.manual_seed(0)
print(torch.rand(3))
```

```text
tensor([0.4963, 0.7682, 0.0885])
```

- [`torch.randint`](https://pytorch.org/docs/stable/generated/torch.randint.html#torch.randint) - Returns a tensor of the given shape filled with random integers drawn uniformly from `[low, high)`.

```python
import torch

torch.manual_seed(0)
print(torch.randint(low=0, high=100, size=(2, 3)))
```

```text
tensor([[44, 39, 33],
        [60, 63, 79]])
```

- [`torch.rand_like`](https://pytorch.org/docs/stable/generated/torch.rand_like.html#torch.rand_like) - Returns a tensor of the same shape and dtype as the input, filled with random floats drawn uniformly from `[0, 1)`.

```python
import torch

torch.manual_seed(0)
print(torch.rand_like(torch.zeros(3)))
```

```text
tensor([0.4963, 0.7682, 0.0885])
```

- [`torch.randn`](https://pytorch.org/docs/stable/generated/torch.randn.html#torch.randn) - Returns a tensor of the given shape filled with random floats drawn from the standard normal distribution.

```python
import torch

torch.manual_seed(0)
print(torch.randn(3))
```

```text
tensor([ 1.5410, -0.2934, -2.1788])
```

- [`torch.stack`](https://pytorch.org/docs/stable/generated/torch.stack.html#torch.stack) - Joins a sequence of equally-shaped tensors along a new dimension, growing the rank by one.

```python
import torch

a = torch.tensor([1.0, 2.0])
b = torch.tensor([3.0, 4.0])
print(torch.stack([a, b], dim=-1))
```

```text
tensor([[1., 3.],
        [2., 4.]])
```

- [`torch.cat`](https://pytorch.org/docs/stable/generated/torch.cat.html#torch.cat) - Concatenates tensors along an existing dimension; every other dimension must match.

```python
import torch

a = torch.zeros(1, 2)
b = torch.ones(1, 3)
print(torch.cat([a, b], dim=-1))
```

```text
tensor([[0., 0., 1., 1., 1.]])
```

- [`torch.max`](https://pytorch.org/docs/stable/generated/torch.max.html#torch.max) - Given two tensors, returns their elementwise maximum (broadcasting as needed).

```python
import torch

a = torch.tensor([1.0, 5.0, 2.0])
b = torch.tensor([4.0, 0.0, 3.0])
print(torch.max(a, b))
```

```text
tensor([4., 5., 3.])
```

- [`torch.min`](https://pytorch.org/docs/stable/generated/torch.min.html#torch.min) - Given two tensors, returns their elementwise minimum (broadcasting as needed).

```python
import torch

a = torch.tensor([1.0, 5.0, 2.0])
b = torch.tensor([4.0, 0.0, 3.0])
print(torch.min(a, b))
```

```text
tensor([1., 0., 2.])
```

- [`torch.flip`](https://pytorch.org/docs/stable/generated/torch.flip.html#torch.flip) - Reverses the order of elements along the given dimensions, mirroring the tensor.

```python
import torch

image = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(torch.flip(image, dims=[1]))
```

```text
tensor([[3, 2, 1],
        [6, 5, 4]])
```

- [`torch.sigmoid`](https://pytorch.org/docs/stable/generated/torch.sigmoid.html#torch.sigmoid) - Elementwise logistic sigmoid, mapping any real value into (0, 1).

```python
import torch

print(torch.sigmoid(torch.tensor([0.0, 2.0])))
```

```text
tensor([0.5000, 0.8808])
```

- [`torch.equal`](https://pytorch.org/docs/stable/generated/torch.equal.html#torch.equal) - Returns True if the two tensors have the same shape and exactly equal elements.

```python
import torch

print(torch.equal(torch.tensor([1, 2]), torch.tensor([1, 2])))
```

```text
True
```

- [`torch.allclose`](https://pytorch.org/docs/stable/generated/torch.allclose.html#torch.allclose) - Returns True if every pair of elements is equal within a relative and absolute tolerance; the float-safe counterpart of `torch.equal`.

```python
import torch

a = torch.tensor([1.0, 2.0])
b = torch.tensor([1.0 + 1e-9, 2.0])
print(torch.allclose(a, b))
```

```text
True
```

- [`torch.isfinite`](https://pytorch.org/docs/stable/generated/torch.isfinite.html#torch.isfinite) - Returns a boolean tensor marking which elements are finite (neither infinite nor NaN).

```python
import torch

print(torch.isfinite(torch.tensor([1.0, float("inf"), float("nan")])))
```

```text
tensor([ True, False, False])
```

- [`torch.isnan`](https://pytorch.org/docs/stable/generated/torch.isnan.html#torch.isnan) - Returns a boolean tensor marking which elements are NaN.

```python
import torch

print(torch.isnan(torch.tensor([1.0, float("nan"), 3.0])))
```

```text
tensor([False,  True, False])
```

- [`torch.all`](https://pytorch.org/docs/stable/generated/torch.all.html#torch.all) - Returns True (as a scalar tensor) if every element of the input is truthy.

```python
import torch

print(torch.all(torch.tensor([True, True, False])))
```

```text
tensor(False)
```

- [`torch.no_grad`](https://pytorch.org/docs/stable/generated/torch.no_grad.html#torch.no_grad) - Context manager that disables autograd tracking for the operations inside it.

```python
import torch

x = torch.tensor([1.0], requires_grad=True)
with torch.no_grad():
    y = x * 2
print(y.requires_grad)
```

```text
False
```

- [`torch.float32`](https://pytorch.org/docs/stable/tensor_attributes.html#torch.dtype) - The 32-bit floating-point dtype; the default type for network weights, activations, and image tensors.

```python
import torch

print(torch.tensor([1, 2, 3], dtype=torch.float32))
```

```text
tensor([1., 2., 3.])
```

- [`torch.int64`](https://pytorch.org/docs/stable/tensor_attributes.html#torch.dtype) - The 64-bit signed-integer dtype (also spelled `torch.long`); the standard type for class labels and indices.

```python
import torch

print(torch.tensor([1.0, 2.0], dtype=torch.int64))
```

```text
tensor([1, 2])
```

- [`torch.bool`](https://pytorch.org/docs/stable/tensor_attributes.html#torch.dtype) - The boolean dtype; tensors of `True`/`False` used as masks to select or combine elements.

```python
import torch

print(torch.ones(3, dtype=torch.bool))
```

```text
tensor([True, True, True])
```

- [`torch.Tensor.to`](https://pytorch.org/docs/stable/generated/torch.Tensor.to.html#torch.Tensor.to) - Returns a tensor (or module) moved or cast to a given device or dtype.

```python
import torch

x = torch.tensor([1, 2, 3])
print(x.to(torch.float32))
```

```text
tensor([1., 2., 3.])
```

- [`torch.Tensor.cpu`](https://pytorch.org/docs/stable/generated/torch.Tensor.cpu.html#torch.Tensor.cpu) - Returns a copy of the tensor in CPU memory, a no-op if it is already there; the usual step before converting to NumPy or Python.

```python
import torch

x = torch.tensor([1.0, 2.0])
print(x.cpu().device)
```

```text
cpu
```

- [`torch.Tensor.clone`](https://pytorch.org/docs/stable/generated/torch.Tensor.clone.html#torch.Tensor.clone) - Returns a copy of the tensor in fresh memory.

```python
import torch

x = torch.tensor([1.0, 2.0])
c = x.clone()
c[0] = 9.0
print(x)
print(c)
```

```text
tensor([1., 2.])
tensor([9., 2.])
```

- [`torch.Tensor.item`](https://pytorch.org/docs/stable/generated/torch.Tensor.item.html#torch.Tensor.item) - Returns the value of a one-element tensor as a plain Python number.

```python
import torch

print(torch.tensor([7.0]).sum().item())
```

```text
7.0
```

- [`torch.Tensor.tolist`](https://pytorch.org/docs/stable/generated/torch.Tensor.tolist.html#torch.Tensor.tolist) - Returns the tensor's contents as nested Python lists (or a scalar), detaching from the tensor.

```python
import torch

print(torch.tensor([[1.0, 2.0], [3.0, 4.0]]).tolist())
```

```text
[[1.0, 2.0], [3.0, 4.0]]
```

- [`torch.Tensor.numpy`](https://pytorch.org/docs/stable/generated/torch.Tensor.numpy.html#torch.Tensor.numpy) - Returns a NumPy array sharing the CPU tensor's memory; the bridge to libraries such as matplotlib.

```python
import torch

array = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).numpy()
print(type(array).__name__)
print(array.shape)
```

```text
ndarray
(2, 2)
```

- [`torch.Tensor.reshape`](https://pytorch.org/docs/stable/generated/torch.Tensor.reshape.html#torch.Tensor.reshape) - Returns a tensor with the same data in a new shape.

```python
import torch

print(torch.tensor([3.0, 4.0]).reshape(2, 1).shape)
```

```text
torch.Size([2, 1])
```

- [`torch.Tensor.repeat`](https://pytorch.org/docs/stable/generated/torch.Tensor.repeat.html#torch.Tensor.repeat) - Returns a tensor that tiles the original a given number of times along each dimension; the repeat count is given per dimension.

```python
import torch

print(torch.tensor([1, 2]).repeat(3, 1))
```

```text
tensor([[1, 2],
        [1, 2],
        [1, 2]])
```

- [`torch.Tensor.numel`](https://pytorch.org/docs/stable/generated/torch.Tensor.numel.html#torch.Tensor.numel) - Returns the total number of elements in the tensor, across all dimensions; summed over a model's parameters it gives the parameter count.

```python
import torch

print(torch.zeros(3, 4).numel())
```

```text
12
```

- [`torch.Tensor.view`](https://pytorch.org/docs/stable/generated/torch.Tensor.view.html#torch.Tensor.view) - Returns a new view of the same data in a compatible shape, without copying; requires the tensor be contiguous.

```python
import torch

print(torch.arange(6).view(2, 3))
```

```text
tensor([[0, 1, 2],
        [3, 4, 5]])
```

- [`torch.Tensor.permute`](https://pytorch.org/docs/stable/generated/torch.Tensor.permute.html#torch.Tensor.permute) - Returns a view with the dimensions reordered, e.g. turning a `(C, H, W)` image into `(H, W, C)` for display.

```python
import torch

image = torch.zeros(3, 8, 8)
print(image.permute(1, 2, 0).shape)
```

```text
torch.Size([8, 8, 3])
```

- [`torch.Tensor.unsqueeze`](https://pytorch.org/docs/stable/generated/torch.Tensor.unsqueeze.html#torch.Tensor.unsqueeze) - Returns a tensor with a new size-one dimension inserted at the given position, e.g. adding a batch axis.

```python
import torch

print(torch.tensor([1, 2, 3]).unsqueeze(-1).shape)
```

```text
torch.Size([3, 1])
```

- [`torch.Tensor.sum`](https://pytorch.org/docs/stable/generated/torch.Tensor.sum.html#torch.Tensor.sum) - Sums tensor elements, either over the whole tensor or along a given dimension.

```python
import torch

print((torch.tensor([3.0, 4.0]) ** 2).sum())
```

```text
tensor(25.)
```

- [`torch.Tensor.mean`](https://pytorch.org/docs/stable/generated/torch.Tensor.mean.html#torch.Tensor.mean) - Averages tensor elements, either over the whole tensor or along a given dimension.

```python
import torch

print(torch.tensor([[1.0, 2.0], [3.0, 4.0]]).mean(dim=0))
```

```text
tensor([2., 3.])
```

- [`torch.Tensor.max`](https://pytorch.org/docs/stable/generated/torch.Tensor.max.html#torch.Tensor.max) - Along a dimension, returns both the maximum values and their indices as a named `(values, indices)` pair.

```python
import torch

values, indices = torch.tensor([[0.1, 0.7, 0.2]]).max(dim=-1)
print(values)
print(indices)
```

```text
tensor([0.7000])
tensor([1])
```

- [`torch.Tensor.min`](https://pytorch.org/docs/stable/generated/torch.Tensor.min.html#torch.Tensor.min) - The minimum element of the tensor (over the whole tensor, or along a given dimension).

```python
import torch

print(torch.tensor([3.0, 1.0, 2.0]).min().item())
```

```text
1.0
```

- [`torch.Tensor.nonzero`](https://pytorch.org/docs/stable/generated/torch.Tensor.nonzero.html#torch.Tensor.nonzero) - Returns the indices of every non-zero element, one row of coordinates per element.

```python
import torch

print(torch.tensor([[0, 1], [1, 0]]).nonzero())
```

```text
tensor([[0, 1],
        [1, 0]])
```

- [`torch.Tensor.argmax`](https://pytorch.org/docs/stable/generated/torch.Tensor.argmax.html#torch.Tensor.argmax) - The index of the largest element (over the whole tensor, or along a given dimension).

```python
import torch

logits = torch.tensor([0.1, 3.0, 0.2, 1.5])
print(logits.argmax().item())
```

```text
1
```

- [`torch.Tensor.clamp`](https://pytorch.org/docs/stable/generated/torch.Tensor.clamp.html#torch.Tensor.clamp) - Returns the tensor with every element limited to a `[min, max]` range; pass only `min` to floor it, e.g. clamping to zero.

```python
import torch

print(torch.tensor([-1.0, 0.5, 2.0]).clamp(min=0.0))
```

```text
tensor([0.0000, 0.5000, 2.0000])
```

- [`torch.Tensor.sqrt`](https://pytorch.org/docs/stable/generated/torch.Tensor.sqrt.html#torch.Tensor.sqrt) - Returns the elementwise square root of the tensor.

```python
import torch

print(torch.tensor([1.0, 4.0, 9.0]).sqrt())
```

```text
tensor([1., 2., 3.])
```

- [`torch.Tensor.abs`](https://pytorch.org/docs/stable/generated/torch.Tensor.abs.html#torch.Tensor.abs) - Returns the elementwise absolute value of the tensor.

```python
import torch

print(torch.tensor([-3.0, 2.0, -1.0]).abs())
```

```text
tensor([3., 2., 1.])
```

- [`torch.Tensor.scatter_`](https://pytorch.org/docs/stable/generated/torch.Tensor.scatter_.html#torch.Tensor.scatter_) - Writes values into the tensor in place at positions given by an index tensor along one dimension.

```python
import torch

responsible = torch.zeros(2, 3, dtype=torch.bool)
best = torch.tensor([0, 2])
responsible.scatter_(-1, best.unsqueeze(-1), True)
print(responsible)
```

```text
tensor([[ True, False, False],
        [False, False,  True]])
```

- [`torch.Tensor.any`](https://pytorch.org/docs/stable/generated/torch.Tensor.any.html#torch.Tensor.any) - Returns True (as a scalar tensor) if at least one element is truthy.

```python
import torch

print(torch.tensor([False, False, True]).any())
```

```text
tensor(True)
```

- [`torch.Tensor.all`](https://pytorch.org/docs/stable/generated/torch.Tensor.all.html#torch.Tensor.all) - Returns True (as a scalar tensor) if every element is truthy.

```python
import torch

print(torch.tensor([True, True, True]).all())
```

```text
tensor(True)
```

- [`torch.Tensor.backward`](https://pytorch.org/docs/stable/generated/torch.Tensor.backward.html#torch.Tensor.backward) - Runs backpropagation from a scalar loss, populating the `.grad` of every tensor that fed into it.

```python
import torch

x = torch.tensor([2.0, 3.0], requires_grad=True)
(x**2).sum().backward()
print(x.grad)
```

```text
tensor([4., 6.])
```

- [`torch.Tensor.grad`](https://pytorch.org/docs/stable/generated/torch.Tensor.grad.html#torch.Tensor.grad) - The gradient accumulated into this tensor by the last `backward()`; `None` until one runs.

```python
import torch

x = torch.tensor([2.0, 3.0], requires_grad=True)
print(x.grad)
(x**2).sum().backward()
print(x.grad)
```

```text
None
tensor([4., 6.])
```

- [`torch.nn.Module`](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module) - Base class for all neural-network modules; holds parameters and submodules and defines a forward pass.

```python
import torch
from torch import nn


class Square(nn.Module):
    def forward(self, x):
        return x**2


print(Square()(torch.tensor([3.0])))
```

```text
tensor([9.])
```

- [`torch.nn.LeakyReLU`](https://pytorch.org/docs/stable/generated/torch.nn.LeakyReLU.html#torch.nn.LeakyReLU) - The leaky rectified-linear activation: passes positives through unchanged and lets negatives through scaled by a small slope, so gradients never fully die.

```python
import torch
from torch import nn

print(nn.LeakyReLU(0.1)(torch.tensor([-2.0, 0.0, 3.0])))
```

```text
tensor([-0.2000,  0.0000,  3.0000])
```

- [`torch.nn.AdaptiveAvgPool2d`](https://pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool2d.html#torch.nn.AdaptiveAvgPool2d) - Average-pools a 4-D image batch down to a fixed output height and width regardless of the input size, by choosing the pooling windows for you.

```python
import torch
from torch import nn

pool = nn.AdaptiveAvgPool2d((7, 7))
print(pool(torch.ones(1, 16, 20, 20)).shape)
```

```text
torch.Size([1, 16, 7, 7])
```

- [`torch.nn.Linear`](https://pytorch.org/docs/stable/generated/torch.nn.Linear.html#torch.nn.Linear) - A fully connected layer computing `x @ W.T + b`, mapping the last dimension from `in_features` to `out_features`.

```python
import torch
from torch import nn

torch.manual_seed(0)
layer = nn.Linear(4, 2)
print(layer(torch.ones(1, 4)).shape)
```

```text
torch.Size([1, 2])
```

- [`torch.nn.Linear.out_features`](https://pytorch.org/docs/stable/generated/torch.nn.Linear.html#torch.nn.Linear) - The size of the layer's output (its last dimension); read it to confirm a head's width.

```python
from torch import nn

print(nn.Linear(4, 2).out_features)
```

```text
2
```

- [`torch.nn.Linear.weight`](https://pytorch.org/docs/stable/generated/torch.nn.Linear.html#torch.nn.Linear) - The layer's learnable weight matrix, of shape `(out_features, in_features)`; comparing two layers' weights checks whether they were initialized identically.

```python
import torch
from torch import nn

torch.manual_seed(0)
print(nn.Linear(4, 2).weight.shape)
```

```text
torch.Size([2, 4])
```

- [`torch.nn.Sequential`](https://pytorch.org/docs/stable/generated/torch.nn.Sequential.html#torch.nn.Sequential) - A container that chains modules, feeding each one's output into the next as a single composite module.

```python
import torch
from torch import nn

print(nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2)))
```

```text
Sequential(
  (0): Linear(in_features=4, out_features=3, bias=True)
  (1): ReLU()
  (2): Linear(in_features=3, out_features=2, bias=True)
)
```

- [`torch.nn.Module.parameters`](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.parameters) - Returns an iterator over the module's learnable parameter tensors.

```python
import torch
from torch import nn

layer = nn.Linear(2, 1)
print([p.shape for p in layer.parameters()])
```

```text
[torch.Size([1, 2]), torch.Size([1])]
```

- [`torch.nn.Module.to`](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.to) - Moves and/or casts all the module's parameters and buffers, in place, to a device or dtype.

```python
import torch
from torch import nn

model = nn.Linear(3, 2).to("cpu")
print(next(model.parameters()).device)
```

```text
cpu
```

- [`torch.nn.Module.__call__`](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module) - Invoking a module like a function runs its `forward`, wrapped with hook handling; the idiomatic way to apply it.

```python
import torch
from torch import nn

torch.manual_seed(0)
layer = nn.Linear(3, 2)
print(layer(torch.ones(1, 3)).shape)
```

```text
torch.Size([1, 2])
```

- [`torch.optim.AdamW`](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html#torch.optim.AdamW) - The Adam optimizer with *decoupled* weight decay: adaptive per-parameter learning rates with momentum, but the `weight_decay` term is applied directly to the weights rather than folded into the gradient, which regularizes more cleanly than Adam's L2. A strong default for training neural networks.

```python
import torch
from torch import nn

optimizer = torch.optim.AdamW(nn.Linear(2, 2).parameters(), lr=1e-3, weight_decay=5e-4)
print(type(optimizer).__name__)
```

```text
AdamW
```

- [`torch.optim.Optimizer.zero_grad`](https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html#torch.optim.Optimizer.zero_grad) - Clears the gradients of all optimized parameters before the next backward pass; `set_to_none=True` frees them instead of zeroing.

```python
import torch
from torch import nn

layer = nn.Linear(2, 1)
optimizer = torch.optim.AdamW(layer.parameters())
layer(torch.ones(1, 2)).sum().backward()
optimizer.zero_grad(set_to_none=True)
print(layer.weight.grad)
```

```text
None
```

- [`torch.optim.Optimizer.step`](https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.step.html#torch.optim.Optimizer.step) - Applies one optimization update to every parameter from its current gradient.

```python
import torch
from torch import nn

torch.manual_seed(0)
layer = nn.Linear(2, 1)
optimizer = torch.optim.AdamW(layer.parameters(), lr=0.1)
before = layer.weight.clone()
layer(torch.ones(1, 2)).sum().backward()
optimizer.step()
print(torch.equal(layer.weight, before))
```

```text
False
```

- [`torch.optim.lr_scheduler.CosineAnnealingLR`](https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html#torch.optim.lr_scheduler.CosineAnnealingLR) - Anneals the learning rate along a cosine curve from its initial value toward zero over `T_max` steps; call `.step()` once per epoch after the optimizer.

```python
import torch
from torch import nn

torch.manual_seed(0)
layer = nn.Linear(2, 2)
optimizer = torch.optim.AdamW(layer.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
print(round(scheduler.get_last_lr()[0], 4))
layer(torch.ones(1, 2)).sum().backward()
optimizer.step()
scheduler.step()
print(round(scheduler.get_last_lr()[0], 4))
```

```text
0.1
0.05
```

- [`torch.utils.data.Dataset`](https://pytorch.org/docs/stable/data.html#torch.utils.data.Dataset) - Abstract base for map-style datasets; subclass it and implement `__len__` and `__getitem__` so a `DataLoader` can index and batch it.

```python
import torch
from torch.utils import data


class SquaresDataset(data.Dataset):
    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> tuple[int, int]:
        return index, index**2


dataset = SquaresDataset(4)
print(len(dataset))
print(dataset[3])
```

```text
4
(3, 9)
```

- [`torch.utils.data.DataLoader`](https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader) - Iterates a dataset in mini-batches, with optional shuffling, so a training loop can stream batches.

```python
import torch
from torch.utils import data

dataset = data.TensorDataset(torch.arange(6).view(3, 2))
loader = data.DataLoader(dataset, batch_size=2, shuffle=False)
for (batch,) in loader:
    print(batch)
```

```text
tensor([[0, 1],
        [2, 3]])
tensor([[4, 5]])
```

- [`torch.testing.assert_close`](https://pytorch.org/docs/stable/testing.html#torch.testing.assert_close) - Asserts that two tensors are equal within numeric tolerances, raising `AssertionError` with a rich diff if not.

```python
import torch

torch.testing.assert_close(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]))
print("tensors match")
```

```text
tensors match
```

### torchvision

> [!NOTE]
> These use the `torchvision.transforms.v2` functional API (the modern replacement for
> `torchvision.transforms.functional`), which has the same signatures for plain image ops.

- [`torchvision.transforms.v2.functional.resize`](https://pytorch.org/vision/stable/generated/torchvision.transforms.v2.functional.resize.html#torchvision.transforms.v2.functional.resize) - Resizes a PIL image or tensor to a given `[height, width]`, interpolating the pixels.

```python
from PIL import Image
from torchvision.transforms.v2 import functional as TF

image = Image.new("RGB", (8, 4), color=(255, 0, 0))
resized = TF.resize(image, [8, 16])
print(resized.size)
```

```text
(16, 8)
```

- [`torchvision.transforms.v2.functional.pad`](https://pytorch.org/vision/stable/generated/torchvision.transforms.v2.functional.pad.html#torchvision.transforms.v2.functional.pad) - Pads the borders of an image with a constant `fill` colour; the `[left, top, right, bottom]` form letterboxes an image to a square.

```python
from PIL import Image
from torchvision.transforms.v2 import functional as TF

image = Image.new("RGB", (16, 8), color=(255, 0, 0))
padded = TF.pad(image, [0, 4, 0, 4], fill=114)
print(padded.size)
```

```text
(16, 16)
```

- [`torchvision.transforms.v2.functional.to_image`](https://pytorch.org/vision/stable/generated/torchvision.transforms.v2.functional.to_image.html#torchvision.transforms.v2.functional.to_image) and [`torchvision.transforms.v2.functional.to_dtype`](https://pytorch.org/vision/stable/generated/torchvision.transforms.v2.functional.to_dtype.html#torchvision.transforms.v2.functional.to_dtype) - Convert a PIL image (or NumPy array) to a `(C, H, W)` tensor, then cast it to a float dtype with `scale=True` scaling pixel values into `[0, 1]`; together these replace the deprecated `torchvision.transforms.functional.to_tensor`.

```python
import torch
from PIL import Image
from torchvision.transforms.v2 import functional as TF

tensor = TF.to_dtype(
    TF.to_image(Image.new("RGB", (16, 16), color=(255, 0, 0))),
    torch.float32,
    scale=True,
)
print(tensor.shape)
print(round(tensor.max().item(), 4))
```

```text
torch.Size([3, 16, 16])
1.0
```

### PIL

> [!NOTE]
> A third-party package; install it with `pip install pillow` before importing.

- [`PIL.Image.open`](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.open) - Opens an image file lazily, returning an `Image` object whose pixels are read on first use.

```python
import os
import tempfile

from PIL import Image

with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, "x.png")
    Image.new("L", (4, 2)).save(path)
    image = Image.open(path)
    print(image.size)
```

```text
(4, 2)
```

- [`PIL.Image.new`](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.new) - Creates a new blank image of a given mode and size, optionally filled with a colour.

```python
from PIL import Image

image = Image.new("RGB", (200, 100))
print(image.size)
```

```text
(200, 100)
```

- [`PIL.Image.Image.convert`](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.convert) - Returns a copy of the image converted to another mode, e.g. `'RGB'` to guarantee three colour channels.

```python
from PIL import Image

image = Image.new("L", (4, 2)).convert("RGB")
print(image.mode)
```

```text
RGB
```

- [`PIL.Image.Image.size`](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.size) - The image's `(width, height)` in pixels, as a tuple.

```python
from PIL import Image

print(Image.new("RGB", (200, 100)).size)
```

```text
(200, 100)
```

- [`PIL.Image.Image.mode`](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.mode) - The image's colour mode as a string, e.g. `'RGB'` for three channels or `'L'` for greyscale.

```python
from PIL import Image

print(Image.new("RGB", (200, 100)).mode)
```

```text
RGB
```

### matplotlib

> [!NOTE]
> A third-party package; install it with `pip install matplotlib` before importing.

- [`matplotlib.use`](https://matplotlib.org/stable/api/matplotlib_configuration_api.html#matplotlib.use) - Selects the rendering backend; set `'Agg'` before importing `pyplot` to draw to files with no display, as on a headless machine.

```python
import matplotlib

matplotlib.use("Agg")
print(matplotlib.get_backend())
```

```text
Agg
```

- [`matplotlib.axes.Axes.imshow`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.imshow.html#matplotlib.axes.Axes.imshow) - Draws array data as an image on the axes, mapping values to colours; the way to display an image tensor.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.imshow([[0, 1, 2, 3], [3, 2, 1, 0]], cmap="gray")
```

Without: ![before](assets/w09_cheatsheet_imshow_before.png)
With:    ![after](assets/w09_cheatsheet_imshow_after.png)

- [`matplotlib.axes.Axes.add_patch`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.add_patch.html#matplotlib.axes.Axes.add_patch) - Adds a shape (a `Patch` such as a rectangle) to the axes.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.imshow([[0, 1, 2, 3], [3, 2, 1, 0]], cmap="gray")
axis.add_patch(
    patches.Rectangle((0.5, 0.0), 2.0, 1.0, fill=False, edgecolor="lime", linewidth=2)
)
```

Without: ![before](assets/w09_cheatsheet_rectangle_before.png)
With:    ![after](assets/w09_cheatsheet_rectangle_after.png)

- [`matplotlib.patches.Rectangle`](https://matplotlib.org/stable/api/_as_gen/matplotlib.patches.Rectangle.html#matplotlib.patches.Rectangle) - A rectangle patch defined by its lower-left `(x, y)`, width, and height; `fill=False` draws only the outline.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.imshow([[0, 1, 2, 3], [3, 2, 1, 0]], cmap="gray")
axis.add_patch(
    patches.Rectangle((0.5, 0.0), 2.0, 1.0, fill=False, edgecolor="lime", linewidth=2)
)
```

Without: ![before](assets/w09_cheatsheet_rectangle_before.png)
With:    ![after](assets/w09_cheatsheet_rectangle_after.png)

- [`matplotlib.axes.Axes.text`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.text.html#matplotlib.axes.Axes.text) - Draws a text string at data coordinates `(x, y)`.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.imshow([[0, 1, 2, 3], [3, 2, 1, 0]], cmap="gray")
axis.text(0.5, 0.0, "horse", color="lime", fontsize=12)
```

Without: ![before](assets/w09_cheatsheet_text_before.png)
With:    ![after](assets/w09_cheatsheet_text_after.png)

- [`matplotlib.axes.Axes.axis`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.axis.html#matplotlib.axes.Axes.axis) - Configures the axis lines and ticks; `'off'` hides them entirely, leaving only the image.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.imshow([[0, 1, 2, 3], [3, 2, 1, 0]], cmap="gray")
axis.axis("off")
```

Without: ![before](assets/w09_cheatsheet_axis_before.png)
With:    ![after](assets/w09_cheatsheet_axis_after.png)

- [`matplotlib.figure.Figure.savefig`](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html#matplotlib.figure.Figure.savefig) - Writes the figure to an image file; `dpi` sets the resolution. Its whole job is producing the file, so there is nothing to show but that the file appears.

```python
import os
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, "figure.png")
    figure.savefig(path, dpi=100)
    print(os.path.exists(path))
```

```text
True
```

### tqdm

> [!NOTE]
> A third-party package; install it with `pip install tqdm` before importing.

- [`tqdm.tqdm`](https://github.com/tqdm/tqdm#usage) - Wraps any iterable to display a live progress bar as it is consumed, while yielding its items unchanged.

```python
import io

import tqdm

buffer = io.StringIO()
total = 0
for value in tqdm.tqdm([10, 20, 30], desc="Sum", file=buffer):
    total += value
print(total)
```

```text
60
```

- [`tqdm.tqdm.set_postfix`](https://github.com/tqdm/tqdm#description-and-additional-stats) - Sets key-value metrics that the bar appends to its trailing text, so a live figure like the running loss updates in place as the loop advances.

```python
import io

import tqdm

buffer = io.StringIO()
bar = tqdm.tqdm([1, 2, 3], desc="Train", file=buffer)
for step in bar:
    bar.set_postfix(loss=f"{1.0 / step:.4f}")
print(bar.postfix)
```

```text
loss=0.3333
```

### torchmetrics

> [!NOTE]
> A third-party package; install it with `pip install torchmetrics` before importing.

- [`torchmetrics.detection.MeanAveragePrecision`](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html) - Stateful object-detection metric; `update` accumulates predicted and ground-truth boxes across batches and `compute` returns COCO-style `map` and `map_50`. `box_format='xyxy'` reads corner boxes.

```python
import torch
from torchmetrics.detection import mean_ap

metric = mean_ap.MeanAveragePrecision(box_format="xyxy", backend="faster_coco_eval")
preds = [
    {
        "boxes": torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([0]),
    }
]
target = [
    {
        "boxes": torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
        "labels": torch.tensor([0]),
    }
]
metric.update(preds, target)
print(round(metric.compute()["map_50"].item(), 4))
```

```text
1.0
```

### unittest

Each entry shows the function under test in one block and, in a second block, a `unittest.TestCase` exercising it - following the course's Given-When-Then structure, `expected_*`/`actual_*` naming, and `test_when_..._then_...` test names. Run the tests with `pytest`.

- [`unittest.TestCase.assertTrue`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertTrue) - Fails the test unless the expression is truthy.

```python
# parity.py
def is_even(number: int) -> bool:
    """Report whether an integer is even.

    :param int number: the integer to test
    :return bool: True if the number is divisible by two
    """
    return number % 2 == 0
```

```python
# tests/test_parity.py
import unittest

from parity import is_even


class TestIsEven(unittest.TestCase):
    def test_when_the_number_is_even_then_it_returns_true(self):
        # Given: an even number
        number = 4

        # When: we check whether it is even
        actual_result = is_even(number)

        # Then: the result is truthy
        self.assertTrue(actual_result)
```

- [`unittest.TestCase.assertFalse`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertFalse) - Fails the test unless the expression is falsy.

```python
# parity.py
def is_even(number: int) -> bool:
    """Report whether an integer is even.

    :param int number: the integer to test
    :return bool: True if the number is divisible by two
    """
    return number % 2 == 0
```

```python
# tests/test_parity.py
import unittest

from parity import is_even


class TestIsEven(unittest.TestCase):
    def test_when_the_number_is_odd_then_it_returns_false(self):
        # Given: an odd number
        number = 5

        # When: we check whether it is even
        actual_result = is_even(number)

        # Then: the result is falsy
        self.assertFalse(actual_result)
```

- [`unittest.TestCase.assertGreater`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertGreater) - Fails the test unless the first argument is strictly greater than the second.

```python
# vocab.py
def vocab_size(merges: list[tuple[int, int]]) -> int:
    """Compute a byte-level tokenizer's vocabulary size.

    :param list[tuple[int, int]] merges: the learned merge rules
    :return int: the 256-byte baseline plus one id per merge
    """
    return 256 + len(merges)
```

```python
# tests/test_vocab.py
import unittest

from vocab import vocab_size


class TestVocabSize(unittest.TestCase):
    def test_when_there_are_merges_then_the_size_exceeds_the_byte_baseline(self):
        # Given: a tokenizer trained with three merges
        merges = [(1, 2), (3, 4), (5, 6)]
        byte_baseline = 256

        # When: we compute the vocabulary size
        actual_size = vocab_size(merges)

        # Then: it exceeds the 256-byte baseline
        self.assertGreater(actual_size, byte_baseline)
```

- [`unittest.TestCase.assertGreaterEqual`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertGreaterEqual) - Fails the test unless the first argument is greater than or equal to the second (`>=`).

```python
# pixels.py
def clamp_pixel(value: float) -> float:
    """Clamp a pixel intensity into the valid [0, 1] range.

    :param float value: the raw intensity
    :return float: the intensity limited to [0, 1]
    """
    return min(1.0, max(0.0, value))
```

```python
# tests/test_pixels.py
import unittest

from pixels import clamp_pixel


class TestClampPixel(unittest.TestCase):
    def test_when_value_is_below_zero_then_it_is_floored_at_zero(self):
        # Given: a negative intensity
        value = -0.3
        lower_bound = 0.0

        # When: we clamp it
        actual = clamp_pixel(value)

        # Then: it never drops below the lower bound
        self.assertGreaterEqual(actual, lower_bound)
```

- [`unittest.TestCase.assertLess`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertLess) - Fails the test unless the first argument is strictly less than the second.

```python
# training.py
def train_loss_curve() -> list[float]:
    """Return the per-epoch training loss recorded during a run.

    :return list[float]: the loss at each epoch, in order
    """
    return [9.3, 5.6, 3.8, 2.7]
```

```python
# tests/test_training.py
import unittest

from training import train_loss_curve


class TestTrainLossCurve(unittest.TestCase):
    def test_when_training_finishes_then_the_final_loss_is_below_the_initial_loss(self):
        # Given: the recorded loss curve
        losses = train_loss_curve()
        initial_loss = losses[0]

        # When: we take the final loss
        actual_final_loss = losses[-1]

        # Then: it is below the initial loss
        self.assertLess(actual_final_loss, initial_loss)
```

- [`unittest.TestCase.assertLessEqual`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertLessEqual) - Fails the test unless the first argument is less than or equal to the second (`<=`).

```python
# pixels.py
def clamp_pixel(value: float) -> float:
    """Clamp a pixel intensity into the valid [0, 1] range.

    :param float value: the raw intensity
    :return float: the intensity limited to [0, 1]
    """
    return min(1.0, max(0.0, value))
```

```python
# tests/test_pixels.py
import unittest

from pixels import clamp_pixel


class TestClampPixel(unittest.TestCase):
    def test_when_value_exceeds_one_then_it_is_capped_at_one(self):
        # Given: an intensity above the valid range
        value = 1.5
        upper_bound = 1.0

        # When: we clamp it
        actual = clamp_pixel(value)

        # Then: it never exceeds the upper bound
        self.assertLessEqual(actual, upper_bound)
```

- [`unittest.TestCase.assertNotIn`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertNotIn) - Fails the test unless the member is absent from the container.

```python
# tokenizer.py
def tokenize(text: str) -> list[str]:
    """Split text into whitespace-separated tokens.

    :param str text: the text to tokenize
    :return list[str]: the tokens, in order
    """
    return text.split()
```

```python
# tests/test_tokenizer.py
import unittest

from tokenizer import tokenize


class TestTokenize(unittest.TestCase):
    def test_when_a_word_is_absent_then_it_is_not_among_the_tokens(self):
        # Given: text that does not contain the word "cat"
        text = "hello world"
        absent_token = "cat"

        # When: we tokenize it
        actual_tokens = tokenize(text)

        # Then: the word is not among the tokens
        self.assertNotIn(absent_token, actual_tokens)
```

- [`unittest.main`](https://docs.python.org/3/library/unittest.html#unittest.main) - Discovers and runs the `TestCase` classes in the current module; the standard `if __name__ == '__main__':` guard calls it so the file runs its own tests when executed directly.

```python
# calculator.py
def add(first: int, second: int) -> int:
    """Add two integers.

    :param int first: the first addend
    :param int second: the second addend
    :return int: their sum
    """
    return first + second
```

```python
# tests/test_calculator.py
import unittest

from calculator import add


class TestAdd(unittest.TestCase):
    def test_when_the_operands_are_positive_then_it_returns_their_sum(self):
        # Given: two positive operands
        first = 2
        second = 3
        expected_sum = 5

        # When: we add them
        actual_sum = add(first, second)

        # Then: it returns their sum
        self.assertEqual(actual_sum, expected_sum)


if __name__ == "__main__":
    unittest.main()
```

## Week 11

### os

- [`os.makedirs`](https://docs.python.org/3/library/os.html#os.makedirs) - Creates a directory and any missing parents; `exist_ok=True` makes repeating the call harmless.

```python
import os
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    target = os.path.join(tmp, "assets", "plots")
    os.makedirs(target, exist_ok=True)
    os.makedirs(target, exist_ok=True)
    print(os.path.isdir(target))
```

```text
True
```

### time

- [`time.perf_counter`](https://docs.python.org/3/library/time.html#time.perf_counter) - Returns a high-resolution clock reading in seconds; only the difference between two readings is meaningful.

```python
import time

start = time.perf_counter()
total = sum(range(1_000_000))
elapsed = time.perf_counter() - start
print(type(elapsed).__name__, elapsed > 0.0)
```

```text
float True
```

### functools

- [`functools.partial`](https://docs.python.org/3/library/functools.html#functools.partial) - Freezes some arguments of a function, returning a new callable that takes the rest.

```python
from functools import partial


def power(base: int, exponent: int) -> int:
    return base**exponent


square = partial(power, exponent=2)
print(square(7))
print(square.func.__name__, square.keywords)
```

```text
49
power {'exponent': 2}
```

### inspect

- [`inspect.signature`](https://docs.python.org/3/library/inspect.html#inspect.signature) - Returns a callable's `Signature`, exposing its parameters, their defaults and its annotations.

```python
import inspect


def scale(value: float, factor: float = 2.0) -> float:
    return value * factor


signature = inspect.signature(scale)
print(signature)
print(list(signature.parameters))
print(signature.parameters["factor"].default)
```

```text
(value: float, factor: float = 2.0) -> float
['value', 'factor']
2.0
```

### collections.abc

- [`collections.abc.Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) - The abstract type of anything callable; subscript it as `Callable[[ArgTypes], ReturnType]` to annotate function parameters.

```python
from collections.abc import Callable


def apply_twice(function: Callable[[int], int], value: int) -> int:
    return function(function(value))


print(apply_twice(lambda number: number + 3, 1))
```

```text
7
```

- [`collections.abc.Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence) - The abstract type of an ordered, indexable collection such as a list or a tuple; subscript it as `Sequence[ItemType]` to accept either, and use `()` as an empty default.

```python
from collections.abc import Sequence


def first_and_rest(items: Sequence[int], extra: Sequence[int] = ()) -> list[int]:
    return [items[0], *items[1:], *extra]


print(first_and_rest((1, 2, 3), [4]))
```

```text
[1, 2, 3, 4]
```

- [`collections.abc.Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable) - The abstract type of anything that can be looped over; subscript it as `Iterable[ItemType]` to accept lists, tuples, iterators and more.

```python
from collections.abc import Iterable


def total_length(words: Iterable[str]) -> int:
    return sum(len(word) for word in words)


print(total_length(["ab", "cde"]), total_length(("x",)), total_length(iter("yz")))
```

```text
5 1 2
```

### contextlib

- [`contextlib.redirect_stdout`](https://docs.python.org/3/library/contextlib.html#contextlib.redirect_stdout) - Sends everything `print` writes inside the `with` block to another file-like object, so a test can capture and read a function's printed output.

```python
import contextlib
import io

buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    print("hello")
print(repr(buffer.getvalue()))
```

```text
'hello\n'
```

### typing

- [`typing.Any`](https://docs.python.org/3/library/typing.html#typing.Any) - A type annotation meaning "any type is allowed here"; type checkers impose no constraint on the value.

```python
from typing import Any


def describe(value: Any) -> str:
    return type(value).__name__


print(describe(3), describe("text"), describe([1]))
```

```text
int str list
```

- [`typing.NamedTuple`](https://docs.python.org/3/library/typing.html#typing.NamedTuple) - Base class for tuples whose positions have names and types; fields are read by name, by index, or by unpacking.

```python
from typing import NamedTuple


class Point(NamedTuple):
    x: float
    y: float


point = Point(1.5, 2.0)
x_value, y_value = point
print(point)
print(point.x, point[1], x_value + y_value)
```

```text
Point(x=1.5, y=2.0)
1.5 2.0 3.5
```

### tempfile

- [`tempfile.TemporaryDirectory`](https://docs.python.org/3/library/tempfile.html#tempfile.TemporaryDirectory) - Context manager giving a unique scratch directory that is automatically deleted on exit.

```python
import tempfile
import pathlib

with tempfile.TemporaryDirectory() as tmp:
    created = pathlib.Path(tmp).is_dir()
saved = pathlib.Path(tmp).exists()
print(created)
print(saved)
```

```text
True
False
```

### dataclasses

- [`dataclasses.dataclass`](https://docs.python.org/3/library/dataclasses.html#dataclasses.dataclass) - Class decorator that generates `__init__`, `__repr__` and `__eq__` from annotated fields; `frozen=True` makes instances immutable, so assigning to a field raises `FrozenInstanceError`.

```python
from dataclasses import FrozenInstanceError, dataclass


@dataclass(frozen=True)
class Weights:
    content: float
    style: float = 1.0


base = Weights(content=1.0)
print(base)
try:
    base.style = 5.0
except FrozenInstanceError as error:
    print(type(error).__name__)
```

```text
Weights(content=1.0, style=1.0)
FrozenInstanceError
```

- [`dataclasses.replace`](https://docs.python.org/3/library/dataclasses.html#dataclasses.replace) - Returns a copy of a dataclass instance with the given fields changed; the original is untouched, which is how a frozen instance is varied.

```python
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Weights:
    content: float
    style: float = 1.0


base = Weights(content=1.0)
variant = replace(base, style=1e6)
print(base)
print(variant)
```

```text
Weights(content=1.0, style=1.0)
Weights(content=1.0, style=1000000.0)
```

### math

- [`math.isnan`](https://docs.python.org/3/library/math.html#math.isnan) - Returns `True` only for a float that is NaN; infinities and ordinary numbers give `False`.

```python
import math

print(math.isnan(float("nan")), math.isnan(0.0), math.isnan(float("inf")))
```

```text
True False False
```

### torch

- [`torch.Size`](https://pytorch.org/docs/stable/size.html#torch.Size) - The tuple subclass a tensor's `.shape` returns; slice it or compare it to a plain tuple.

```python
import torch

shape = torch.zeros(2, 3, 4).shape
print(type(shape).__name__, shape)
print(shape[-2:])
print(shape == (2, 3, 4))
```

```text
Size torch.Size([2, 3, 4])
torch.Size([3, 4])
True
```

- [`torch.Tensor`](https://pytorch.org/docs/stable/tensors.html#torch.Tensor) - The class of every tensor; use it with `isinstance` to tell tensors from other values.

```python
import torch

print(isinstance(torch.zeros(2, 2), torch.Tensor))
print(isinstance([0.0, 0.0], torch.Tensor))
```

```text
True
False
```

- [`torch.ones`](https://pytorch.org/docs/stable/generated/torch.ones.html#torch.ones) - Returns a tensor of the given shape filled entirely with ones.

```python
import torch

print(torch.ones(2, 3))
```

```text
tensor([[1., 1., 1.],
        [1., 1., 1.]])
```

- [`torch.full`](https://pytorch.org/docs/stable/generated/torch.full.html#torch.full) - Returns a tensor of the given shape with every element set to the same fill value.

```python
import torch

print(torch.full((2, 2), 0.1))
```

```text
tensor([[0.1000, 0.1000],
        [0.1000, 0.1000]])
```

- [`torch.randperm`](https://pytorch.org/docs/stable/generated/torch.randperm.html#torch.randperm) - Returns a random permutation of the integers 0..n-1.

```python
import torch

gen = torch.Generator().manual_seed(42)
print(torch.randperm(4, generator=gen))
```

```text
tensor([2, 3, 0, 1])
```

- [`torch.eye`](https://pytorch.org/docs/stable/generated/torch.eye.html#torch.eye) - Builds an identity matrix: ones on the diagonal, zeros elsewhere.

```python
import torch

print(torch.eye(3))
```

```text
tensor([[1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.]])
```

- [`torch.roll`](https://pytorch.org/docs/stable/generated/torch.roll.html#torch.roll) - Shifts elements along a dimension, wrapping the ones pushed off one end around to the other.

```python
import torch

row = torch.tensor([1, 2, 3, 4])
print(torch.roll(row, shifts=1, dims=0))
print(torch.roll(row, shifts=-1, dims=0))
```

```text
tensor([4, 1, 2, 3])
tensor([2, 3, 4, 1])
```

- [`torch.bmm`](https://pytorch.org/docs/stable/generated/torch.bmm.html#torch.bmm) - Batched matrix multiply: pairs each `(n, m)` matrix of one `(B, n, m)` tensor with the matching `(m, p)` matrix of another.

```python
import torch

left = torch.ones(2, 2, 3)
right = torch.ones(2, 3, 4)
product = torch.bmm(left, right)
print(product.shape)
print(product[0, 0])
```

```text
torch.Size([2, 2, 4])
tensor([3., 3., 3., 3.])
```

- [`torch.mean`](https://pytorch.org/docs/stable/generated/torch.mean.html#torch.mean) - Averages all elements, or only along `dim` when one is given.

```python
import torch

values = torch.tensor([[1.0, 2.0], [3.0, 6.0]])
print(torch.mean(values))
print(torch.mean(values, dim=0))
```

```text
tensor(3.)
tensor([2., 4.])
```

- [`torch.randn_like`](https://pytorch.org/docs/stable/generated/torch.randn_like.html#torch.randn_like) - Draws standard-normal noise with the same shape, dtype and device as the given tensor.

```python
import torch

template = torch.zeros(2, 3, dtype=torch.float64)
noise = torch.randn_like(template)
print(noise.shape, noise.dtype)
print(bool((noise == 0).all()))
```

```text
torch.Size([2, 3]) torch.float64
False
```

- [`torch.nn.functional.interpolate`](https://pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html#torch.nn.functional.interpolate) - Resamples a `(N, C, H, W)` batch to a new `size` or by a `scale_factor`, using the chosen `mode`.

```python
import torch
import torch.nn.functional as F

image = torch.arange(4.0).reshape(1, 1, 2, 2)
resized = F.interpolate(image, size=(4, 4), mode="nearest")
print(resized.shape)
print(resized[0, 0])
```

```text
torch.Size([1, 1, 4, 4])
tensor([[0., 0., 1., 1.],
        [0., 0., 1., 1.],
        [2., 2., 3., 3.],
        [2., 2., 3., 3.]])
```

- [`torch.mps.synchronize`](https://pytorch.org/docs/stable/generated/torch.mps.synchronize.html#torch.mps.synchronize) - Blocks until every queued Apple-GPU (MPS) operation has finished, so a timer read afterwards includes that work.

```python
import torch

if torch.backends.mps.is_available():
    torch.mps.synchronize()
    print("waited for all queued MPS work to finish")
else:
    print("no MPS device here, so there is nothing to wait for")
```

```text
waited for all queued MPS work to finish
```

- [`torch.cuda.synchronize`](https://pytorch.org/docs/stable/generated/torch.cuda.synchronize.html#torch.cuda.synchronize) - Blocks until every queued NVIDIA-GPU (CUDA) operation has finished, so a timer read afterwards includes that work; it is the CUDA counterpart of `torch.mps.synchronize`.

```python
import torch

if torch.cuda.is_available():
    torch.cuda.synchronize()
    print("waited for all queued CUDA work to finish")
else:
    print("no CUDA device here, so there is nothing to wait for")
```

```text
no CUDA device here, so there is nothing to wait for
```

- [`torch.Tensor.detach`](https://pytorch.org/docs/stable/generated/torch.Tensor.detach.html#torch.Tensor.detach) - Returns a tensor that shares the same data but is cut out of the autograd graph.

```python
import torch

weights = torch.ones(2, requires_grad=True)
doubled = weights * 2
print(doubled.requires_grad, doubled.detach().requires_grad)
```

```text
True False
```

- [`torch.Tensor.transpose`](https://pytorch.org/docs/stable/generated/torch.Tensor.transpose.html#torch.Tensor.transpose) - Swaps two dimensions, returning a view of the same data.

```python
import torch

matrix = torch.arange(6).reshape(2, 3)
print(matrix.transpose(0, 1))
print(matrix.transpose(0, 1).shape)
```

```text
tensor([[0, 3],
        [1, 4],
        [2, 5]])
torch.Size([3, 2])
```

- [`torch.Tensor.is_contiguous`](https://pytorch.org/docs/stable/generated/torch.Tensor.is_contiguous.html#torch.Tensor.is_contiguous) - Reports whether the tensor's elements sit in memory in plain row-major order.

```python
import torch

matrix = torch.arange(6).reshape(2, 3)
print(matrix.is_contiguous(), matrix.transpose(0, 1).is_contiguous())
```

```text
True False
```

- [`torch.Tensor.contiguous`](https://pytorch.org/docs/stable/generated/torch.Tensor.contiguous.html#torch.Tensor.contiguous) - Returns the tensor itself if it is already contiguous, otherwise a row-major copy with the same values.

```python
import torch

transposed = torch.arange(6).reshape(2, 3).transpose(0, 1)
copied = transposed.contiguous()
print(copied.is_contiguous(), torch.equal(copied, transposed))
```

```text
True True
```

- [`torch.Tensor.std`](https://pytorch.org/docs/stable/generated/torch.Tensor.std.html#torch.Tensor.std) - Computes the sample standard deviation (Bessel-corrected by default), over all elements or along `dim`.

```python
import torch

values = torch.tensor([1.0, 2.0, 3.0, 4.0])
print(values.std())
```

```text
tensor(1.2910)
```

- [`torch.Tensor.flatten`](https://pytorch.org/docs/stable/generated/torch.Tensor.flatten.html#torch.Tensor.flatten) - Collapses a range of dimensions (all of them by default) into one.

```python
import torch

batch = torch.zeros(2, 3, 4)
print(batch.flatten().shape)
print(batch.flatten(start_dim=1).shape)
```

```text
torch.Size([24])
torch.Size([2, 12])
```

- [`torch.Tensor.copy_`](https://pytorch.org/docs/stable/generated/torch.Tensor.copy_.html#torch.Tensor.copy_) - Copies values from another tensor into this one in place, broadcasting if needed.

```python
import torch

target = torch.zeros(3)
target.copy_(torch.tensor([1.0, 2.0, 3.0]))
print(target)
```

```text
tensor([1., 2., 3.])
```

- [`torch.Tensor.zero_`](https://pytorch.org/docs/stable/generated/torch.Tensor.zero_.html#torch.Tensor.zero_) - Overwrites every element with zero, in place.

```python
import torch

values = torch.ones(3)
values.zero_()
print(values)
```

```text
tensor([0., 0., 0.])
```

- [`torch.Tensor.expand`](https://pytorch.org/docs/stable/generated/torch.Tensor.expand.html#torch.Tensor.expand) - Views a size-1 dimension as a larger one without copying data.

```python
import torch

column = torch.tensor([[1], [2]])
print(column.expand(2, 3))
```

```text
tensor([[1, 1, 1],
        [2, 2, 2]])
```

- [`torch.Tensor.diagonal`](https://pytorch.org/docs/stable/generated/torch.Tensor.diagonal.html#torch.Tensor.diagonal) - Returns a view of the diagonal elements of a matrix.

```python
import torch

matrix = torch.arange(9).reshape(3, 3)
print(matrix.diagonal())
```

```text
tensor([0, 4, 8])
```

- [`torch.Tensor.squeeze`](https://pytorch.org/docs/stable/generated/torch.Tensor.squeeze.html#torch.Tensor.squeeze) - Returns a tensor with size-1 dimensions removed (all of them, or one at a given position).

```python
import torch

print(torch.ones(2, 1).squeeze(1).shape)
```

```text
torch.Size([2])
```

- [`torch.Tensor.requires_grad`](https://pytorch.org/docs/stable/generated/torch.Tensor.requires_grad.html#torch.Tensor.requires_grad) - Whether autograd records operations on this tensor so gradients can flow back to it.

```python
import torch

x = torch.tensor([1.0, 2.0], requires_grad=True)
print(x.requires_grad)
```

```text
True
```

- [`torch.Tensor.requires_grad_`](https://pytorch.org/docs/stable/generated/torch.Tensor.requires_grad_.html#torch.Tensor.requires_grad_) - Sets in place whether autograd should record operations on this tensor, and returns the tensor.

```python
import torch

x = torch.zeros(3)
x.requires_grad_(True)
print(x.requires_grad)
```

```text
True
```

- [`torch.nn.Module.train`](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.train) - Puts the module and its submodules in training mode and returns the module itself.

```python
import torch

layer = torch.nn.Linear(2, 2)
layer.eval()
print(layer.train() is layer, layer.training)
```

```text
True True
```

- [`torch.nn.Module.eval`](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.eval) - Puts the module and its submodules in evaluation mode and returns the module itself.

```python
import torch

layer = torch.nn.Linear(2, 2)
print(layer.eval() is layer, layer.training)
```

```text
True False
```

- [`torch.nn.Module.training`](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module) - A boolean attribute that is `True` in training mode and `False` after `eval()`.

```python
import torch

layer = torch.nn.Linear(2, 2)
print(layer.training)
layer.eval()
print(layer.training)
```

```text
True
False
```

- [`torch.nn.Module.register_forward_hook`](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook) - Registers a callback `(module, inputs, output)` run after each forward pass; the returned handle's `remove()` unregisters it.

```python
import torch

layer = torch.nn.Linear(2, 3)
captured = []
handle = layer.register_forward_hook(
    lambda module, inputs, output: captured.append(output.shape)
)
layer(torch.ones(1, 2))
handle.remove()
layer(torch.ones(1, 2))
print(captured)
```

```text
[torch.Size([1, 3])]
```

- [`torch.nn.Module.requires_grad_`](https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.requires_grad_) - Sets `requires_grad` on every parameter of the module in place; pass `False` to freeze the whole subtree.

```python
import torch
from torch import nn

layer = nn.Linear(2, 1)
layer.requires_grad_(False)
print([parameter.requires_grad for parameter in layer.parameters()])
```

```text
[False, False]
```

- [`torch.nn.Conv2d.weight`](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html#torch.nn.Conv2d) - The layer's learnable kernels, of shape `(out_channels, in_channels, kernel_height, kernel_width)`.

```python
import torch

conv = torch.nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3)
print(conv.weight.shape)
```

```text
torch.Size([8, 3, 3, 3])
```

- [`torch.nn.Identity`](https://pytorch.org/docs/stable/generated/torch.nn.Identity.html#torch.nn.Identity) - A layer that returns its input unchanged; a stand-in where a layer is expected but no operation is wanted.

```python
import torch

tensor = torch.ones(2, 2)
print(torch.nn.Identity()(tensor) is tensor)
```

```text
True
```

- [`torch.nn.InstanceNorm2d`](https://pytorch.org/docs/stable/generated/torch.nn.InstanceNorm2d.html#torch.nn.InstanceNorm2d) - Normalizes each channel of each image to zero mean and unit variance; `affine=True` adds learnable per-channel scale and shift.

```python
import torch

norm = torch.nn.InstanceNorm2d(num_features=3, affine=True)
images = torch.arange(24.0).reshape(1, 3, 2, 4)
normalized = norm(images)
print(torch.allclose(normalized.mean(dim=(2, 3)), torch.zeros(1, 3), atol=1e-6))
print(norm.weight.shape)
```

```text
True
torch.Size([3])
```

- [`torch.nn.Upsample`](https://pytorch.org/docs/stable/generated/torch.nn.Upsample.html#torch.nn.Upsample) - Enlarges a `(N, C, H, W)` batch by a `scale_factor` or to a `size`, with the chosen interpolation `mode`.

```python
import torch

image = torch.arange(4.0).reshape(1, 1, 2, 2)
upsampled = torch.nn.Upsample(scale_factor=2, mode="nearest")(image)
print(upsampled.shape)
print(upsampled[0, 0])
```

```text
torch.Size([1, 1, 4, 4])
tensor([[0., 0., 1., 1.],
        [0., 0., 1., 1.],
        [2., 2., 3., 3.],
        [2., 2., 3., 3.]])
```

- [`torch.nn.ReLU`](https://pytorch.org/docs/stable/generated/torch.nn.ReLU.html#torch.nn.ReLU) - The rectified-linear activation: passes positives through unchanged and clamps negatives to zero.

```python
import torch
from torch import nn

print(nn.ReLU()(torch.tensor([-1.0, 0.0, 2.0])))
```

```text
tensor([0., 0., 2.])
```

- [`torch.optim.Adam`](https://pytorch.org/docs/stable/generated/torch.optim.Adam.html#torch.optim.Adam) - Adaptive-moment optimizer: scales each parameter's step by running averages of its gradient and squared gradient.

```python
import torch

target = torch.tensor([3.0])
parameter = torch.zeros(1, requires_grad=True)
optimizer = torch.optim.Adam([parameter], lr=0.1)
for _ in range(3):
    optimizer.zero_grad()
    loss = ((parameter - target) ** 2).sum()
    loss.backward()
    optimizer.step()
print(parameter)
```

```text
tensor([0.2996], requires_grad=True)
```

- [`torch.optim.SGD`](https://pytorch.org/docs/stable/generated/torch.optim.SGD.html#torch.optim.SGD) - Stochastic gradient descent: moves each parameter against its gradient by `lr` times the gradient.

```python
import torch

target = torch.tensor([3.0])
parameter = torch.zeros(1, requires_grad=True)
optimizer = torch.optim.SGD([parameter], lr=0.1)
for _ in range(3):
    optimizer.zero_grad()
    loss = ((parameter - target) ** 2).sum()
    loss.backward()
    optimizer.step()
print(parameter)
```

```text
tensor([1.4640], requires_grad=True)
```

- [`torch.optim.Optimizer`](https://pytorch.org/docs/stable/optim.html#torch.optim.Optimizer) - The abstract base class of every optimizer (`AdamW`, `SGD`, ...); useful as a type when a function accepts any optimizer.

```python
import torch
from torch import nn

layer = nn.Linear(2, 1)
optimizer = torch.optim.AdamW(layer.parameters())
print(isinstance(optimizer, torch.optim.Optimizer))
```

```text
True
```

### torchvision

- [`torchvision.models.vgg19`](https://pytorch.org/vision/stable/models/generated/torchvision.models.vgg19.html#torchvision.models.vgg19) - Builds the 19-layer VGG network; `weights=None` gives random initialization with no download. Its `features` attribute holds the convolutional stack.

```python
from torchvision.models import vgg19

model = vgg19(weights=None)
print(type(model).__name__)
print(len(model.features))
```

```text
VGG
37
```

- [`torchvision.models.VGG19_Weights`](https://pytorch.org/vision/stable/models/generated/torchvision.models.vgg19.html#torchvision.models.VGG19_Weights) - Enum of pretrained VGG-19 weight sets, each carrying its metadata; pass one to `vgg19(weights=...)` to download it.

```python
from torchvision.models import VGG19_Weights

weights = VGG19_Weights.IMAGENET1K_V1
print(weights, weights.meta["num_params"])
```

```text
VGG19_Weights.IMAGENET1K_V1 143667240
```

### PIL

- [`PIL.Image.Resampling.BICUBIC`](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Resampling.BICUBIC) - The bicubic resampling filter, a smooth interpolation over a 4x4 pixel neighbourhood.

```python
from PIL import Image

print(Image.Resampling.BICUBIC, int(Image.Resampling.BICUBIC))
```

```text
3 3
```

- [`PIL.Image.Image.resize`](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.resize) - Returns a copy resampled to the given `(width, height)` using the chosen filter.

```python
from PIL import Image

image = Image.new("RGB", (100, 50))
resized = image.resize((40, 20), Image.Resampling.BICUBIC)
print(image.size, resized.size)
```

```text
(100, 50) (40, 20)
```

- [`PIL.Image.Image.save`](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.save) - Writes the image to a file, choosing the format from the extension.

```python
import pathlib
import tempfile

from PIL import Image

with tempfile.TemporaryDirectory() as tmp:
    path = pathlib.Path(tmp) / "swatch.png"
    Image.new("RGB", (4, 2), color=(10, 20, 30)).save(path)
    print(Image.open(path).size, path.suffix)
```

```text
(4, 2) .png
```

### matplotlib

- [`matplotlib.pyplot.subplots`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots) - Creates a figure and a grid of axes in one call, returning the figure and an array of axes.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axes = plt.subplots(2, 3)
print(type(figure).__name__, axes.shape)
```

```text
Figure (2, 3)
```

- [`matplotlib.axes.Axes.set_title`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_title.html#matplotlib.axes.Axes.set_title) - Sets the text drawn above the axes. Without it the axes have no title.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axis = plt.subplots()
axis.plot([0, 1, 2], [3, 1, 2])
axis.set_title("conv1_1 (64, 128, 128)")
```

Without: ![before](assets/w11_cheatsheet_set_title_before.png)
With:    ![after](assets/w11_cheatsheet_set_title_after.png)

- [`matplotlib.figure.Figure.tight_layout`](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.tight_layout.html#matplotlib.figure.Figure.tight_layout) - Adjusts the subplot spacing so titles and labels fit inside the figure without overlapping.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

figure, axes = plt.subplots(1, 2, figsize=(5, 2.5))
for axis in axes:
    axis.plot([0, 1, 2], [3, 1, 2])
    axis.set_title("panel")
    axis.set_ylabel("value (arbitrary units)")
figure.tight_layout()
```

Without: ![before](assets/w11_cheatsheet_tight_layout_before.png)
With:    ![after](assets/w11_cheatsheet_tight_layout_after.png)

- [`matplotlib.pyplot.close`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.close.html#matplotlib.pyplot.close) - Closes a figure, or every open one with `"all"`, so figures made by repeated calls do not pile up in memory.

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.subplots()
plt.subplots()
print(len(plt.get_fignums()))
plt.close("all")
print(len(plt.get_fignums()))
```

```text
2
0
```

### unittest

Each entry shows the function under test in one block and, in a second block, a `unittest.TestCase` exercising it - following the course's Given-When-Then structure, `expected_*`/`actual_*` naming, and `test_when_..._then_...` test names. Run the tests with `pytest`.

- [`unittest.TestCase.assertEqual`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertEqual) - Fails the test unless the two arguments are equal (`==`).

```python
# halving.py
def halve(value: float) -> float:
    """Halve a number.

    :param float value: the number to halve
    :return float: half of the value
    """
    return value / 2
```

```python
# tests/test_halving.py
import unittest

from halving import halve


class TestHalve(unittest.TestCase):
    def test_when_the_value_is_ten_then_it_returns_five(self):
        # Given: an even value
        value = 10.0
        expected_half = 5.0

        # When: we halve it
        actual_half = halve(value)

        # Then: the result equals the expected half
        self.assertEqual(actual_half, expected_half)
```

- [`unittest.TestCase.assertIs`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertIs) - Fails the test unless the two arguments are the same object (`is`).

```python
# cache.py
_EMPTY: tuple = ()


def empty_result() -> tuple:
    """Return the shared empty-result singleton.

    :return tuple: the module-level empty tuple, reused on every call
    """
    return _EMPTY
```

```python
# tests/test_cache.py
import unittest

from cache import empty_result, _EMPTY


class TestEmptyResult(unittest.TestCase):
    def test_when_called_then_it_returns_the_shared_empty_singleton(self):
        # Given: the shared empty singleton
        expected_object = _EMPTY

        # When: we ask for an empty result
        actual_object = empty_result()

        # Then: it is that same object, not merely an equal one
        self.assertIs(actual_object, expected_object)
```

- [`unittest.TestCase.assertIsNotNone`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertIsNotNone) - Fails the test unless the given expression is not `None`.

```python
# registry.py
def find_user(users: dict[int, str], user_id: int) -> str | None:
    """Look up a user's name by id.

    :param dict[int, str] users: a mapping of user id to user name
    :param int user_id: the id to look up
    :return str | None: the matching name, or None if the id is absent
    """
    return users.get(user_id)
```

```python
# tests/test_registry.py
import unittest

from registry import find_user


class TestFindUser(unittest.TestCase):
    def test_when_the_id_is_present_then_the_name_is_returned(self):
        # Given: a registry containing the requested id
        users = {1: "Ada", 2: "Linus"}
        requested_id = 1

        # When: we look the id up
        actual_name = find_user(users, requested_id)

        # Then: a non-None name is returned
        self.assertIsNotNone(actual_name)
```

- [`unittest.TestCase.assertIsInstance`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertIsInstance) - Fails the test unless the object is an instance of the given class (or tuple of classes).

```python
# parsing.py
def parse_int(text: str) -> int:
    """Parse a string of digits into an integer.

    :param str text: the text to parse
    :return int: the integer value it denotes
    """
    return int(text)
```

```python
# tests/test_parsing.py
import unittest

from parsing import parse_int


class TestParseInt(unittest.TestCase):
    def test_when_the_text_is_numeric_then_it_returns_an_int(self):
        # Given: numeric text
        text = "42"
        expected_type = int

        # When: we parse it
        actual_value = parse_int(text)

        # Then: the result is an int
        self.assertIsInstance(actual_value, expected_type)
```

- [`unittest.TestCase.assertIsNone`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertIsNone) - Fails the test unless the value is `None`.

```python
# lookup.py
def find_index(items: list[str], target: str) -> int | None:
    """Find the position of a target in a list.

    :param list[str] items: the items to search
    :param str target: the item to look for
    :return int | None: the first position of the target, or None when it is absent
    """
    if target in items:
        return items.index(target)
    return None
```

```python
# tests/test_lookup.py
import unittest

from lookup import find_index


class TestFindIndex(unittest.TestCase):
    def test_when_the_target_is_absent_then_it_returns_none(self):
        # Given: a list that lacks the target
        items = ["red", "green"]
        target = "blue"

        # When: we look the target up
        actual_index = find_index(items, target)

        # Then: no position is returned
        self.assertIsNone(actual_index)
```

- [`unittest.TestCase.assertRaises`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertRaises) - Fails the test unless the code in its `with` block raises the given exception.

```python
# parsing.py
def parse_positive(text: str) -> int:
    """Parse text as a strictly positive integer.

    :param str text: the text to parse
    :return int: the parsed value
    :raises ValueError: if the text is not an integer or is not positive
    """
    value = int(text)
    if value <= 0:
        raise ValueError(f"expected a positive integer, got {value}")
    return value
```

```python
# tests/test_parsing.py
import unittest

from parsing import parse_positive


class TestParsePositive(unittest.TestCase):
    def test_when_the_value_is_not_positive_then_it_raises_value_error(self):
        # Given: text holding a negative integer
        text = "-3"

        # When / Then: parsing it raises ValueError
        with self.assertRaises(ValueError):
            parse_positive(text)
```

- [`unittest.TestCase.assertAlmostEqual`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertAlmostEqual) - Fails the test unless the two numbers agree after rounding their difference to `places` decimal places (7 by default); the right check for floats.

```python
# ratio.py
def ratio(numerator: float, denominator: float) -> float:
    """Divide two numbers.

    :param float numerator: the dividend
    :param float denominator: the divisor, which must not be zero
    :return float: the quotient
    """
    if denominator == 0:
        raise ValueError("denominator must not be zero")
    return numerator / denominator
```

```python
# tests/test_ratio.py
import unittest

from ratio import ratio


class TestRatio(unittest.TestCase):
    def test_when_the_division_is_inexact_then_it_matches_within_seven_places(self):
        # Given: one third, which a float cannot hold exactly
        expected_ratio = 0.3333333

        # When: we divide 1 by 3
        actual_ratio = ratio(1.0, 3.0)

        # Then: the two agree to seven decimal places
        self.assertAlmostEqual(actual_ratio, expected_ratio, places=7)
```

- [`unittest.TestCase.assertIn`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertIn) - Fails the test unless the member is present in the container.

```python
# layers.py
def style_layer_names() -> tuple[str, ...]:
    """Return the names of the five style layers.

    :return tuple[str, ...]: the layer names, shallowest first
    """
    return ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
```

```python
# tests/test_layers.py
import unittest

from layers import style_layer_names


class TestStyleLayerNames(unittest.TestCase):
    def test_when_listing_the_style_layers_then_conv5_1_is_one_of_them(self):
        # Given: the layer we expect to find
        expected_member = "conv5_1"

        # When: we list the style layers
        actual_container = style_layer_names()

        # Then: the member is in the container
        self.assertIn(expected_member, actual_container)
```

- [`unittest.TestCase.assertRaisesRegex`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.assertRaisesRegex) - Like `assertRaises`, and also fails unless the exception's message matches the regular expression.

```python
# ratio.py
def ratio(numerator: float, denominator: float) -> float:
    """Divide two numbers.

    :param float numerator: the dividend
    :param float denominator: the divisor, which must not be zero
    :return float: the quotient
    """
    if denominator == 0:
        raise ValueError("denominator must not be zero")
    return numerator / denominator
```

```python
# tests/test_ratio.py
import unittest

from ratio import ratio


class TestRatio(unittest.TestCase):
    def test_when_the_denominator_is_zero_then_the_error_names_the_denominator(self):
        # Given: a zero denominator
        denominator = 0.0

        # When / Then: the ValueError message matches the pattern
        with self.assertRaisesRegex(ValueError, "denominator"):
            ratio(1.0, denominator)
```

- [`unittest.TestCase.setUp`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.setUp) - Runs before every test method of the class, so each test starts from a fresh object instead of sharing state with the others.

```python
# cart.py
class Cart:
    """A shopping cart holding item prices."""

    def __init__(self) -> None:
        self.prices: list[float] = []

    def add(self, price: float) -> None:
        """Add one item.

        :param float price: the item's price
        """
        self.prices.append(price)

    def total(self) -> float:
        """Sum the prices of all items.

        :return float: the total price
        """
        return sum(self.prices)
```

```python
# tests/test_cart.py
import unittest

from cart import Cart


class TestCartTotal(unittest.TestCase):
    def setUp(self):
        # Runs before every test: each test gets its own fresh cart
        self.cart = Cart()
        self.cart.add(2.5)

    def test_when_an_item_is_added_then_the_total_includes_it(self):
        # Given: the cart from setUp
        expected_total = 6.0

        # When: we add one more item
        self.cart.add(3.5)
        actual_total = self.cart.total()

        # Then: the total covers both
        self.assertEqual(actual_total, expected_total)

    def test_when_nothing_is_added_then_the_total_is_the_setup_item(self):
        # Given: the cart from setUp, which is not changed by the test above
        expected_total = 2.5

        # When: we read the total
        actual_total = self.cart.total()

        # Then: only the setUp item is counted
        self.assertEqual(actual_total, expected_total)
```

- [`unittest.TestCase.addCleanup`](https://docs.python.org/3/library/unittest.html#unittest.TestCase.addCleanup) - Registers a function to run when the test ends, even if it fails, so a resource the test created is always released.

```python
# scratch.py
import os


def write_report(directory: str, text: str) -> str:
    """Write a text file into a directory.

    :param str directory: the target directory, which must exist
    :param str text: the file's content
    :return str: the path of the written file
    """
    path = os.path.join(directory, "report.txt")
    with open(path, "w") as handle:
        handle.write(text)
    return path
```

```python
# tests/test_scratch.py
import shutil
import tempfile
import unittest

from scratch import write_report


class TestWriteReport(unittest.TestCase):
    def test_when_a_report_is_written_then_the_file_holds_the_text(self):
        # Given: a scratch directory that is removed when the test ends
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory)
        expected_text = "all good"

        # When: we write the report and read it back
        path = write_report(directory, expected_text)
        with open(path) as handle:
            actual_text = handle.read()

        # Then: the file holds the text
        self.assertEqual(actual_text, expected_text)
```

### unittest.mock

Same two-block format as above: the function under test, then a `unittest.TestCase` that uses the mock helper. Run the tests with `pytest`.

- [`unittest.mock.Mock.assert_called_once_with`](https://docs.python.org/3/library/unittest.mock.html#unittest.mock.Mock.assert_called_once_with) - Fails the test unless the mock was called exactly once, with exactly the given arguments.

```python
# alerts.py
from collections.abc import Callable


def alert_if_hot(temperature: float, notify: Callable[[str], None]) -> None:
    """Send a notification when the temperature is above 30 degrees.

    :param float temperature: the measured temperature
    :param Callable notify: called with the message to send
    """
    if temperature > 30.0:
        notify(f"too hot: {temperature}")
```

```python
# tests/test_alerts.py
import unittest
from unittest.mock import Mock

from alerts import alert_if_hot


class TestAlertIfHot(unittest.TestCase):
    def test_when_it_is_hot_then_it_notifies_once_with_the_reading(self):
        # Given: a hot reading and a mock notifier
        temperature = 40.0
        notify = Mock()

        # When: we check the temperature
        alert_if_hot(temperature, notify)

        # Then: the notifier was called once with the reading
        notify.assert_called_once_with("too hot: 40.0")
```

- [`unittest.mock.Mock.assert_not_called`](https://docs.python.org/3/library/unittest.mock.html#unittest.mock.Mock.assert_not_called) - Fails the test if the mock was called at all.

```python
# alerts.py
from collections.abc import Callable


def alert_if_hot(temperature: float, notify: Callable[[str], None]) -> None:
    """Send a notification when the temperature is above 30 degrees.

    :param float temperature: the measured temperature
    :param Callable notify: called with the message to send
    """
    if temperature > 30.0:
        notify(f"too hot: {temperature}")
```

```python
# tests/test_alerts.py
import unittest
from unittest.mock import Mock

from alerts import alert_if_hot


class TestAlertIfHot(unittest.TestCase):
    def test_when_it_is_mild_then_it_does_not_notify(self):
        # Given: a mild reading and a mock notifier
        temperature = 20.0
        notify = Mock()

        # When: we check the temperature
        alert_if_hot(temperature, notify)

        # Then: the notifier was never called
        notify.assert_not_called()
```

- [`unittest.mock.patch`](https://docs.python.org/3/library/unittest.mock.html#unittest.mock.patch) - Temporarily replaces a named object with a mock inside a `with` block, restoring it on exit.

```python
# clock.py
import time


def timestamp_label() -> str:
    """Label the current time in whole seconds since the epoch.

    :return str: the label, formatted as `t=<seconds>`
    """
    return f"t={time.time():.0f}"
```

```python
# tests/test_clock.py
import unittest
from unittest.mock import patch

from clock import timestamp_label


class TestTimestampLabel(unittest.TestCase):
    def test_when_the_clock_is_fixed_then_the_label_shows_that_time(self):
        # Given: a clock frozen at a known instant
        expected_label = "t=1700000000"

        # When: we build the label
        with patch("clock.time.time", return_value=1700000000.0):
            actual_label = timestamp_label()

        # Then: the label shows the frozen instant
        self.assertEqual(actual_label, expected_label)
```

- [`unittest.mock.patch.object`](https://docs.python.org/3/library/unittest.mock.html#unittest.mock.patch.object) - Replaces one attribute of an object for the length of a `with` block and restores it afterwards.

```python
# clock.py
import time


def stamp(label: str) -> str:
    """Prefix a label with the current time in whole seconds.

    :param str label: the text to stamp
    :return str: the label, prefixed with the seconds since the epoch
    """
    return f"{int(time.time())}: {label}"
```

```python
# tests/test_clock.py
import unittest
from unittest import mock

import clock
from clock import stamp


class TestStamp(unittest.TestCase):
    def test_when_the_clock_reads_100_then_the_stamp_starts_with_100(self):
        # Given: the clock module's time function replaced for this test only
        expected_stamp = "100: start"

        # When: we stamp a label
        with mock.patch.object(clock.time, "time", return_value=100.9):
            actual_stamp = stamp("start")

        # Then: the stamp uses the patched reading
        self.assertEqual(actual_stamp, expected_stamp)
```
