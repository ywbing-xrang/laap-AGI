"""
LAAP numpy compatibility shim.
Provides minimal numpy-like functionality when numpy is not installed.
"""
import math
import random as _py_random
import sys

class ndarray:
    """Minimal numpy.ndarray replacement using Python lists."""
    def __init__(self, data, dtype=None):
        if isinstance(data, ndarray):
            self._data = list(data._data)
        elif isinstance(data, (list, tuple)):
            self._data = [float(x) if isinstance(x, (int, float)) else x for x in data]
        else:
            self._data = [float(data)]
        self.shape = (len(self._data),)
        self.size = len(self._data)
        self.dtype = float

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        if isinstance(idx, tuple) and len(idx) == 2 and len(self.shape) == 2:
            i, j = idx
            cols = self.shape[1]
            return self._data[i * cols + j]
        return self._data[idx]

    def __setitem__(self, idx, val):
        if isinstance(idx, tuple) and len(idx) == 2 and len(self.shape) == 2:
            i, j = idx
            cols = self.shape[1]
            self._data[i * cols + j] = float(val)
            return
        self._data[idx] = float(val)

    def __iter__(self):
        return iter(self._data)

    def __repr__(self):
        return f"array({self._data})"

    def __add__(self, other):
        if isinstance(other, (int, float)):
            return ndarray([x + other for x in self._data])
        return ndarray([a + b for a, b in zip(self._data, other._data)])

    def __sub__(self, other):
        if isinstance(other, (int, float)):
            return ndarray([x - other for x in self._data])
        return ndarray([a - b for a, b in zip(self._data, other._data)])

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return ndarray([x * other for x in self._data])
        return ndarray([a * b for a, b in zip(self._data, other._data)])

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            return ndarray([x / other for x in self._data])
        return ndarray([a / b for a, b in zip(self._data, other._data)])

    def __neg__(self):
        return ndarray([-x for x in self._data])

    def __abs__(self):
        return ndarray([math.fabs(x) for x in self._data])

    def __eq__(self, other):
        if isinstance(other, (int, float)):
            return all(x == other for x in self._data)
        return all(a == b for a, b in zip(self._data, other._data))

    def __ge__(self, other):
        if isinstance(other, (int, float)):
            return ndarray([1.0 if x >= other else 0.0 for x in self._data])
        return ndarray([1.0 if a >= b else 0.0 for a, b in zip(self._data, other._data)])

    def __gt__(self, other):
        if isinstance(other, (int, float)):
            return ndarray([1.0 if x > other else 0.0 for x in self._data])
        return ndarray([1.0 if a > b else 0.0 for a, b in zip(self._data, other._data)])

    def __lt__(self, other):
        if isinstance(other, (int, float)):
            return ndarray([1.0 if x < other else 0.0 for x in self._data])
        return ndarray([1.0 if a < b else 0.0 for a, b in zip(self._data, other._data)])

    def __le__(self, other):
        if isinstance(other, (int, float)):
            return ndarray([1.0 if x <= other else 0.0 for x in self._data])
        return ndarray([1.0 if a <= b else 0.0 for a, b in zip(self._data, other._data)])

    def __bool__(self):
        return len(self._data) > 0

    def sum(self):
        return sum(self._data)

    def mean(self):
        return sum(self._data) / len(self._data) if self._data else 0.0

    def std(self):
        if len(self._data) < 2:
            return 0.0
        m = self.mean()
        return math.sqrt(sum((x - m) ** 2 for x in self._data) / (len(self._data) - 1))

    def max(self):
        return max(self._data) if self._data else 0.0

    def min(self):
        return min(self._data) if self._data else 0.0

    def argmax(self):
        if not self._data:
            return 0
        return self._data.index(max(self._data))

    def argmin(self):
        if not self._data:
            return 0
        return self._data.index(min(self._data))

    def dot(self, other):
        if isinstance(other, ndarray):
            return sum(a * b for a, b in zip(self._data, other._data))
        return self * other

    def tolist(self):
        return list(self._data)

    def copy(self):
        return ndarray(list(self._data))

    def reshape(self, *shape):
        result = ndarray(self._data)
        if shape and shape[0] != -1:
            result.shape = shape
        return result

    def flatten(self):
        return ndarray(self._data)

    def __matmul__(self, other):
        return self.dot(other)


def array(data, dtype=None):
    """numpy.array replacement."""
    if isinstance(data, ndarray):
        return ndarray(data._data)
    if isinstance(data, (list, tuple)):
        # Handle nested lists (2D)
        if data and isinstance(data[0], (list, tuple)):
            flat = []
            for row in data:
                flat.extend(row)
            result = ndarray(flat)
            result.shape = (len(data), len(data[0]) if data else 0)
            return result
        return ndarray(data)
    return ndarray([data])


def zeros(shape, dtype=None):
    """numpy.zeros replacement."""
    if isinstance(shape, (list, tuple)):
        n = shape[0] if shape else 1
        for s in shape[1:]:
            n *= s
        result = ndarray([0.0] * n)
        result.shape = tuple(shape)
        return result
    else:
        n = shape
    return ndarray([0.0] * n)


def zeros_like(arr, dtype=None):
    """numpy.zeros_like replacement."""
    if isinstance(arr, ndarray):
        result = ndarray([0.0] * len(arr._data))
        result.shape = arr.shape
        return result
    return ndarray([0.0] * len(list(arr)))


def ones(shape, dtype=None):
    """numpy.ones replacement."""
    if isinstance(shape, (list, tuple)):
        n = shape[0] if shape else 1
        for s in shape[1:]:
            n *= s
        result = ndarray([1.0] * n)
        result.shape = tuple(shape)
        return result
    else:
        n = shape
    return ndarray([1.0] * n)


def random_uniform(low=0.0, high=1.0, size=None):
    """numpy.random.uniform replacement."""
    if size is None:
        return _py_random.uniform(low, high)
    if isinstance(size, int):
        return ndarray([_py_random.uniform(low, high) for _ in range(size)])
    n = 1
    for s in size:
        n *= s
    return ndarray([_py_random.uniform(low, high) for _ in range(n)])


def random_randn(*args):
    """numpy.random.randn replacement (Box-Muller)."""
    if not args:
        u1 = _py_random.random()
        u2 = _py_random.random()
        return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
    n = 1
    for a in args:
        n *= a
    result = []
    for _ in range(n):
        u1 = _py_random.random()
        u2 = _py_random.random()
        result.append(math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2))
    return ndarray(result)


def random_rand(*args):
    """numpy.random.rand replacement."""
    if not args:
        return _py_random.random()
    n = 1
    for a in args:
        n *= a
    return ndarray([_py_random.random() for _ in range(n)])


def random_choice(a, size=None, replace=True, p=None):
    """numpy.random.choice replacement."""
    if size is None:
        return _py_random.choice(a)
    return [_py_random.choice(a) for _ in range(size)]


def sqrt(x):
    """numpy.sqrt replacement."""
    if isinstance(x, ndarray):
        return ndarray([math.sqrt(v) for v in x._data])
    return math.sqrt(x)


def exp(x):
    """numpy.exp replacement."""
    if isinstance(x, ndarray):
        return ndarray([math.exp(v) for v in x._data])
    return math.exp(x)


def log(x):
    """numpy.log replacement."""
    if isinstance(x, ndarray):
        return ndarray([math.log(v) for v in x._data])
    return math.log(x)


def abs(x):
    """numpy.abs replacement."""
    if isinstance(x, ndarray):
        return ndarray([math.fabs(v) for v in x._data])
    return math.fabs(x)


def dot(a, b):
    """numpy.dot replacement."""
    if isinstance(a, ndarray) and isinstance(b, ndarray):
        return a.dot(b)
    return sum(x * y for x, y in zip(a, b))


def argsort(arr):
    """numpy.argsort replacement."""
    if isinstance(arr, ndarray):
        lst = arr._data
    else:
        lst = list(arr)
    return sorted(range(len(lst)), key=lambda i: lst[i])


def argmax(arr):
    """numpy.argmax replacement."""
    if isinstance(arr, ndarray):
        return arr.argmax()
    lst = list(arr)
    return lst.index(max(lst))


def argmin(arr):
    """numpy.argmin replacement."""
    if isinstance(arr, ndarray):
        return arr.argmin()
    lst = list(arr)
    return lst.index(min(lst))


def concatenate(arrays, axis=0):
    """numpy.concatenate replacement."""
    result = []
    for arr in arrays:
        if isinstance(arr, ndarray):
            result.extend(arr._data)
        else:
            result.extend(arr)
    return ndarray(result)


def roll(arr, shift, axis=None):
    """numpy.roll replacement."""
    if isinstance(arr, ndarray):
        data = arr._data
    else:
        data = list(arr)
    n = len(data)
    if n == 0:
        return arr
    shift = shift % n
    result = data[-shift:] + data[:-shift]
    if isinstance(arr, ndarray):
        r = ndarray(result)
        r.shape = arr.shape
        return r
    return result


def isnan(x):
    """numpy.isnan replacement."""
    if isinstance(x, ndarray):
        return ndarray([math.isnan(v) for v in x._data])
    return math.isnan(x) if isinstance(x, float) else False


def corrcoef(x, y=None):
    """numpy.corrcoef replacement (simplified)."""
    if y is None:
        if isinstance(x, ndarray):
            data = x._data
        else:
            data = list(x)
        n = len(data)
        if n < 2:
            return ndarray([[1.0]])
        m = sum(data) / n
        s = math.sqrt(sum((v - m) ** 2 for v in data) / (n - 1))
        if s == 0:
            return ndarray([[1.0]])
        return ndarray([[1.0]])
    if isinstance(x, ndarray):
        xdata = x._data
    else:
        xdata = list(x)
    if isinstance(y, ndarray):
        ydata = y._data
    else:
        ydata = list(y)
    n = len(xdata)
    if n < 2:
        return ndarray([[1.0]])
    mx = sum(xdata) / n
    my = sum(ydata) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in xdata) / (n - 1))
    sy = math.sqrt(sum((b - my) ** 2 for b in ydata) / (n - 1))
    if sx == 0 or sy == 0:
        return ndarray([[0.0, 0.0], [0.0, 1.0]])
    cov = sum((a - mx) * (b - my) for a, b in zip(xdata, ydata)) / (n - 1)
    r = cov / (sx * sy)
    return ndarray([[1.0, r], [r, 1.0]])


def linspace(start, stop, num=50):
    """numpy.linspace replacement."""
    step = (stop - start) / (num - 1) if num > 1 else 0
    return ndarray([start + i * step for i in range(num)])


def mean(arr):
    """numpy.mean replacement."""
    if isinstance(arr, ndarray):
        return arr.mean()
    return sum(arr) / len(arr) if arr else 0


def std(arr):
    """numpy.std replacement."""
    if isinstance(arr, ndarray):
        return arr.std()
    m = mean(arr)
    return math.sqrt(sum((x - m) ** 2 for x in arr) / len(arr))


def clip(arr, a_min, a_max):
    """numpy.clip replacement."""
    if isinstance(arr, ndarray):
        return ndarray([max(a_min, min(a_max, x)) for x in arr._data])
    if isinstance(arr, (int, float)):
        return max(a_min, min(a_max, arr))
    return [max(a_min, min(a_max, x)) for x in arr]


def tanh(x):
    """numpy.tanh replacement."""
    if isinstance(x, ndarray):
        return ndarray([math.tanh(v) for v in x._data])
    return math.tanh(x)


def sigmoid(x):
    """Sigmoid activation."""
    return 1.0 / (1.0 + math.exp(-x))


# Make this module importable as numpy
float32 = float
float64 = float
int32 = int
int64 = int
uint8 = int


class _DefaultRNG:
    """Minimal numpy.random.Generator replacement."""
    def __init__(self, seed=None):
        if seed is not None:
            _py_random.seed(seed)

    def normal(self, loc=0.0, scale=1.0, size=None):
        if size is None:
            u1 = _py_random.random()
            u2 = _py_random.random()
            return loc + scale * math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
        if isinstance(size, int):
            n = size
        else:
            n = 1
            for s in size:
                n *= s
        result = []
        for _ in range(n):
            u1 = _py_random.random()
            u2 = _py_random.random()
            result.append(loc + scale * math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2))
        if isinstance(size, int):
            return ndarray(result)
        arr = ndarray(result)
        arr.shape = tuple(size) if isinstance(size, (list, tuple)) else (size,)
        return arr

    def uniform(self, low=0.0, high=1.0, size=None):
        return random_uniform(low, high, size)

    def standard_normal(self, size=None):
        return self.normal(loc=0.0, scale=1.0, size=size)


class random_module:
    uniform = staticmethod(random_uniform)
    randn = staticmethod(random_randn)
    rand = staticmethod(random_rand)
    choice = staticmethod(random_choice)

    @staticmethod
    def random(size=None):
        if size is None:
            return _py_random.random()
        return random_rand(size) if isinstance(size, int) else random_rand(*size)

    @staticmethod
    def default_rng(seed=None):
        return _DefaultRNG(seed)


random = random_module()

# Common constants
pi = math.pi
e = math.e
inf = float('inf')
nan = float('nan')
newaxis = None


class _fft_module:
    """Minimal numpy.fft replacement."""
    @staticmethod
    def rfft(x):
        if isinstance(x, ndarray):
            return ndarray(x._data[:len(x._data)//2 + 1])
        return list(x[:len(x)//2 + 1])

    @staticmethod
    def irfft(x):
        if isinstance(x, ndarray):
            n = (len(x._data) - 1) * 2
            return ndarray([0.0] * n)
        n = (len(x) - 1) * 2
        return [0.0] * n

    @staticmethod
    def rfftfreq(n, d=1.0):
        if n == 0:
            return ndarray([])
        result = []
        for i in range(n // 2 + 1):
            result.append(i / (n * d))
        return ndarray(result)


fft = _fft_module()
