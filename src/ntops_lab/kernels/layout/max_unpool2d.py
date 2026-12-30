from ._max_unpool import unpool


def run(*inputs, kernel_size=2, stride=2, padding=0, output_size=None):
    x, indices = inputs
    return unpool(x, indices, 2, kernel_size, stride, padding, output_size)
