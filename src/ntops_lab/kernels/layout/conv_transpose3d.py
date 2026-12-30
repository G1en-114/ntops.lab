from .conv3d import _conv3d


def run(*inputs):
    return _conv3d(*inputs, transposed=True)
