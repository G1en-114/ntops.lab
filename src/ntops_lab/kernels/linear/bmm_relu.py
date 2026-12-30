import ninetoothed.language as ntl

from ._batched_matmul import accumulate, launch, make_kernel


def application(a, b, out):
    acc = accumulate(a, b, out)
    out = (ntl.maximum(acc, 0.0)).to(out.dtype)


kernel = make_kernel(application, "ntops_lab_bmm_relu")


def run(*inputs):
    return launch(kernel, *inputs)
