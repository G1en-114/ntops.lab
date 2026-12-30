import ninetoothed.language as ntl

from ._batched_matmul import accumulate, launch, make_kernel


def application(a, b, out):
    acc = accumulate(a, b, out)
    out = (ntl.where(acc > 0.0, acc, 0.01 * acc)).to(out.dtype)


kernel = make_kernel(application, "ntops_lab_bmm_leaky_relu")


def run(*inputs):
    return launch(kernel, *inputs)
