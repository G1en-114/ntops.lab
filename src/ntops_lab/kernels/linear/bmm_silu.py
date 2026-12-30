import ninetoothed.language as ntl

from ._batched_matmul import accumulate, launch, make_kernel


def application(a, b, out):
    acc = accumulate(a, b, out)
    out = (acc * (1.0 / (1.0 + ntl.exp(-acc)))).to(out.dtype)


kernel = make_kernel(application, "ntops_lab_bmm_silu")


def run(*inputs):
    return launch(kernel, *inputs)
