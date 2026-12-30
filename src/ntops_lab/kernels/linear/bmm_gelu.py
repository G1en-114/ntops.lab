import ninetoothed.language as ntl

from ._batched_matmul import accumulate, launch, make_kernel


def application(a, b, out):
    acc = accumulate(a, b, out)
    out = (0.5 * acc * (1.0 + ntl.erf(acc * 0.7071067811865476))).to(out.dtype)


kernel = make_kernel(application, "ntops_lab_bmm_gelu")


def run(*inputs):
    return launch(kernel, *inputs)
