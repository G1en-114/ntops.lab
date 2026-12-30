import ninetoothed.language as ntl

from ._batched_matmul import accumulate, launch, make_kernel


def application(a, b, out):
    acc = accumulate(a, b, out)
    out = (ntl.where(acc > 0.0, acc, ntl.exp(acc) - 1.0)).to(out.dtype)


kernel = make_kernel(application, "ntops_lab_bmm_elu")


def run(*inputs):
    return launch(kernel, *inputs)
