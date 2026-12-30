import ninetoothed.language as ntl

from ._batched_matmul import accumulate, launch, make_kernel


def application(a, b, out):
    acc = accumulate(a, b, out)
    out = (ntl.minimum(acc, 0.0) - ntl.log(1.0 + ntl.exp(-ntl.abs(acc)))).to(out.dtype)


kernel = make_kernel(application, "ntops_lab_bmm_logsigmoid")


def run(*inputs):
    return launch(kernel, *inputs)
