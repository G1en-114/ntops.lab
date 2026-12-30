import ninetoothed.language as ntl

from ._batched_matmul import accumulate, launch, make_kernel


def application(a, b, out):
    acc = accumulate(a, b, out)
    value = acc.to(out.dtype).to(ntl.float32)
    out = (ntl.where(value > 0.5, value, ntl.where(value < -0.5, value, 0.0))).to(
        out.dtype
    )


kernel = make_kernel(application, "ntops_lab_bmm_hardshrink")


def run(*inputs):
    return launch(kernel, *inputs)
