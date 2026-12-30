import ninetoothed.language as ntl

from ._batched_matmul import accumulate, launch, make_kernel


def application(a, b, out):
    acc = accumulate(a, b, out)
    out = (ntl.where(acc > 0.5, acc - 0.5, ntl.where(acc < -0.5, acc + 0.5, 0.0))).to(
        out.dtype
    )


kernel = make_kernel(application, "ntops_lab_bmm_softshrink")


def run(*inputs):
    return launch(kernel, *inputs)
