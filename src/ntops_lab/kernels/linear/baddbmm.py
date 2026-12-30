from ._batched_matmul import accumulate, launch, make_kernel


def application(c, a, b, out):
    acc = accumulate(a, b, out)
    out = (c + acc).to(out.dtype)


kernel = make_kernel(application, "ntops_lab_baddbmm", addend=True)


def run(*inputs):
    c, a, b = inputs
    return launch(kernel, a, b, addend=c)
