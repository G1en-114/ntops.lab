from ._batched_matmul import accumulate, launch, make_kernel


def application(a, b, out):
    acc = accumulate(a, b, out)
    out = (0.0 - acc).to(out.dtype)


kernel = make_kernel(application, "ntops_lab_bmm_neg")


def run(*inputs):
    return launch(kernel, *inputs)
