import torch, importlib.util, glob, time
def t(f, n=50):
    for _ in range(5): f()
    torch.cuda.synchronize(); s=torch.cuda.Event(True); e=torch.cuda.Event(True); s.record()
    for _ in range(n): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e)/n
for p in (25, 26):
    spec=importlib.util.spec_from_file_location("m", glob.glob(f"KernelBench/level2/{p}_*.py")[0]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    torch.manual_seed(0); model=m.Model(*m.get_init_inputs()).cuda(); x=[a.cuda() for a in m.get_inputs()]
    conv = model.conv if hasattr(model,"conv") else model.conv_transpose
    with torch.no_grad():
        print(p, "full eager %.2f" % t(lambda: model(*x)), "conv only %.2f" % t(lambda: conv(x[0])))
        torch.backends.cudnn.benchmark=True
        print(p, "conv cudnn.benchmark %.2f" % t(lambda: conv(x[0])))
        mf = torch.channels_last if x[0].dim()==4 else torch.channels_last_3d
        cl = conv.to(memory_format=mf); xc = x[0].to(memory_format=mf)
        print(p, "conv channels_last + benchmark %.2f" % t(lambda: cl(xc)))
        torch.backends.cudnn.benchmark=False
        print(p, "conv channels_last %.2f" % t(lambda: cl(xc)))
