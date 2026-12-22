# Uniform weight averaging of ACT checkpoints from the same training run (same seed / data).
import sys, shutil, os, torch
from safetensors.torch import load_file, save_file
out, srcs = sys.argv[1], sys.argv[2:]
sds = [load_file(os.path.join(s, "model.safetensors")) for s in srcs]
keys = list(sds[0].keys()); assert all(set(sd) == set(keys) for sd in sds)
avg, nf = {}, 0
for k in keys:
    t = sds[0][k]
    if t.is_floating_point():
        avg[k] = (sum(sd[k].double() for sd in sds) / len(sds)).to(t.dtype).contiguous()
    else:
        avg[k] = sds[-1][k].clone(); nf += 1
        assert all(torch.equal(sd[k], sds[-1][k]) for sd in sds), k
os.makedirs(out, exist_ok=True)
for f in os.listdir(srcs[-1]):
    if f != "model.safetensors": shutil.copy2(os.path.join(srcs[-1], f), os.path.join(out, f))
save_file(avg, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
# sanity: processor stats identical across sources
for f in os.listdir(srcs[-1]):
    if f.endswith("processor.safetensors"):
        a = [load_file(os.path.join(s, f)) for s in srcs]
        print(f, "identical:", all(all(torch.equal(x[k], a[0][k]) for k in a[0]) for x in a))
d = max((avg[k].double() - sds[-1][k].double()).abs().max().item() for k in keys if sds[0][k].is_floating_point())
print(f"keys {len(keys)}, non-float kept {nf}, max |avg-last| {d:.3e}")
