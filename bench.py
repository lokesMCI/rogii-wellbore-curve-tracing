import torch,time,sys
from v2net import CurveFormer, objective
m=CurveFormer(sys.argv[1] if len(sys.argv)>1 else "convnext_tiny.in12k_ft_in1k").cuda()
print(sum(p.numel() for p in m.parameters())/1e6,'M')
opt=torch.optim.AdamW(m.parameters(),1e-4); sc=torch.amp.GradScaler('cuda')
for (H,W,B) in [(864,896,2),(864,1280,2)]:
    x=torch.rand(B,3,H,W).cuda()
    t=[torch.rand(6,H,W).cuda()>.995 for _ in range(B)]; v=[torch.ones(H,W,dtype=torch.bool).cuda() for _ in range(B)]
    torch.cuda.reset_peak_memory_stats()
    for i in range(6):
        if i==1: torch.cuda.synchronize(); s=time.time()
        with torch.autocast('cuda'):
            out,px,ink=m(x,torch.stack(v))
        loss=objective(out,px,ink,t,v)
        opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update()
    torch.cuda.synchronize(); print(H,W,B,(time.time()-s)/5,'s/step',torch.cuda.max_memory_allocated()/2**30,'GB',loss.item(),flush=True)
