import sys; sys.path.insert(0,'.')
import numpy as np, torch, time
from live_imitation.robot import ChunkExecutor
ex=ChunkExecutor(); q=np.zeros(6,np.float32); ex.reset(q)
lab=None
for t in range(100,110):
    if ex.steps_remaining()==0: sent='hold'
    else:
        ex.next_target(); k=4-ex.steps_remaining(); sent=f'slot {k} of snapshot@{lab}, trained for tick {lab+k}'
    note=''
    if ex.steps_remaining()==1: note='request_pause'
    elif ex.steps_remaining()==0: ex.select_and_load(np.zeros((8,5,6),np.float32),anchor=q); lab=t; note='query'
    print(t,sent,note)
# does the trainer stay paused if takeover lands right after request_pause?
from live_imitation.runtime import CooperativeMPSTrainer
from live_imitation.buffer import CachedPatchBuffer
class Enc: grid_size=10
buf=CachedPatchBuffer(capacity=64,grid_size=10,device=torch.device('cpu'))
tr=CooperativeMPSTrainer(Enc(),buf,torch.device('cpu'),batch_size=4)
n=16
buf.patches[:n]=torch.randn(n,2,384,10,10).half(); buf.states[:n]=torch.randn(n,6); buf.chunks[:n]=torch.randn(n,5,6); buf.masks[:n]=1
buf.size=n; tr.stats_locked=True
tr.start(); time.sleep(1.5); a=tr.grad_steps
tr.request_pause(); time.sleep(.3); b=tr.grad_steps
time.sleep(2); c=tr.grad_steps
time.sleep(1); d=tr.grad_steps
tr.stop(); print('steps running',a,'just after pause',b,'2 s later, no query',c,'1 s more, still no resume',d,'err',tr.error)
