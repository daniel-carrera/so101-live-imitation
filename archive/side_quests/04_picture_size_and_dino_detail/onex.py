import sys,glob,numpy as np,torch
sys.path.insert(0,'.')
from live_imitation.model import FrozenDINOv2Small,LivePolicy,CURVE_DIM
from live_imitation.buffer import extract_human_chunks
S='./results/sessions/20261217_221423/'
np.set_printoptions(precision=2,suppress=True,linewidth=200)
dev=torch.device('cpu'); enc=FrozenDINOv2Small(img_size=140).eval(); pol=LivePolicy().eval()
ck=torch.load(S+'policy.pt',map_location='cpu',weights_only=False); print(pol.load_state_dict(ck['model_state_dict'],strict=False))
z=np.load(glob.glob(S+'ep_0005_y*.npz')[0]); idx,q,ch,ms=extract_human_chunks(z['states'],z['actions'],z['human'])
T=388; k=int(np.flatnonzero(idx==T)[0]); print('tick',T,'mask',ms[k]); print('chunk deg (slots x joints)\n',ch[k]); print('measured joints',q[k])
P=enc.encode_views(torch.from_numpy(z['images'][T]))[None]; Q=torch.from_numpy(q[k])[None]; C=torch.from_numpy(ch[k])[None]; M=torch.from_numpy(ms[k])[None]
with torch.no_grad():
    coef,cm=pol.fit_curve(C.float(),M.float()); a=((coef-pol.c_mean)/pol.c_std).reshape(1,18)
    print('curve numbers deg (start,speed,bend x joints)\n',coef[0].numpy()); print('scaled 18:',a[0].numpy())
    zz=pol.spatial_head(P.float()); qq=(Q.float()-pol.q_mean)/pol.q_std; obs=torch.cat((zz,qq),1); print('scaled joints',qq[0].numpy(),'summary first 5',zz[0,:5].numpy())
    torch.manual_seed(7); eps=torch.randn_like(a)
    for lv in (2,5,8):
        sa,so=float(pol.sqrt_alpha[lv]),float(pol.sqrt_one_minus_alpha[lv]); noisy=sa*a+so*eps
        pe=pol.denoiser(obs,noisy,torch.tensor([[float(lv)]]))
        print(f'--- level {lv}: keep {sa:.3f} noise {so:.3f}'); print(' eps     ',eps[0].numpy()); print(' noisy   ',noisy[0].numpy()); print(' pred eps',pe[0].numpy()); print(' loss',float(((eps-pe)**2).mean()),' elbow(start,speed,bend) eps',eps[0,[2,8,14]].numpy(),'pred',pe[0,[2,8,14]].numpy(),'noisy',noisy[0,[2,8,14]].numpy())
    # inference trace, candidate 0
    torch.manual_seed(3); noise=torch.randn(11,8,CURVE_DIM); o8=obs.expand(8,-1); x=noise[0]
    for i,(signal,scale,prev,direction,sigma) in enumerate(pol.coefficients):
        e=pol.denoiser(o8,x,pol.times[i]); clean=((x-scale*e)/signal).clamp(-8,8)
        cd=(clean.view(8,3,6)*pol.c_std+pol.c_mean)[0,:,2].numpy()
        print(f'pass {i+1} level {9-i}: in elbow scaled {x[0,[2,8,14]].numpy()} -> estimate scaled {clean[0,[2,8,14]].numpy()} = deg start/speed/bend {cd}')
        if sigma: e=(x-signal*clean)/scale; x=prev*clean+direction*e+sigma*noise[i+1]
    out=pol.decode_curve(clean.view(8,3,6)*pol.c_std+pol.c_mean); print('plan elbow slots, cand 0:',out[0,:,2].numpy(),' demo:',ch[k][:,2]); print('all joints cand 0\n',out[0].numpy())
