"""Experimental batched GPU strip fitting. CPU LSD and compact strip indexing
remain, but robust consensus, depth fitting and raster accumulation are batched.
Bound temporary storage by strip chunks; never allocate line x whole-image grids.
"""
import time
import numpy as np
import torch
from .ipd_packed_proposals import strip_indices
from .ipd_width_coherence import detect_lines
from .ipd_accel import torch_propagate,torch_limit


def quantile(x,m,q=.5):
    """Masked linear percentile, matching numpy's default, zero for empty rows."""
    n=m.sum(-1); p=(n-1).clamp_min(0)*q
    a=torch.where(m,x,torch.inf).sort(dim=-1).values
    i=p.floor().long();j=p.ceil().long()
    lo=a.gather(-1,i[...,None]).squeeze(-1); hi=a.gather(-1,j[...,None]).squeeze(-1)
    v=lo+(hi-lo)*(p-i)
    return torch.where(n>0,v,0.)

def extent(x,m):
    a=torch.where(m,x,torch.inf).amin(-1);b=torch.where(m,x,-torch.inf).amax(-1)
    return torch.where(m.any(-1),b-a,0.)

def chunks(plans,limit=140000):
    batch=[];maxlen=0
    for p in plans:
        n=len(p[0]);newmax=max(maxlen,n)
        if batch and (newmax*(len(batch)+1)>limit or len(batch)>=16):
            yield batch;batch=[];maxlen=0
        batch.append(p);maxlen=max(maxlen,n)
    if batch:yield batch

def pack(plans,device):
    n=max(len(p[0]) for p in plans);b=len(plans)
    idx=np.zeros((b,n),np.int64);t=np.zeros((b,n),np.float32);normal=t.copy();mask=np.zeros((b,n),bool);lens=[]
    for j,(i,x,y,l) in enumerate(plans):
        k=len(i);idx[j,:k]=i;t[j,:k]=x;normal[j,:k]=y;mask[j,:k]=True;lens.append(l)
    return tuple(torch.as_tensor(x,device=device) for x in (idx,t,normal,mask,np.asarray(lens,np.float32)[:,None]))

def line_plans(lines,h,w):
    lengths=np.linalg.norm(lines[:,2:]-lines[:,:2],axis=1)
    for j in np.argsort(-lengths)[:256]:
        length=float(lengths[j]);radius=4.5
        if length<max(16.,min(w,h)*.045):break
        x0,y0,x1,y1=map(float,lines[j]);ux=(x1-x0)/length;uy=(y1-y0)/length
        a=max(0,int(np.floor(min(x0,x1)-radius-1)));b=min(w,int(np.ceil(max(x0,x1)+radius+1))+1)
        c=max(0,int(np.floor(min(y0,y1)-radius-1)));d=min(h,int(np.ceil(max(y0,y1)+radius+1))+1)
        if b<=a or d<=c:continue
        yy,xx=strip_indices(a,b,c,d,x0,y0,ux,uy,radius+1)
        if len(xx):yield (yy*w+xx,(xx-x0)*ux+(yy-y0)*uy,-(xx-x0)*uy+(yy-y0)*ux,length)

def depth_gate(z,zvalid,t,active,length,normal):
    # Preserve robust along-line depth gradient: median per longitudinal bin,
    # then median pairwise slope. Bins 0..8 cover the finite line.
    mask=active&zvalid;n=mask.sum(-1);zm=quantile(z,mask);spread=quantile(z,mask,.75)-quantile(z,mask,.25)
    bins=torch.floor(t/torch.maximum(length/8,torch.full_like(length,8.)))
    ts=[];zs=[];oks=[]
    for k in range(9):
        mk=mask&(bins==k);ts.append(quantile(t,mk));zs.append(quantile(z,mk));oks.append(mk.sum(-1)>=3)
    ts=torch.stack(ts,-1);zs=torch.stack(zs,-1);ok=torch.stack(oks,-1)
    dt=ts[:,None,:]-ts[:,:,None];dz=zs[:,None,:]-zs[:,:,None]
    pair=ok[:,:,None]&ok[:,None,:]&(dt>4)
    slopes=dz/torch.where(pair,dt,1.)
    slope=quantile(slopes.flatten(1),pair.flatten(1));offset=quantile(z-slope[:,None]*t,mask)
    err=(z-(offset[:,None]+slope[:,None]*t)).abs();tol=(2.5+quantile(err,mask)).clamp(2.5,5.)
    linear=ok.sum(-1)>=2
    err=torch.where(linear[:,None],err,(z-zm[:,None]).abs());tol=torch.where(linear,tol,(2.5+spread).clamp(2.5,5.))
    return (n[:,None]<8)|(~zvalid)|(err<=tol[:,None])|(normal.abs()<=1.)

def redistribute_tensor(field,known,gray,depth,depth_valid,sx,sy,lines=None,acceleration=None,device=None):
    start=time.perf_counter();device=device or acceleration.device
    def ten(x):return torch.as_tensor(np.ascontiguousarray(x),device=device)
    f=ten(field).float();kn=ten(known).bool();z=ten(depth).float();dv=ten(depth_valid).bool()&torch.isfinite(z);g=ten(gray).float();h,w=f.shape
    active=kn&(f.abs()>.12)
    if not bool(active.any()):return field.copy(),dict(seconds=0.,lines_detected=0,lines_accepted=0,extended_fraction=0.,changed_fraction=0.,mean_abs_ratio=1.,max_added_px=0.,max_added_neighbor_delta_px=0.)
    p,_=torch_propagate(f,kn&dv,dv,z,g);base=torch.where((~kn)&dv&(p.abs()>.05),p,f)
    if lines is None:lines=detect_lines(gray)
    acc=torch.zeros(h*w,device=device);weight=torch.zeros_like(acc);sq=torch.zeros_like(acc);accepted=torch.zeros((),device=device,dtype=torch.int64)
    flat=[v.flatten() for v in (f,kn,active,z,dv)]
    for group in chunks(line_plans(lines,h,w)):
        idx,t,n,m,l=pack(group,device);loc,k,a,ld,lv=[v[idx] for v in flat]
        corridor=m&(t>=0)&(t<=l)&(n.abs()<=4.5);core=corridor&(n.abs()<=2.5);act=a&core
        count=act.sum(-1);nk=(k&core).sum(-1);span=extent(t,act);med=quantile(loc,act);sign=med.sign();mad=quantile((loc-med[:,None]).abs(),act)
        ok=(count>=torch.maximum(torch.full_like(count,8),(l[:,0]*.14).floor().long()))&(count/nk.clamp_min(1)>=.14)&(span>=torch.maximum(torch.full_like(span,6.),.12*l[:,0]))&(med.abs()>=.15)&(((loc*sign[:,None]>0)&act).sum(-1)/count.clamp_min(1)>=.88)&(mad<=torch.maximum(torch.full_like(mad,.45),.45*med.abs()))
        ok &= (k&core&(loc*sign[:,None]<-.20)).sum(-1)<=torch.maximum(torch.full_like(med,3.),.10*nk)
        target=med.clamp(-6,6);gate=depth_gate(ld,lv,t,act,l,n)
        contrary=k&((loc*sign[:,None]<-.20)|(((loc-target[:,None]).abs()>torch.maximum(torch.full_like(target,1.5),target.abs()*.8)[:,None])&(loc.abs()>.25)))
        taper=((4.5-n.abs())/3.1).clamp(0,1)*(torch.minimum(t,l-t)/5).clamp(0,1)
        conf=(count/(l[:,0]*.30).clamp_min(1)).clamp_max(1)*(span/(l[:,0]*.22).clamp_min(1)).clamp_max(1)
        ww=taper*conf[:,None]*corridor*gate*(~contrary)*ok[:,None];use=(ww>.1).any(-1);ww=ww*use[:,None];accepted+=use.sum()
        # Compact segmented accumulation, fixed ordering for repeated runs.
        ids=idx[m];v=ww[m];a0=target[:,None].expand_as(ww)[m]
        vals=torch.stack((v*a0,v,v*a0*a0),-1)
        order=ids.argsort(stable=True);ids=ids[order];vals=vals[order]
        unique,counts=torch.unique_consecutive(ids,return_counts=True)
        sums=torch.segment_reduce(vals,'sum',lengths=counts)
        acc[unique]+=sums[:,0];weight[unique]+=sums[:,1];sq[unique]+=sums[:,2]
    acc=acc.reshape(h,w);weight=weight.reshape(h,w);sq=sq.reshape(h,w)
    mean=acc/weight.clamp_min(1e-6);var=(sq/weight.clamp_min(1e-6)-mean.square()).clamp_min(0)
    blend=weight.clamp(0,1)*(1-var/.8).clamp(0,1);proposed=base+(mean-base)*blend
    extra=torch_limit((proposed-f).clamp(-6,6),.65,sx,sy);out=(f+extra).clamp(-6,6);dif=(out-f).abs()
    neighbor=torch.maximum(extra.diff(dim=0).abs().max()/sy,extra.diff(dim=1).abs().max()/sx)
    stats=torch.stack([accepted.float(),((~kn)&(out.abs()>.12)).float().mean(),(dif>.05).float().mean(),out.abs().sum()/f.abs().sum().clamp_min(1e-6),dif.max(),neighbor]).cpu().tolist();out=out.cpu().numpy()
    return out,dict(seconds=time.perf_counter()-start,lines_detected=len(lines),lines_accepted=int(stats[0]),extended_fraction=stats[1],changed_fraction=stats[2],mean_abs_ratio=stats[3],max_added_px=stats[4],max_added_neighbor_delta_px=stats[5])


def sample_points(img,x,y):
    # OpenCV linear interpolation table quantization, zero padding.
    h,w=img.shape[:2];x=torch.round(x*32)/32;y=torch.round(y*32)/32
    ix=x.floor().long();iy=y.floor().long();fx=x-ix;fy=y-iy
    out=0.
    for ox,oy,wt in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)):
        xx=ix+ox;yy=iy+oy;ok=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)
        out=out+img[yy.clamp(0,h-1),xx.clamp(0,w-1)]*(wt*ok)[...,None]
    return out


def width_tensor(total,raw,known,gray,depth,depth_valid,lines,sx,sy,batched=False,device='cuda'):
    from .ipd_packed_proposals import paired_edges_packed
    start=time.perf_counter();h,w=raw.shape;pairs=paired_edges_packed(gray,lines)
    def ten(x):return torch.as_tensor(np.ascontiguousarray(x),device=device)
    f=ten(raw).float();kn=ten(known).bool();z=ten(depth).float();dv=ten(depth_valid).bool();tot=ten(total).float()
    acc=torch.zeros((h*w,2),device=device);sq=torch.zeros_like(acc);weight=torch.zeros(h*w,device=device)
    accepted=torch.zeros((),device=device);span_total=torch.zeros_like(accepted);span_n=torch.zeros_like(accepted)
    plans=[];params=[]
    for p,u,n,lo,hi,dlo,dhi in pairs:
        pts=np.array([p+u*lo,p+u*hi,p+u*lo+n*dlo,p+u*hi+n*dhi]);margin=10
        a=max(0,int(np.floor(pts[:,0].min()-margin)));b=min(w,int(np.ceil(pts[:,0].max()+margin))+1)
        c=max(0,int(np.floor(pts[:,1].min()-margin)));d=min(h,int(np.ceil(pts[:,1].max()+margin))+1)
        if b<=a or d<=c:continue
        yy,xx=strip_indices(a,b,c,d,float(p[0]),float(p[1]),float(u[0]),float(u[1]),max(abs(dlo),abs(dhi))+16)
        if not len(xx):continue
        plans.append((yy*w+xx,(xx-p[0])*u[0]+(yy-p[1])*u[1],(xx-p[0])*n[0]+(yy-p[1])*n[1],hi-lo));params.append([lo,hi,dlo,dhi,*u,*n])
    cursor=0
    for group in chunks(plans):
        idx,t,v,m,l=pack(group,device);par=ten(np.array(params[cursor:cursor+len(group)],np.float32));cursor+=len(group)
        lo,hi,dlo,dhi,ux,uy,nx,ny=[a[:,None] for a in par.unbind(-1)]
        edge=dlo+(dhi-dlo)*((t-lo)/l).clamp(0,1);low=torch.minimum(torch.zeros_like(edge),edge);high=torch.maximum(torch.zeros_like(edge),edge)
        inside=m&(t>=lo)&(t<=hi)&(v>=low-1)&(v<=high+1)
        ff=f.flatten()[idx];kk=kn.flatten()[idx];zz=z.flatten()[idx];vv=dv.flatten()[idx];act=inside&kk&(ff.abs()>.12)
        count=act.sum(-1);med=quantile(ff,act);sign=med.sign();mad=quantile((ff-med[:,None]).abs(),act)
        ok=(count>=torch.maximum(torch.full_like(med,10.),l[:,0]*.18))&(med.abs()>=.15)&(((ff*sign[:,None]>0)&act).sum(-1)/count.clamp_min(1)>=.9)&(mad<=torch.maximum(torch.full_like(med,.45),.45*med.abs()))&(extent(t,act)>=torch.maximum(torch.full_like(med,6.),.15*l[:,0]))
        ok &= (inside&kk&(ff*sign[:,None]<-.2)).sum(-1)<=torch.maximum(torch.full_like(med,3.),.07*count)
        vals=sample_points(tot,(idx%w).float()+med[:,None]/sx,(idx//w).float());use=act&(vals[...,0]*sign[:,None]>.12)&((vals[...,0]-med[:,None]).abs()<=torch.maximum(torch.full_like(med,2.5),med.abs())[:,None])
        ok &= use.sum(-1)>=torch.maximum(torch.full_like(med,6.),.25*count)
        target=torch.stack([quantile(vals[...,i],use) for i in range(2)],-1);ok &= target[:,0].abs()>=.15
        target=torch.maximum(torch.minimum(target,ten(np.array([8.,.75],np.float32))),ten(np.array([-8.,-.75],np.float32)))
        dx=target[:,0,None]/sx;dy=target[:,1,None]/sy;ot=t-dx*ux-dy*uy;ov=v-dx*nx-dy*ny
        oe=dlo+(dhi-dlo)*((ot-lo)/l).clamp(0,1);dist=torch.maximum(torch.minimum(torch.zeros_like(oe),oe)-ov,ov-torch.maximum(torch.zeros_like(oe),oe))
        taper=((4-dist)/2.5).clamp(0,1)*(torch.minimum(ot-lo,hi-ot)/5).clamp(0,1)
        zm=act&vv;z0=quantile(zz,zm);tol=(3+quantile((zz-z0[:,None]).abs(),zm)).clamp(3,6)
        gate=(zm.sum(-1)[:,None]<8)|(dist<=1.5)|(~vv)|((zz-z0[:,None]).abs()<=tol[:,None])
        ww=taper*gate*(~(kk&(ff*sign[:,None]<-.2)))*m*ok[:,None];use=(ww>.5).any(-1);ww=ww*use[:,None];accepted+=use.sum()
        core=ww>.98;good=core.sum(-1)>4;local=tot[...,0].flatten()[idx];span_total+=((quantile(local,core,.95)-quantile(local,core,.05))*good).sum();span_n+=good.sum()
        ids=idx[m];v0=ww[m];tv=target[:,None,:].expand(-1,ww.shape[1],-1)[m]
        values=torch.cat((v0[:,None]*tv,v0[:,None]*tv.square(),v0[:,None]),-1);order=ids.argsort(stable=True);ids=ids[order];values=values[order]
        unique,counts=torch.unique_consecutive(ids,return_counts=True);sums=torch.segment_reduce(values,'sum',lengths=counts)
        acc[unique]+=sums[:,:2];sq[unique]+=sums[:,2:4];weight[unique]+=sums[:,4]
    target=acc/weight[:,None].clamp_min(1e-6);var=(sq/weight[:,None].clamp_min(1e-6)-target.square()).clamp_min(0)
    blend=weight.clamp(0,1)*(1-var[:,0]/.8).clamp(0,1)*(1-var[:,1]/.12).clamp(0,1)
    stats=torch.stack([accepted,(blend>.5).float().mean(),span_total/span_n.clamp_min(1)]).cpu().tolist()
    return target.reshape(h,w,2).cpu().numpy(),blend.reshape(h,w).cpu().numpy(),dict(seconds=time.perf_counter()-start,pairs_detected=len(pairs),pairs_accepted=int(stats[0]),paired_fraction=stats[1],mean_proposed_core_horizontal_span_px=stats[2])
