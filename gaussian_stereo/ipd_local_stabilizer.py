"""Experimental static-region 2-D residual correction after disparity smoothing.

Current-to-previous eye motion is compared with source motion at a matched
center-view location. No pixel blending; bounded, confidence-gated remapping.
"""
import cv2
import numpy as np
from .ipd_stabilizer import DisparityStabilizer, sample


class LocalResidualStabilizer(DisparityStabilizer):
    def __init__(self, w, h, guard=False, strength=.8, analysis_width=1440):
        aw = min(w, analysis_width)
        super().__init__(w, h, (aw, max(32, round(h*aw/w))), guard=guard)
        if not 0 < strength <= .95 or (strength > .8 and not guard):
            raise ValueError("Residual strength must be in (0, .8], or up to .95 with guard")
        self.strength = strength
        self.sy = h/self.ah
        self.prev_eyes = None
        self.prev_fields = None
        self.prev_safe = None
        edge = np.minimum(np.minimum(self.full_x,self.w-1-self.full_x),np.minimum(self.full_y,self.h-1-self.full_y))
        self.local_fade = np.clip(edge/8.,0.,1.)

    def apply(self, source, center_rgb, sbs, prepared=None, shared_motion=None, shared_stereo=None):
        src,center,prepared_eyes=prepared if prepared is not None else (self.gray(source),self.gray(center_rgb[:, :self.w]),None)
        images = [sbs[:, :self.w], sbs[:, self.w:]]
        eyes = prepared_eyes if prepared_eyes is not None else [self.gray(im) for im in images]
        self.eye_fields=[]
        if getattr(self,"capture_redistribution",False):
            self.redistribution_fields=[];self.redistribution_temporal=[]
        reset = self.prev_source is None or float(cv2.absdiff(src, self.prev_source).mean()) > 45.
        fields, masks, outputs, diagnostics = [], [], [], []
        if not reset:
            sf, _, sv = shared_motion if shared_motion is not None else self.correspondence(src, self.prev_source)
            # Restrict to source-stationary regions; limit parallax/camera-motion risk.
            static = sv & (np.linalg.norm(sf, axis=2) < .35*self.aw/960.)
        skip_empty_static=bool(not reset and getattr(self,"skip_empty_static",False) and not static.any())
        for i, (eye, image) in enumerate(zip(eyes, images)):
            field = np.zeros((self.ah,self.aw,2),np.float32)
            safe = np.zeros((self.ah,self.aw),bool)
            surface_stats = None
            if not reset and not skip_empty_static:
                # Independent monocular correspondence: no requirement that the
                # same thin feature be successfully matched in the other eye.
                if shared_stereo is None:
                    ec, _, ev = self.correspondence(eye, center, horizontal=True)
                else:
                    ec,ev=shared_stereo[i]
                cx, cy = self.x+ec[...,0], self.y+ec[...,1]
                ef, _, tv = self.correspondence(eye, self.prev_eyes[i])
                px, py = self.x+ef[...,0], self.y+ef[...,1]
                source_motion = sample(sf,cx,cy)
                residual = ef-source_motion
                texture = cv2.boxFilter(cv2.Sobel(eye,cv2.CV_32F,1,0,ksize=3)**2 +
                    cv2.Sobel(eye,cv2.CV_32F,0,1,ksize=3)**2,-1,(5,5))
                domain = ev & tv & (sample(static.astype(np.float32),cx,cy)>.95)
                safe = domain & (texture>64.)
                # Do not transport history across invalid or newly visible pixels.
                hist = sample(self.prev_fields[i],px,py)
                hist *= (sample(self.prev_safe[i].astype(np.float32),px,py)>.95)[...,None]
                scale = np.array([self.scale,self.sy],np.float32)
                innovation = (residual+hist)*scale
                admissible = (np.linalg.norm(residual*scale,axis=2)<4.) & (np.linalg.norm(innovation,axis=2)<6.)
                safe &= admissible
                # Subpixel vertical corrections are more conservative to limit
                # new vertical binocular disparity.
                cap = np.array([2., .75], np.float32)*min(1.,self.strength/.8)
                delta = np.clip(self.strength*innovation,-cap,cap).astype(np.float32)/scale
                field = np.where(safe[...,None],delta,0.).astype(np.float32)
                # No cross-boundary Gaussian blur. A tiny confidence taper limits
                # sharp remap discontinuities without spreading to invalid pixels.
                taper = cv2.blur(safe.astype(np.float32),(3,3))
                if getattr(self,"surface",False):
                    from .ipd_surface import propagate
                    domain &= admissible
                    field,surface_stats = (self.accel.propagate if self.accel is not None else propagate)(field*scale,safe,domain,ec[...,0]*self.scale,eye)
                    field /= scale
                    # Keep history support tied to actual admissible matches.
                else:
                    field *= taper[...,None]
                if self.guard:
                    from .ipd_deformation_guard import limit_component, RESIDUAL_SLOPE
                    for k, unit in enumerate((self.scale,self.sy)):
                        field[...,k] = (self.accel.limit if self.accel is not None else limit_component)(field[...,k]*unit, RESIDUAL_SLOPE, self.scale,self.sy)/unit
            if getattr(self,'low_grid',False):
                from .ipd_deformation_guard import RESIDUAL_SLOPE
                scale=np.array([self.scale,self.sy],np.float32)
                if getattr(self,"defer_warp",False):
                    applied,info=self.accel.guard_low(field*scale,RESIDUAL_SLOPE,self.w,self.h,8.)
                    self.eye_fields.append(applied);out=image
                else:out,applied,info=self.accel.warp_low(image,field*scale,RESIDUAL_SLOPE,self.full_x,self.full_y,8.)
                fields.append(applied/scale);masks.append(safe);outputs.append(out)
                mag=np.linalg.norm(applied,axis=-1);active=mag>.05
                diagnostics.append(dict(valid_fraction=float(safe.mean()),corrected_fraction=float(active.mean()),correction_p95_px=float(np.percentile(mag[active],95)) if active.any() else 0.,vertical_p95_px=float(np.percentile(np.abs(applied[...,1][active]),95)) if active.any() else 0.,deformation_guard=info,measurement_grid='analysis'))
                if surface_stats is not None:diagnostics[-1]['surface']=surface_stats
                continue
            if getattr(self,'capture_redistribution',False):
                self.redistribution_fields.append(field*np.array([self.scale,self.sy],np.float32))
                self.redistribution_temporal.append((None,None) if reset or skip_empty_static else (ef,tv))
            if getattr(self,'capture_only',False):
                # Same unguarded history/field as original; composed warp is the sole output.
                scale=np.array([self.scale,self.sy],np.float32)
                mag=np.linalg.norm(field*scale,axis=2);active=mag>.05
                diagnostics.append(dict(valid_fraction=float(safe.mean()),corrected_fraction=float(active.mean()),correction_p95_px=float(np.percentile(mag[active],95)) if active.any() else 0.,vertical_p95_px=float(np.percentile(np.abs(field[...,1][active]*self.sy),95)) if active.any() else 0.,measurement_grid='analysis'))
                fields.append(field);masks.append(safe);outputs.append(image)
                continue
            dx = cv2.resize(field[...,0],(self.w,self.h))*self.scale
            dy = cv2.resize(field[...,1],(self.w,self.h))*self.sy
            fade = self.local_fade
            guard_stats = None
            if self.guard:
                dx,dy = dx*fade,dy*fade
                from .ipd_deformation_guard import limit_component, field_stats, RESIDUAL_SLOPE
                before = np.stack((dx,dy),axis=2)
                if self.accel is not None:
                    out,dx,dy=self.accel.warp(image,dx,dy,RESIDUAL_SLOPE,self.full_x,self.full_y)
                else:
                    dx,dy = limit_component(dx,RESIDUAL_SLOPE),limit_component(dy,RESIDUAL_SLOPE)
                guard_stats = field_stats(before,np.stack((dx,dy),axis=2))
                # Transport the actual applied field (downsampled) rather than
                # accumulating the rejected motion in the next frame.
                field = np.stack((cv2.resize(dx,(self.aw,self.ah),interpolation=cv2.INTER_AREA)/self.scale,
                                  cv2.resize(dy,(self.aw,self.ah),interpolation=cv2.INTER_AREA)/self.sy),axis=2)
                if self.accel is None:
                    out = cv2.remap(image,self.full_x-dx,self.full_y-dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) if np.any(dx) or np.any(dy) else image
            else:
                out = cv2.remap(image,self.full_x-dx*fade,self.full_y-dy*fade,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) if np.any(field) else image
            outputs.append(out); fields.append(field); masks.append(safe)
            mag = np.hypot(dx,dy)
            diagnostics.append(dict(valid_fraction=float(safe.mean()),corrected_fraction=float((mag>.05).mean()),
                correction_p95_px=float(np.percentile(mag[mag>.05],95)) if np.any(mag>.05) else 0.,
                vertical_p95_px=float(np.percentile(np.abs(dy[mag>.05]),95)) if np.any(mag>.05) else 0.))
            if self.guard: diagnostics[-1]["deformation_guard"] = guard_stats
            if surface_stats is not None: diagnostics[-1]["surface"] = surface_stats
        self.prev_source,self.prev_eyes,self.prev_fields,self.prev_safe=src,eyes,fields,masks
        return (sbs if getattr(self,"defer_warp",False) else np.concatenate(outputs,axis=1)),dict(reset=bool(reset),left=diagnostics[0],right=diagnostics[1],empty_static_bypass=skip_empty_static)
