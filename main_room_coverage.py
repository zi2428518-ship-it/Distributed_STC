from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
import csv
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import BoundaryNorm


# -----------------------------------------------------------------------------
# 1. Physical and room parameters
# -----------------------------------------------------------------------------
C0 = 299_792_458.0
F0_HZ = 10.0e9
FM_HZ = 2.0e6

N_SLOTS = 8
SLOT_RATE_HZ = N_SLOTS * FM_HZ
SLOT_DURATION_S = 1.0 / SLOT_RATE_HZ

LAMBDA0_M = C0 / F0_HZ
K0 = 2.0 * np.pi / LAMBDA0_M

# -----------------------------------------------------------------
# Candidate: Mi-Wave 267X/SMAF (Omni Directional)
# -----------------------------------------------------------------

TX_ANTENNA_MODEL = "Mi-Wave 267X/SMAF (candidate)"
TX_ANTENNA_TYPE = "Omnidirectional microwave antenna"

PT_DBM = 0.0                  # Provisional; actual RF source power unknown
PT_W = 1e-3 * 10.0**(PT_DBM / 10.0)

GTX_DBI = 3.0                 # Candidate nominal gain
HPBW_H_DEG = 360.0            # Omnidirectional azimuth
HPBW_V_DEG = 45.0             # Candidate elevation beamwidth

USE_TX_HORN_PATTERN = False   # Use scalar-gain approximation
TX_PATTERN_VERIFIED = True

# Receiver noise and bandwidth
NOISE_FIGURE_DB = 6.0
BW_COMM_HZ = 20.0e6
BW_SENSE_HZ = 100.0e3

# -----------------------------------------------------------------
# Room dimensions
# -----------------------------------------------------------------

ROOM_X, ROOM_Y, ROOM_Z = 10.0, 6.0, 3.0

ROOM = np.array(
    [ROOM_X, ROOM_Y, ROOM_Z],
    dtype=float
)

# Transmitter at room centre
TX = np.array([5.0, 3.0, 2.0])

# Two receiving probes
RX1 = np.array([2.5, 3.0, 2.0])
RX2 = np.array([7.5, 3.0, 2.0])

RXS = np.array([RX1, RX2], dtype=float)

# -----------------------------------------------------------------
# Two RIS panels mounted at the centres of opposite walls
# -----------------------------------------------------------------

RIS_CENTERS = np.array([
    [5.0, 0.0, 2.0],
    [5.0, 6.0, 2.0]
], dtype=float)

RIS_SIDE = 16
N_RIS = 2

N_EACH_RIS = RIS_SIDE * RIS_SIDE
N_ELEMENTS = N_RIS * N_EACH_RIS

PITCH_M = 0.015
APERTURE_M = (RIS_SIDE - 1) * PITCH_M

# -----------------------------------------------------------------
# 2-bit RIS reflection characteristics
# State ordering: 00, 01, 10, 11
# -----------------------------------------------------------------

STATE_LOSSES_DB = np.array([
    0.43,
    1.28,
    1.39,
    1.55
])

PHASE_STATES_DEG = np.array([
    -42.0,
    -128.0,
    -214.0,
    -303.0
])

PHASE_STATES_RAD = np.deg2rad(PHASE_STATES_DEG)

REFLECTION_MAG_STATES = (
    10.0 ** (-STATE_LOSSES_DB / 20.0)
)

REFLECTION_STATES = (
    REFLECTION_MAG_STATES *
    np.exp(1j * PHASE_STATES_RAD)
)

# Simplified room-wall reflection coefficient
# Material reflection coefficients
WALL_GAMMA  = -0.55 + 0.0j
METAL_GAMMA = -0.85 + 0.0j
WOOD_GAMMA  = -0.40 + 0.0j

# -----------------------------------------------------------------
# Room image-coordinate calibration
# -----------------------------------------------------------------

PX0, PX1 = 148.0, 1132.0
PY0, PY1 = 690.0, 25.0

def image_xy_to_room(px: float, py: float) -> np.ndarray:

    x = (px - PX0) / (PX1 - PX0) * ROOM_X
    y = (PY0 - py) / (PY0 - PY1) * ROOM_Y

    return np.array([x, y], dtype=float)

OBJECTS_PIX = [
    ("Metal cupboard left",  (169, 220, 198, 300), 1.8288, 0.02),
    ("Metal cupboard north", (740, 26, 975, 58),   1.8288, 0.02),
    ("Metal cupboard east",  (1080, 320, 1110, 405), 1.8288, 0.02),

    ("Small table right",    (820, 180, 955, 250), 0.9144, 0.60),
    ("Conference table",     (690, 530, 930, 595), 0.9144, 0.60),
]

OBSTACLES = []

for _name, (x0, y0, x1, y1), _height, _transmission in OBJECTS_PIX:

    lo_xy = image_xy_to_room(x0, y1)
    hi_xy = image_xy_to_room(x1, y0)

    lo = np.array([
        min(lo_xy[0], hi_xy[0]),
        min(lo_xy[1], hi_xy[1]),
        0.0
    ])

    hi = np.array([
        max(lo_xy[0], hi_xy[0]),
        max(lo_xy[1], hi_xy[1]),
        _height
    ])

    # Metal cupboards touch their respective walls
    if _name == "Metal cupboard left":
        lo[0] = 0.0

    elif _name == "Metal cupboard north":
        hi[1] = ROOM_Y

    elif _name == "Metal cupboard east":
        hi[0] = ROOM_X

    OBSTACLES.append((
        _name,
        lo,
        hi,
        float(_transmission)
    ))

# -----------------------------------------------------------------
# RIS element coordinates: 16 x 16 per panel
# Vertical x-z plane, facing inward
# -----------------------------------------------------------------

_offsets = (
    np.arange(RIS_SIDE) - (RIS_SIDE - 1) / 2.0
) * PITCH_M

RIS_ELEMENTS = []
RIS_NORMALS = []
RIS_IDS = []

for panel_id, center in enumerate(RIS_CENTERS):

    for xx in _offsets:
        for zz in _offsets:

            RIS_ELEMENTS.append(
                center + np.array([xx, 0.0, zz])
            )

            RIS_NORMALS.append([
                0.0,
                1.0 if panel_id == 0 else -1.0,
                0.0
            ])

            RIS_IDS.append(panel_id)

ELEMENTS = np.asarray(RIS_ELEMENTS, dtype=float)
NORMALS = np.asarray(RIS_NORMALS, dtype=float)
RIS_IDS = np.asarray(RIS_IDS, dtype=int)

CROSS_PANEL_MASK = (
    RIS_IDS[:, None] != RIS_IDS[None, :]
)


# -----------------------------------------------------------------------------
# 2. Electromagnetic propagation surrogate and numerical experiments
# Requires the previously agreed Step 1 and original imports.
# -----------------------------------------------------------------------------
# Add METAL_GAMMA and WOOD_GAMMA alongside WALL_GAMMA in Step 1.
M = np.arange(-3, 4)
FREQUENCIES = F0_HZ + M * FM_HZ
WAVENUMBERS = 2*np.pi*FREQUENCIES/C0
CARRIER = int(np.where(M == 0)[0][0])
SIDE = [CARRIER-1, CARRIER+1]
SCALE = PITCH_M**2/LAMBDA0_M  # narrowband aperture scattering approximation
TX_FIELD_FACTOR = np.sqrt(30.0)


def segment_transmission_pairs(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    d = b-a
    tr = np.ones(d.shape[:-1])
    for _, lo, hi, trans in OBSTACLES:
        parallel = np.abs(d) < 1e-12
        safe = np.where(parallel, 1., d)
        u, v = (lo-a)/safe, (hi-a)/safe
        low = np.where(parallel, -np.inf, np.minimum(u,v))
        high = np.where(parallel, np.inf, np.maximum(u,v))
        outside = np.any(parallel & ((a<lo)|(a>hi)), axis=-1)
        hit = (np.maximum(low.max(-1), 1e-6) < np.minimum(high.min(-1), 1-1e-6)) & ~outside
        tr *= np.where(hit, trans, 1.)
    return tr


def segment_transmission(src, dst):
    return segment_transmission_pairs(np.asarray(src)[None,:,:], np.asarray(dst)[:,None,:])


def tx_gain_amplitude(direction):
    # Nominal 360-degree azimuth; analytic elevation power pattern, not measured.
    r = np.linalg.norm(direction, axis=-1)
    cos_el = np.linalg.norm(direction[..., :2], axis=-1)/np.maximum(r,1e-12)
    q = np.log(.5)/np.log(np.cos(np.deg2rad(HPBW_V_DEG/2)))
    return 10**(GTX_DBI/20)*np.clip(cos_el,0,1)**(q/2)


def _planes():
    walls = [(ax,float(w),np.zeros(3),ROOM,WALL_GAMMA,0) for ax in range(3) for w in (0.,ROOM[ax])]
    furniture = []
    for name,lo,hi,_ in OBSTACLES:
        gamma = METAL_GAMMA if 'Metal' in name else WOOD_GAMMA
        for ax in range(3):
            for sign,w in ((-1,lo[ax]),(1,hi[ax])):
                if 1e-8 < w < ROOM[ax]-1e-8:
                    furniture.append((ax,w,lo,hi,gamma,sign))
    return walls,furniture


def _image(a,p):
    im = a.copy(); im[...,p[0]] = 2*p[1]-im[...,p[0]]
    return im


def _intersection(a,b,p):
    ax,w,lo,hi,_,_ = p
    d = b-a; den = d[...,ax]
    t = np.divide(w-a[...,ax],den,out=np.zeros_like(den),where=np.abs(den)>1e-12)
    q = a+t[...,None]*d
    valid = (t>1e-7)&(t<1-1e-7)
    for j in range(3):
        if j!=ax: valid &= (q[...,j]>=lo[j]-1e-8)&(q[...,j]<=hi[j]+1e-8)
    return q,valid


def _exposed(q,p):
    ax,w,_,_,_,sign=p
    valid=np.ones(q.shape[:-1],bool)
    if sign==0:
        # Exclude wall points covered by furniture or the physical RIS footprint.
        for _,lo,hi,_ in OBSTACLES:
            valid &= ~np.all((q>=lo-1e-8)&(q<=hi+1e-8),axis=-1)
        if ax==1:
            for center in RIS_CENTERS:
                if abs(center[1]-w)<1e-8:
                    valid &= ~((abs(q[...,0]-center[0])<=RIS_SIDE*PITCH_M/2)&(abs(q[...,2]-center[2])<=RIS_SIDE*PITCH_M/2))
    return valid


def green(src,dst,ns=None,nd=None,tx=False,wall_order=2,orders=None):
    # Output [destination, source] at carrier by default; [harmonic,destination,source] if orders supplied.
    src,dst=np.asarray(src,float),np.asarray(dst,float)
    a,b=src[None,:,:],dst[:,None,:]
    ms=np.array([0]) if orders is None else np.asarray(orders,int)
    k=2*np.pi*(F0_HZ+ms*FM_HZ)/C0
    out=np.zeros((len(ms),len(dst),len(src)),complex)
    def add(ii,jj,points,gamma):
        if not len(ii): return
        first=points[1]-points[0]; last=points[-2]-points[-1]
        r=np.zeros(len(ii)); tr=np.ones(len(ii),complex)*gamma
        for x,y in zip(points[:-1],points[1:]):
            r+=np.linalg.norm(y-x,axis=-1); tr*=segment_transmission_pairs(x,y)
        amp=np.where(r>1e-6,tr/np.maximum(r,1e-9),0j)
        for direction,normals,idx in ((first,ns,jj),(last,nd,ii)):
            if normals is not None:
                cosine=np.sum(direction*normals[idx],axis=-1)/np.maximum(np.linalg.norm(direction,axis=-1),1e-12)
                amp*=np.sqrt(np.clip(cosine,0,1))
        if tx: amp*=TX_FIELD_FACTOR*tx_gain_amplitude(first)
        out[:,ii,jj]+=amp[None,:]*np.exp(-1j*k[:,None]*r[None,:])
    ii,jj=np.indices((len(dst),len(src))).reshape(2,-1)
    add(ii,jj,[src[jj],dst[ii]],1.)
    walls,furniture=_planes()
    if wall_order>=1:
        for p in walls+furniture:
            q,v=_intersection(_image(a,p),b,p)
            if p[-1]:
                ax,w=p[:2]; s=p[-1]; v&=(s*(a[...,ax]-w)>1e-7)&(s*(b[...,ax]-w)>1e-7)
            v&=_exposed(q,p)
            ii,jj=np.where(v); add(ii,jj,[src[jj],q[ii,jj],dst[ii]],p[4])
    if wall_order>=2:
        # Two ordered room-wall reflections, excluding repeated same plane.
        # Mixed furniture/wall and diffraction paths are not included.
        for i,p in enumerate(walls):
            im1=_image(a,p)
            for j,s in enumerate(walls):
                if i==j: continue
                q2,v2=_intersection(_image(im1,s),b,s)
                q1,v1=_intersection(im1,q2,p)
                valid=v1&v2&_exposed(q1,p)&_exposed(q2,s)
                ii,jj=np.where(valid)
                add(ii,jj,[src[jj],q1[ii,jj],q2[ii,jj],dst[ii]],p[4]*s[4])
    return out[0] if orders is None else out


def coefficients(codes,orders):
    codes=np.asarray(codes,int); n=codes.shape[-1]
    l=np.arange(n); m=np.asarray(orders)
    basis=np.exp(-2j*np.pi*(l[:,None]+.5)*m[None,:]/n)*np.sinc(m/n)/n
    return (REFLECTION_STATES[codes]@basis).T

# -----------------------------------------------------------------------------
# STC phase distribution and harmonic diagnostics
# -----------------------------------------------------------------------------

def export_reference_figures(out, codes, incident):
    from matplotlib.colors import ListedColormap, BoundaryNorm
    base = Path(out); out = base / 'Reference_figures'; out.mkdir(parents=True, exist_ok=True)
    codes = np.asarray(codes, int)
    if codes.shape != (N_ELEMENTS, N_SLOTS) or np.any((codes<0)|(codes>3)):
        raise ValueError('Invalid STC code array')
    cmap=ListedColormap(['#2166ac','#67a9cf','#fdae61','#b2182b']); norm=BoundaryNorm(np.arange(-.5,4.5),4)
    for p in range(N_RIS):
        panel=codes[RIS_IDS==p]
        fig,axes=plt.subplots(2,4,figsize=(19,10),constrained_layout=True)
        for slot,ax in enumerate(axes.flat):
            a=panel[:,slot].reshape(RIS_SIDE,RIS_SIDE).T
            im=ax.imshow(a,cmap=cmap,norm=norm,origin='lower',interpolation='nearest')
            for iz in range(RIS_SIDE):
                for ix in range(RIS_SIDE):
                    v=a[iz,ix]; ax.text(ix,iz,str(v),ha='center',va='center',fontsize=6,color='white' if v in (0,3) else 'black')
            ax.set(title=f'STC slot {slot+1}',xlabel='x element index',ylabel='z element index',xticks=[0,5,10,15],yticks=[0,5,10,15])
            ax.set_xticks(np.arange(-.5,RIS_SIDE,1),minor=True); ax.set_yticks(np.arange(-.5,RIS_SIDE,1),minor=True); ax.grid(which='minor',color='black',alpha=.25,linewidth=.35); ax.tick_params(which='minor',length=0)
        fig.colorbar(im,ax=axes,ticks=[0,1,2,3],label='Phase state index',shrink=.8)
        fig.suptitle(f'Figure 1{chr(97+p)}. RIS{p+1} spatial STC phase-state distribution (joint optimization)')
        fig.savefig(out/f'Figure_1{chr(97+p)}_RIS{p+1}_phase_states.png',dpi=300); plt.close(fig)
        np.savetxt(out/f'RIS{p+1}_STC_states.csv',panel,fmt='%d',delimiter=',',header=','.join(f'slot_{i+1}' for i in range(N_SLOTS)),comments='')
    az=np.linspace(0,360,181); el=np.linspace(-90,90,91); A,E=np.meshgrid(np.deg2rad(az),np.deg2rad(el))
    dirs=np.stack([np.cos(E)*np.cos(A),np.cos(E)*np.sin(A),np.sin(E)],axis=-1); tx=tx_gain_amplitude(dirs); rx=np.ones_like(tx)
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for j,(label,mag) in enumerate([('Tx nominal analytic',tx),('Rx ideal scalar probe',rx)]):
        im=axes[j,0].imshow(20*np.log10(np.maximum(mag,1e-12)),origin='lower',extent=(0,360,-90,90),aspect='auto',cmap='jet',vmin=-40,vmax=GTX_DBI); fig.colorbar(im,ax=axes[j,0],label='Amplitude gain (dB)'); axes[j,0].set_title(label+' magnitude')
        im=axes[j,1].imshow(np.zeros_like(mag),origin='lower',extent=(0,360,-90,90),aspect='auto',cmap='twilight',vmin=-180,vmax=180); fig.colorbar(im,ax=axes[j,1],label='Phase (deg)'); axes[j,1].set_title(label+' phase (assumed zero)')
    for ax in axes.flat: ax.set(xlabel='Azimuth (deg)',ylabel='Elevation (deg)')
    fig.suptitle('Figure 2. Assumed Tx and Rx angular magnitude and phase responses')
    fig.savefig(out/'Figure_2_Tx_Rx_angular_patterns.png',dpi=300); plt.close(fig)
    # First-interaction aperture diagnostic: incident field includes environmental multipath,
    # but repeated inter-panel interactions are not included in this angular diagnostic.
    waves=coefficients(codes,M)*np.asarray(incident)[None,:]*SCALE
    th=np.linspace(-90,90,361); t=np.deg2rad(th); u=np.linspace(-1,1,81); U,V=np.meshgrid(u,u); valid=U*U+V*V<=1; W=np.sqrt(np.maximum(0,1-U*U-V*V)); labels=[f'{m:+d}' if m else 'Carrier' for m in M]
    for p in range(N_RIS):
        sel=RIS_IDS==p; panel=codes[sel]; pos=ELEMENTS[sel]-RIS_CENTERS[p]; cut=[]; disk=[]
        for i,k in enumerate(WAVENUMBERS):
            a=waves[i,sel]; cut.append(np.abs(np.exp(1j*k*np.outer(np.sin(t),pos[:,0]))@a)*np.sqrt(np.maximum(0,np.cos(t))))
            ph=k*(U[valid,None]*pos[None,:,0]+V[valid,None]*pos[None,:,2]); g=np.full(U.shape,np.nan); g[valid]=np.abs(np.exp(1j*ph)@a)*np.sqrt(W[valid]); disk.append(g)
        cut=np.asarray(cut); disk=np.asarray(disk); ref=max(float(np.nanmax(disk)),float(cut.max()),1e-30); cutdb=20*np.log10(np.maximum(cut/ref,1e-12)); diskdb=20*np.log10(np.maximum(disk/ref,1e-12))
        fig=plt.figure(figsize=(16,10),constrained_layout=True); gs=fig.add_gridspec(3,7,height_ratios=[1.45,1,1])
        ax=fig.add_subplot(gs[0,:3]); chosen=np.arange(8)*RIS_SIDE+RIS_SIDE//2; im=ax.imshow(panel[chosen],cmap=cmap,norm=norm,aspect='equal',interpolation='nearest'); ax.set(xticks=range(N_SLOTS),xticklabels=np.arange(1,N_SLOTS+1),yticks=range(len(chosen)),yticklabels=chosen,xlabel='STC time slot',ylabel='Selected element index',title='(a) STC matrix (8 selected elements)'); fig.colorbar(im,ax=ax,ticks=[0,1,2,3],label='State')
        ax=fig.add_subplot(gs[0,3:]);
        for i,label in enumerate(labels): ax.plot(th,cutdb[i],label=label,linewidth=1.5)
        ax.set(xlim=(-90,90),ylim=(-40,1),xlabel='Local angle from panel normal (deg)',ylabel='Relative field (dB)',title='(b) Harmonic angular scattering cuts'); ax.legend(ncol=4,fontsize=8); ax.grid(alpha=.25)
        maps=[]
        for i,label in enumerate(labels):
            ax=fig.add_subplot(gs[1,i]); im=ax.imshow(diskdb[i],origin='lower',extent=(-1,1,-1,1),cmap='jet',vmin=-30,vmax=0); maps.append(ax); ax.set(title=label,xlabel='u',xticks=[-1,0,1],yticks=[-1,0,1]);
            if i==0: ax.set_ylabel('v | (c) harmonic patterns')
            else: ax.set_yticklabels([])
        fig.colorbar(im,ax=maps,location='bottom',shrink=.65,label='Relative field (dB), common panel reference')
        for i,label in enumerate(labels):
            ax=fig.add_subplot(gs[2,i],projection='3d'); rad=np.where(valid,np.clip((diskdb[i]+30)/30,0,1),np.nan); ax.plot_surface(rad*U,rad*W,rad*V,facecolors=plt.get_cmap('jet')(np.nan_to_num(rad)),rstride=3,cstride=3,linewidth=0,shade=False); ax.set(xlim=(-1,1),ylim=(0,1),zlim=(-1,1),title=label); ax.set_axis_off(); ax.set_box_aspect((2,1,2)); ax.view_init(elev=18,azim=-65)
        fig.suptitle(f'Figure 3. RIS{p+1} STC matrix and harmonic aperture patterns (first interaction)'); fig.savefig(out/f'Figure_3_RIS{p+1}_STC_harmonic_patterns.png',dpi=300); plt.close(fig)
        np.savez_compressed(out/f'RIS{p+1}_angular_data.npz',theta_deg=th,cut_db=cutdb,u=u,v=u,pattern_db=diskdb,harmonic_orders=M)
        fig,ax=plt.subplots(figsize=(8,12),constrained_layout=True); im=ax.imshow(panel,cmap=cmap,norm=norm,aspect='auto',interpolation='nearest'); ax.set(xticks=range(N_SLOTS),xticklabels=np.arange(1,N_SLOTS+1),xlabel='STC slot',ylabel='Element index',title=f'RIS{p+1}: full 256-element STC state matrix'); fig.colorbar(im,ax=ax,ticks=[0,1,2,3]); fig.savefig(out/f'RIS{p+1}_full_STC_matrix.png',dpi=300); plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,7),constrained_layout=True); rows=[]
    for j,case in enumerate(('RIS1','RIS2','Both')):
        with open(base/f'{case}_complex_probes.csv',newline='') as fp: data=list(csv.DictReader(fp))
        for i,probe in enumerate(('A','B')):
            selected=sorted((r for r in data if r['stage']=='optimized' and r['probe']==probe),key=lambda r:int(r['harmonic'])); orders=np.array([int(r['harmonic']) for r in selected]); f=np.array([complex(float(r['I_V_m']),float(r['Q_V_m'])) for r in selected]); amp=np.abs(f); phase=np.where(amp>1e-12,np.angle(f,deg=True),np.nan)
            ax=axes[i,j]; ax2=ax.twinx(); ax.bar(orders-.17,amp,width=.30,color='olive',label='Amplitude'); ax2.bar(orders+.17,phase,width=.30,color='mediumslateblue',label='Phase'); ax.set(title=f'{case} | Probe {probe}',xlabel='Harmonic order',ylabel='Field amplitude (V/m)',xticks=orders); ax2.set(ylabel='Phase (deg)',ylim=(-180,180),yticks=[-180,-90,0,90,180]); ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2)); ax.legend(loc='upper left',fontsize=7); ax2.legend(loc='upper right',fontsize=7); rows.extend([[case,probe,int(m),float(a),float(b)] for m,a,b in zip(orders,amp,phase)])
    fig.suptitle('Figure 4. Simulated harmonic field amplitude and phase at probes A and B (total field)'); fig.savefig(out/'Figure_4_Harmonic_amplitude_phase.png',dpi=300); plt.close(fig)
    with open(out/'Figure_4_probe_harmonics.csv','w',newline='') as fp:
        writer=csv.writer(fp); writer.writerow(['case','probe','harmonic_order','amplitude_V_m','phase_deg']); writer.writerows(rows)
    print(f'Reference figures saved to {out.resolve()}')


class Room:
    def __init__(self,wall_order=2):
        self.wall_order=wall_order
        self.inc=np.sqrt(PT_W)*green(TX[None],ELEMENTS,nd=NORMALS,tx=True,wall_order=wall_order)[:,0]
        self.G=green(ELEMENTS,ELEMENTS,ns=NORMALS,nd=NORMALS,wall_order=wall_order,orders=M)*CROSS_PANEL_MASK[None,:,:]
    def channel(self,pts):
        pts=np.asarray(pts,float)
        d=np.sqrt(PT_W)*green(TX[None],pts,tx=True,wall_order=self.wall_order)[:,0]
        h=np.concatenate([green(ELEMENTS,pts[i:i+64],ns=NORMALS,wall_order=self.wall_order,orders=M) for i in range(0,len(pts),64)],axis=1)
        return d,h
    def waves(self,codes,active=(True,True),order=3):
        c=coefficients(codes,np.arange(-6,7))*SCALE
        c[:,~np.repeat(active,N_EACH_RIS)]=0
        term=c[M+6]*self.inc; total=term.copy()
        for _ in range(order-1):
            arriving=np.einsum('mij,mj->mi',self.G,term,optimize=True)
            term=np.stack([np.sum(c[m-M+6]*arriving,axis=0) for m in M]); total+=term
        return total
    def field(self,codes,ch,active=(True,True),order=3):
        d,h=ch
        f=np.einsum('mpi,mi->pm',h,self.waves(codes,active,order),optimize=True)
        f[:,CARRIER]+=d
        return f
    def static(self,codes,ch,active=(True,True),order=3):
        codes=np.asarray(codes,int)
        c=REFLECTION_STATES[codes]*SCALE*np.repeat(active,N_EACH_RIS)
        t=c*self.inc; total=t.copy()
        for _ in range(order-1): t=c*(self.G[CARRIER]@t); total+=t
        d,h=ch; return d+h[CARRIER]@total


def field_db(f): return 20*np.log10(np.maximum(np.abs(f),1e-30))
def field_power_db(f): return 10*np.log10(np.maximum(np.sum(np.abs(f)**2,axis=-1),1e-30))
def field_intensity_db(f): return field_power_db(f)
def project(x): return np.clip(x,0,3-1e-10)
def quantize(x): return np.rint(project(x)).astype(int)


def dspsa(loss,theta,steps,rng,active_mask=None):
    theta=project(np.asarray(theta,float).copy()); A=400.; a=None; gs=[]; hist=[]
    mask=np.ones(theta.shape,bool) if active_mask is None else np.broadcast_to(active_mask,theta.shape)
    best=quantize(theta); best_loss=float(loss(best)); evaluations=1
    for k in range(steps):
        previous=quantize(theta)
        mid=np.floor(project(theta))+.5
        delta=rng.choice([-.5,.5],size=theta.shape)
        plus=np.where(mask,(mid+delta).astype(int),previous)
        minus=np.where(mask,(mid-delta).astype(int),previous)
        lp,lm=float(loss(plus)),float(loss(minus)); evaluations+=2
        for candidate,value in ((plus,lp),(minus,lm)):
            if value<best_loss: best,best_loss=candidate.copy(),value
        g=np.where(mask,(lp-lm)/(2*delta),0.)
        gs.append(float(np.mean(abs(g[mask]))))
        if k==19: a=.01*(1+A)**.501/max(np.mean(gs),1e-12)
        lr=0. if a is None else a/(1+k+A)**.501
        theta=project(theta-lr*g); current=quantize(theta)
        checkpoint=np.nan
        if (k+1)%10==0 or k+1==steps:
            checkpoint=float(loss(current)); evaluations+=1
            if checkpoint<best_loss: best,best_loss=current.copy(),checkpoint
        changed=current!=previous
        changed_elements=int(np.count_nonzero(np.any(changed,axis=1))) if changed.ndim==2 else int(changed.sum())
        hist.append([k+1,lp,lm,gs[-1],checkpoint,best_loss,lr,int(changed.sum()),changed_elements,evaluations])
    return best,np.asarray(hist),a,A


# Paper-inspired two-probe threshold decoder. Training samples must contain a person.
ZONE_BITS=np.array([[0,0],[0,1],[1,0],[1,1]],int)
def zone_id(positions):
    p=np.asarray(positions); return 2*(p[...,1]>=ROOM_Y/2).astype(int)+(p[...,0]>=ROOM_X/2).astype(int)
def localization_thresholds(initial_training_db):
    return np.median(np.asarray(initial_training_db),axis=0)
def localization_loss(measured_db,thresholds,labels,alpha=2.6):
    margin=np.asarray(measured_db)-thresholds
    return float(np.mean(np.sum(np.logaddexp(0,-alpha*(2*ZONE_BITS[np.asarray(labels,int)]-1)*margin),axis=-1)))
def localization_decode(measured_db,thresholds):
    bits=(np.asarray(measured_db)>=thresholds).astype(int)
    return 2*bits[...,0]+bits[...,1]


def zone_balanced_coverage_loss(
    values_db,
    points,
    threshold_db,
    temperature_db=3.0,
    tail_weight=0.5,
    balance_weight=0.1
):
    """
    Four-zone balanced coverage objective.

    Penalizes:
    1. Cells below the required field threshold.
    2. Weak lower-tail coverage in each zone.
    3. Large differences between zone coverage levels.
    """

    values_db = np.asarray(values_db, dtype=float)
    points = np.asarray(points, dtype=float)

    labels = zone_id(points)

    zone_losses = []
    zone_lower_tails = []

    for zone in range(4):

        selected = values_db[labels == zone]

        if selected.size == 0:
            raise ValueError(
                f"No accessible training points in zone {zone}"
            )

        # Average under-threshold penalty
        deficit_loss = np.mean(
            np.logaddexp(
                0.0,
                (threshold_db - selected) / temperature_db
            )
        )

        # 20th-percentile field level
        lower_tail = np.quantile(selected, 0.20)

        tail_loss = np.logaddexp(
            0.0,
            (threshold_db - lower_tail) / temperature_db
        )

        zone_losses.append(deficit_loss)
        zone_lower_tails.append(lower_tail)

    # Equal importance for all four zones
    average_zone_loss = np.mean(zone_losses)

    # Penalize weak lower-tail coverage
    average_tail_loss = np.mean([
        np.logaddexp(
            0.0,
            (threshold_db - q) / temperature_db
        )
        for q in zone_lower_tails
    ])

    # Penalize imbalance between zones
    imbalance_loss = (
        np.std(zone_lower_tails) / temperature_db
    )

    total_loss = (
        average_zone_loss
        + tail_weight * average_tail_loss
        + balance_weight * imbalance_loss
    )

    return float(total_loss)



def grid(spacing, height):

    nx = round(ROOM_X / spacing)
    ny = round(ROOM_Y / spacing)

    x, y = np.meshgrid(
        (np.arange(nx) + 0.5) * ROOM_X / nx,
        (np.arange(ny) + 0.5) * ROOM_Y / ny
    )

    pts = np.c_[
        x.ravel(),
        y.ravel(),
        np.full(x.size, height)
    ]

    mask = np.ones(len(pts), dtype=bool)

    for _, lo, hi, _ in OBSTACLES:

        inside_xy = np.all(
            (pts[:, :2] >= lo[:2]) &
            (pts[:, :2] <= hi[:2]),
            axis=1
        )

        inside_z = (
            (pts[:, 2] >= lo[2]) &
            (pts[:, 2] <= hi[2])
        )

        mask &= ~(inside_xy & inside_z)

    return pts, mask, x.shape, ROOM_X * ROOM_Y / len(pts)



def csvout(path,header,arr): np.savetxt(path,arr,delimiter=',',header=header,comments='')


def mapplot(path,vals,mask,shape,title,vmin,vmax,label):
    fig,ax=plt.subplots(figsize=(8,4.8))
    im=ax.imshow(np.where(mask,vals,np.nan).reshape(shape),origin='lower',extent=(0,ROOM_X,0,ROOM_Y),vmin=vmin,vmax=vmax,cmap='viridis',interpolation='nearest')
    for _,lo,hi,_ in OBSTACLES: ax.add_patch(Rectangle(lo[:2],*(hi-lo)[:2],facecolor='.75',edgecolor='.35'))
    ax.axvline(ROOM_X/2,color='white',ls=':'); ax.axhline(ROOM_Y/2,color='white',ls=':')
    ax.scatter(*TX[:2],marker='*',c='red',label='Tx'); ax.scatter(*RXS[:,:2].T,marker='^',c='white',edgecolor='black',label='Probes A/B')
    ax.scatter(*RIS_CENTERS[:,:2].T,marker='s',c='teal',label='RIS')
    for x,y in [(ROOM_X/4,ROOM_Y/4),(3*ROOM_X/4,ROOM_Y/4),(ROOM_X/4,3*ROOM_Y/4),(3*ROOM_X/4,3*ROOM_Y/4)]:
        ax.text(x,y,f'Zone {int(zone_id([x,y])):02b}',ha='center',bbox=dict(facecolor='white',alpha=.65,edgecolor='none'))
    ax.set(xlabel='x (m)',ylabel='y (m)',title=title); fig.colorbar(im,ax=ax,label=label); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3); fig.tight_layout(); fig.savefig(path,dpi=180); plt.close(fig)


def illumination(room,out):
    direct=np.sqrt(PT_W)*green(TX[None],ELEMENTS,nd=NORMALS,tx=True,wall_order=0)[:,0]
    csvout(out/'RIS_incident_field.csv','panel,x_m,y_m,z_m,direct_real,direct_imag,total_real,total_imag,total_db_re_1Vm',np.column_stack([RIS_IDS+1,ELEMENTS,direct.real,direct.imag,room.inc.real,room.inc.imag,field_db(room.inc)]))
    levels=field_db(room.inc); lo,hi=float(levels.min()),float(levels.max()); stats={}
    for p in range(N_RIS):
        v=levels[RIS_IDS==p]; e=room.inc[RIS_IDS==p]
        fig,ax=plt.subplots(); im=ax.imshow(v.reshape(RIS_SIDE,RIS_SIDE).T,origin='lower',vmin=lo,vmax=hi+1e-9,extent=(-RIS_SIDE*PITCH_M/2,RIS_SIDE*PITCH_M/2,-RIS_SIDE*PITCH_M/2,RIS_SIDE*PITCH_M/2)); fig.colorbar(im,ax=ax,label='dB re 1 V/m'); ax.set(xlabel='Local x (m)',ylabel='Local z (m)',title=f'RIS{p+1} incident field'); fig.savefig(out/f'RIS{p+1}_incident_field.png',dpi=180); plt.close(fig)
        stats[f'RIS{p+1}']={'mean_squared_field_V2_m2':float(np.mean(abs(e)**2)),'min_db':float(v.min()),'max_db':float(v.max()),'peak_to_peak_db':float(np.ptp(v))}
    return stats


def ris_metrics(f,d): return field_db(f[:,CARRIER]-d),field_power_db(f[:,SIDE])
def relative_error(x,ref): return float(np.linalg.norm(x-ref)/max(np.linalg.norm(ref),1e-30))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--iterations',type=int,default=400); ap.add_argument('--spacing',type=float,default=.25); ap.add_argument('--height',type=float,default=1.5); ap.add_argument('--out',default='results_room_coverage'); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--quick',action='store_true',help='Only requested grid; skips neither propagation nor scattering convergence tests')
    ap.add_argument('--figures-only', action='store_true', help='Regenerate reference figures using saved codes, incident field and probe CSVs')
    args=ap.parse_args()
    if args.figures_only:
        out=Path(args.out)
        with np.load(out/'codes.npz') as saved:
            codes=saved['optimized_Both']
        inc=np.genfromtxt(out/'RIS_incident_field.csv',delimiter=',',names=True)
        export_reference_figures(out,codes,inc['total_real']+1j*inc['total_imag'])
        return
    if args.iterations<21 or not .02<=args.spacing<=1 or not 0<args.height<ROOM_Z: ap.error('invalid settings')
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    room=Room(2); summary={'model':'scalar forward surrogate; nominal analytic antenna; no polarization or probe calibration','illumination':illumination(room,out),'cases':{},'localization':'four zones, decoder helpers only; human scattering data required'}
    anchor,ma,_,_=grid(.75,args.height); train=room.channel(anchor[ma]); probe=room.channel(RXS)
    initial=quantize(rng.uniform(0,3,N_ELEMENTS)); start=np.repeat(initial[:,None],N_SLOTS,axis=1); start[:,6:]=(start[:,6:]+1)%4
    # Convergence is measured, not presumed. Compare 1 vs 2 wall reflections and RIS order 1..8.
    room1=Room(1); p1=room1.channel(RXS)
    ref8=room.field(start,probe,order=8); ref1=room1.field(start,p1,order=8)
    conv=[]
    for order in range(1,9): conv.append([order,relative_error(room.field(start,probe,order=order),ref8)])
    csvout(out/'RIS_order_convergence.csv','order,relative_complex_error_vs_order8',conv)
    summary['wall_order_1_vs_2_relative_complex_error']=relative_error(ref1,ref8)
    summary['wall_order_check_limit']='only orders 1 and 2; not proof of convergence beyond order 2'
    summary['RIS_order_check_limit']='initial code, two probes only; not rigorous global convergence'
    del room1,p1
    # Use fixed order 8 consistently in all training/evaluation; order 8 is a reference, not exact solution.
    order=8
    c0,s0=ris_metrics(room.field(start,train,order=order),train[0]); cref=float(np.median(c0)); sref=float(np.median(s0))
    cf,sf=cref-10,sref-3
    summary['thresholds']={'carrier_reference_db':cref,'harmonic_reference_db':sref,'carrier_training_floor_db':cf,'harmonic_training_floor_db':sf,'sensing_weight':1.0}
    cases={'RIS1':(True,False),'RIS2':(False,True),'Both':(True,True)}; finals={}; statics={}; focused={}
    history_header='iteration,loss_plus,loss_minus,mean_abs_gradient,checkpoint_loss,best_loss,learning_rate,changed_states,changed_elements,evaluations'
    
    for name, active in cases.items():

        mask = np.repeat(active, N_EACH_RIS)
        crng = np.random.default_rng(args.seed)

        # Focusing objective
        focus_loss = lambda x: -float(
            np.mean(
                field_db(
                    room.static(x, probe, active, order)
                )
            )
        )

        # Zone-balanced static coverage objective
        def static_loss(x):

            carrier_field = room.static(
                x, train, active, order
            ) - train[0]

            carrier_db = field_db(carrier_field)

            return zone_balanced_coverage_loss(
                carrier_db,
                anchor[ma],
                cf
            )

        # DSPSA static coverage optimization
        f, hf, _, _ = dspsa(
            focus_loss,
            initial,
            args.iterations,
            crng,
            mask
        )

        st, hc, _, _ = dspsa(
            static_loss,
            initial,
            args.iterations,
            crng,
            mask
        )

        seed = np.repeat(
            st[:, None], N_SLOTS, axis=1
        )

        seed[:, 6:] = (seed[:, 6:] + 1) % 4

        # Zone-balanced STC coverage objective
        def stc_loss(x):

            field = room.field(
                x, train, active, order
            )

            carrier_db, harmonic_db = ris_metrics(
                field, train[0]
            )

            carrier_loss = zone_balanced_coverage_loss(
                carrier_db,
                anchor[ma],
                cf
            )

            harmonic_loss = zone_balanced_coverage_loss(
                harmonic_db,
                anchor[ma],
                sf
            )

            sensing_weight = 1.0

            return float(
                carrier_loss +
                sensing_weight * harmonic_loss
            )

        # DSPSA STC optimization
        final, hs, _, _ = dspsa(
            stc_loss,
            seed,
            args.iterations,
            crng,
            mask[:, None]
        )

        finals[name] = final
        statics[name] = st
        focused[name] = f
        for tag,h in [('focusing',hf),('static_coverage',hc),('stc_coverage',hs)]:
            csvout(out/f'{name}_{tag}_history.csv',history_header,h)
            fig,ax=plt.subplots(); ax.plot(h[:,0],h[:,5]); ax.set(xlabel='Iteration',ylabel='Best evaluated loss',title=f'{name}: {tag}'); fig.savefig(out/f'{name}_{tag}_convergence.png',dpi=160); plt.close(fig)
        summary['cases'][name]={'focus_initial_db':field_db(room.static(initial,probe,active,order)).tolist(),'focus_final_db':field_db(room.static(f,probe,active,order)).tolist(),'static_initial_loss':static_loss(initial),'static_final_loss':static_loss(st),'stc_initial_loss':stc_loss(seed),'stc_final_loss':stc_loss(final)}
        rows=[]
        for stage,codes in [('initial',seed),('optimized',final)]:
            field=room.field(codes,probe,active,order)
            for p in range(2):
                for i,m in enumerate(M):
                    e=field[p,i]; rows.append([stage,'AB'[p],int(m),FREQUENCIES[i],e.real,e.imag,abs(e),np.angle(e,deg=True),float(field_db(e))])
        with open(out/f'{name}_complex_probes.csv','w',newline='') as fp:
            w=csv.writer(fp); w.writerow(['stage','probe','harmonic','frequency_hz','I_V_m','Q_V_m','amplitude_V_m','phase_deg','db_re_1Vm']); w.writerows(rows)
    export_reference_figures(out, finals['Both'], room.inc)
    # Evaluate chunked grid channels once per spacing, reuse for all cases.
    spacings=[args.spacing] if args.quick else sorted(set([args.spacing,.25,.10,.05]),reverse=True)
    convergence=[]
    for spacing in spacings:
        pts,mask,shape,area=grid(spacing,args.height); accessible=float(mask.sum()*area)
        maps={n:[[],[]] for n in cases}
        waves={n:room.waves(finals[n],active,order) for n,active in cases.items()}
        for i in range(0,len(pts),64):
            d,h=room.channel(pts[i:i+64])
            for n in cases:
                f=np.einsum('mpi,mi->pm',h,waves[n],optimize=True); f[:,CARRIER]+=d
                c,s=ris_metrics(f,d); maps[n][0].append(c); maps[n][1].append(s)
        data=[pts,mask[:,None].astype(int)]; heads=['x_m','y_m','z_m','accessible']
        for n in cases:
            c,s=map(np.concatenate,maps[n]); data.extend([c[:,None],s[:,None]]); heads.extend([n+'_carrier_db_re_1Vm',n+'_harmonic_db_re_1Vm_squared'])
            for metric,values,reference,drops in [('carrier',c,cref,(10,20)),('harmonic',s,sref,(3,6,10,20))]:
                for drop in drops:
                    covered=float(np.sum(mask&(values>=reference-drop))*area); convergence.append([spacing,n,metric,drop,reference-drop,covered,100*covered/accessible,accessible])
            
            if spacing == args.spacing:

                carrier_threshold = cref - 10.0
                harmonic_threshold = sref - 3.0

                carrier_area = np.sum(
                    mask & (c >= carrier_threshold)
                ) * area

                harmonic_area = np.sum(
                    mask & (s >= harmonic_threshold)
                ) * area

                carrier_coverage = (
                    100.0 * carrier_area / accessible
                )

                harmonic_coverage = (
                    100.0 * harmonic_area / accessible
                )

                mapplot(
                    out / f'{n}_RIS_generated_carrier.png',
                    c, mask, shape,
                    f'{n} | Coverage = {carrier_coverage:.2f}%',
                    cref - 30, cref + 15,
                    'Carrier field (dB re 1 V/m)'
                )

                mapplot(
                    out / f'{n}_harmonic_field.png',
                    s, mask, shape,
                    f'{n} | Coverage = {harmonic_coverage:.2f}%',
                    sref - 30, sref + 15,
                    'Harmonic intensity (dB re (V/m)^2)'
                )

                summary['cases'][n].update({
                    'carrier_coverage_percent': float(carrier_coverage),
                    'carrier_coverage_m2': float(carrier_area),
                    'harmonic_coverage_percent': float(harmonic_coverage),
                    'harmonic_coverage_m2': float(harmonic_area)
                })

        csvout(out/f'room_grid_{spacing:g}m.csv',','.join(heads),np.column_stack(data))
    with open(out/'coverage_grid_convergence.csv','w',newline='') as fp:
        w=csv.writer(fp); w.writerow(['spacing_m','case','metric','drop_db','threshold_db','area_m2','accessible_percent','accessible_area_m2']); w.writerows(convergence)
    np.savez(out/'codes.npz',initial=start,optimized=finals['Both'],static=statics['Both'],focused=focused['Both'],**{f'optimized_{n}':x for n,x in finals.items()})
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
