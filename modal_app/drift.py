"""Drift per clip: mean RGB, blue excess and high-frequency energy at start vs end."""
import sys, subprocess, numpy as np
for f in sys.argv[1:]:
    raw=subprocess.run(["ffmpeg","-v","error","-threads","2","-i",f,"-vf","select='not(mod(n,30))'","-fps_mode","vfr","-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout
    x=np.frombuffer(raw,np.uint8).reshape(-1,480,832,3).astype(np.float32)
    bx=x[...,2].mean((1,2))-x[...,:2].mean((1,2,3)); g=x.mean(-1); hf=np.abs(g[:,1:,1:]-g[:,:-1,1:]).mean((1,2))+np.abs(g[:,1:,1:]-g[:,1:,:-1]).mean((1,2))
    print(f"{f[-45:]:45s} blue", *(f"{v:5.0f}" for v in bx), "| detail", *(f"{v:5.1f}" for v in hf))
