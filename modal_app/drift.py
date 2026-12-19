"""Drift per clip: mean RGB, blue excess and high-frequency energy at start vs end."""
import sys, subprocess, numpy as np
for f in sys.argv[1:]:
    w,h=map(int,subprocess.run(["ffprobe","-v","error","-select_streams","v","-show_entries","stream=width,height","-of","csv=p=0",f],capture_output=True,text=True).stdout.strip().strip(",").split(",")[:2])
    raw=subprocess.run(["ffmpeg","-v","error","-threads","2","-i",f,"-vf","select='not(mod(n,30))'","-fps_mode","vfr","-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout
    x=np.frombuffer(raw,np.uint8).reshape(-1,h,w,3).astype(np.float32)
    bx=x[...,2].mean((1,2))-x[...,:2].mean((1,2,3)); g=x.mean(-1); hf=np.abs(g[:,1:,1:]-g[:,:-1,1:]).mean((1,2))+np.abs(g[:,1:,1:]-g[:,1:,:-1]).mean((1,2))
    print(f"{f[-45:]:45s} blue", *(f"{v:5.0f}" for v in bx), "| detail", *(f"{v:5.1f}" for v in hf))
