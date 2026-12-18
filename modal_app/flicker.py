"""Flicker: mean |frame diff| at chunk boundaries (every 4th frame) vs inside chunks, whole clip."""
import sys,subprocess,numpy as np
for f in sys.argv[1:]:
    raw=subprocess.run(["ffmpeg","-v","error","-threads","2","-i",f,"-vf","scale=320:-2,format=gray","-f","rawvideo","-"],capture_output=True).stdout
    h=int(subprocess.run(["ffprobe","-v","error","-select_streams","v","-show_entries","stream=width,height","-of","csv=p=0"]+[f],capture_output=True,text=True).stdout.split(",")[1]); w=int(subprocess.run(["ffprobe","-v","error","-select_streams","v","-show_entries","stream=width","-of","csv=p=0"]+[f],capture_output=True,text=True).stdout.strip().strip(","))
    hh=round(h*320/w/2)*2; x=np.frombuffer(raw,np.uint8).reshape(-1,hh,320).astype(np.float32)
    d=np.abs(np.diff(x,axis=0)).mean((1,2))[20:]; i=np.arange(20,20+len(d)); b=i%4==0  # frame 4k -> 4k+1 crosses chunks
    print(f"{f.split('/')[-1][-28:]:28s} boundary {d[b].mean():.2f} inside {d[~b].mean():.2f} ratio {d[b].mean()/d[~b].mean():.2f}")
