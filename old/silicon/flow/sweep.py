import subprocess, sys, re
LIB="/tmp/sky130.lib"
def run(top, src, D):
    scr=f"read_verilog {src}; synth -top {top} -flatten; dfflibmap -liberty {LIB}; abc -liberty {LIB} -script +strash;dch;map,-D,{D};topo;stime; stat -liberty {LIB}"
    out=subprocess.run(["yosys","-p",scr],capture_output=True,text=True).stdout
    delay=area=cells=None
    for l in out.splitlines():
        m=re.search(r"Delay =\s*([\d.]+) ps",l)
        if m: delay=float(m.group(1))
        if "Chip area" in l: area=float(l.split()[-1])
        m=re.search(r"Number of cells:\s+(\d+)",l)
        if m: cells=int(m.group(1))
    return delay, area, cells
if __name__=="__main__":
    top,src=sys.argv[1],sys.argv[2]
    for D in [20000,8000,6000,4000,3000,2500]:
        d,a,c=run(top,src,D)
        print(f"{top:12s} D={D:6d}  delay={d:8.1f} ps  area={a:9.1f} um2  cells={c}")
