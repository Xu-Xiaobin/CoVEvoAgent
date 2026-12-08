function bk(f) { if (f==0) return "0"; if (f<=0.01) return "<=1%"; if (f<=0.02) return "<=2%"; if (f<=0.05) return "<=5%"; if (f<=0.10) return "<=10%"; return ">10%" }
function flush() {
  if (rec==0) return
  n++
  gf=(len>0)?xn/len:0
  ghist[bk(gf)]++
  sf=(sl>0)?sn/sl:0
  shist[bk(sf)]++
  if (sl<3000) shortS++
  tslen+=sl; tsn+=sn
  if (dt!="") { nd++; if(mind==""||dt<mind)mind=dt; if(dt>maxd)maxd=dt }
}
BEGIN { FS="|"; S0=21563; S1=25384; rec=0 }
/^>/ {
  flush()
  rec=1; len=0; xn=0; sn=0; sl=0; cur=0
  line=substr($0,2); nf=split(line,P,"|")
  dt = (nf==3) ? P[3] : ""
  next
}
{
  L=length($0)
  t=$0; xn+=gsub(/[Nn]/,"",t)
  a=cur; b=cur+L-1
  lo=(a>S0-1)?a:S0-1; hi=(b<S1-1)?b:S1-1
  if (lo<=hi) { s=substr($0, lo-a+1, hi-lo+1); t2=s; sl+=length(s); sn+=gsub(/[Nn]/,"",t2) }
  cur+=L; len+=L
}
END {
  flush()
  printf "records=%d first=%s last=%s\n", n, mind, maxd
  printf "genome_Npct:"; for(k in ghist) printf " %s=%d", k, ghist[k]; printf "\n"
  printf "Sregion_Npct:"; for(k in shist) printf " %s=%d", k, shist[k]; printf "\n"
  printf "Sregion_short(<3000nt)=%d Sregion_Nfrac=%.4f%%\n", shortS+0, (tslen?100*tsn/tslen:0)
}
