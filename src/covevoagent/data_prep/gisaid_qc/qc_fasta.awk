function flush() {
  if (rec == 0) return
  n++
  if (n == 1 || len < minl) minl = len
  if (len > maxl) maxl = len
  slen += len
  if (len >= 29000) ge29++
  if (len < 20000) lt20++
  if (len > 40000) huge++
  xf = (len > 0) ? xn / len : 0
  if (xf > 0.01) x1++
  if (xf > 0.02) x2++
  if (xf > 0.05) x5++
  if (xf > 0.10) x10++
  totx += xn; totn += nn; totnon += non
  if (dt == "") { nodate++ }
  else {
    nd++
    if (mind == "" || dt < mind) mind = dt
    if (dt > maxd) maxd = dt
    mo[substr(dt,1,7)]++
  }
  for (p in P) P[p] = ""
  delete P
}
BEGIN { FS = "|"; rec = 0; n = 0; minl = 0; maxl = 0; slen = 0 }
/^>/ {
  flush()
  rec = 1; len = 0; xn = 0; nn = 0; non = 0; dt = ""
  line = substr($0, 2)
  nf = split(line, P, "|")
  if (nf != 3) badh++
  else {
    epi = P[2]; dt = P[3]
    if (epi !~ /^EPI_ISL_[0-9]+$/) badepi++
    if (dt !~ /^[0-9]{4}-[0-9]{2}-[0-9]{2}$/) { badstr++; dt = "" }
  }
  print (nf >= 2 ? P[2] : "BAD") >> EPIF
  next
}
{
  len += length($0)
  t = $0
  nn += gsub(/[Nn]/, "", t)
  t = $0
  non += gsub(/[^ACGTNacgtn]/, "", t)
}
END {
  flush()
  printf "records=%d bad_header=%d bad_epi=%d bad_date=%d nodate=%d first_date=%s last_date=%s\n", n, badh+0, badepi+0, badstr+0, nodate+0, mind, maxd
  printf "len_min=%d len_max=%d len_mean=%.1f ge29000=%d lt20000=%d gt40000=%d\n", minl, maxl, (n? slen/n : 0), ge29+0, lt20+0, huge+0
  printf "bases_total=%d N_total=%d nonACGTN_total=%d; Xfrac>1%%=%d >2%%=%d >5%%=%d >10%%=%d\n", slen, totn+0, totnon+0, x1+0, x2+0, x5+0, x10+0
  printf "months="
  for (m in mo) printf "%s:%d ", m, mo[m]
  printf "\n"
}
