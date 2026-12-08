# Estimate IJG JPEG quality from the luma quantisation table
std = [16,11,10,16,24,40,51,61,12,12,14,19,26,58,60,55,14,13,16,24,40,57,69,56,14,17,22,29,51,87,80,62,18,22,37,56,68,109,103,77,24,35,55,64,81,104,113,92,49,64,78,87,103,121,120,101,72,92,95,98,112,100,103,99]
def q(path):
    b = open(path,'rb').read(); i = 2
    while i < len(b):
        assert b[i] == 0xFF; m = b[i+1]; L = int.from_bytes(b[i+2:i+4],'big')
        if m == 0xDB:
            tbl = list(b[i+5:i+5+64])  # zigzag order, table 0 (luma)
            from itertools import product
            zz = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]
            nat = [0]*64
            for k, v in enumerate(tbl): nat[zz[k]] = v
            best = min(range(1,101), key=lambda Q: sum(abs(max(1,min(255,(s*(5000//Q if Q<50 else 200-2*Q)+50)//100)) - t) for s,t in zip(std,nat)))
            return best, nat[:8]
        i += 2 + L
for f in ['nv0.bin','lp0.bin']: print(f, 'est. JPEG quality %d, first row %s' % q(f))
