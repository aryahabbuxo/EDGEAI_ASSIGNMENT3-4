import sys, time, numpy as np
sys.path.insert(0, ".")
from board_link import Board, frame
from team_motion import get_window, test_list

b = Board(sys.argv[1])
print(b.cmd("KERNEL c"))
w = np.asarray(get_window(5, test_list(5)[0][0], test=True), dtype="<i2")
print("window bytes:", w.nbytes)
print(b.cmd("STREAM"))
b.s.write(frame("D", 0, w.tobytes()))
b.s.flush()
t = time.time()
kind, seq, p = b._read_frame()
print(f"got {kind} seq={seq} after {time.time()-t:.2f}s")
print(p[10:].decode(errors="replace") if kind == "P" else p.decode(errors="replace"))