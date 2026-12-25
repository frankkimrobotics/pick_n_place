import sys, numpy as np
A, B = np.load(sys.argv[1]), np.load(sys.argv[2])
for k in A.files:
    if k.startswith("opt/"): print(f"{k:22s}", "same" if k in B.files and np.allclose(A[k], B[k]) else f"DIFFERENT {A[k].ravel()[:3]} {B[k].ravel()[:3] if k in B.files else None}")
bi = [list(B["bodies"]).index(x) for x in A["bodies"]]; al = [str(x).replace("_geom_0_visual", "") for x in A["shapes"]]; si = [list(B["shapes"]).index(x) for x in al]
for k in A.files:
    if k.startswith("m/"):
        x, y = A[k], B[k]; y = y[:, bi] if "/body" in k else y[:, si] if "/shape" in k else y; e = np.abs(x - y); e = np.where(np.isfinite(e), e, 0); bad = np.unique(np.where(e > 1e-4)[1])
        print(f"{k:30s} max diff {e.max():.3g}", [al[b] if "/shape" in k else b for b in bad][:12] if len(bad) else "")
q, r = A["jq"], B["jq"]; n = min(len(q), len(r))
for i in range(0, n, max(1, n // 10)): e = np.abs(q[i] - r[i]); print(f"decision {i:3d}: arm max diff {np.degrees(e[:, :6].max()):.2e} deg, plunger {1e3 * e[:, 6].max():.2e} mm, objects xyz {1e3 * max(e[:, 7 + 7 * j:10 + 7 * j].max() for j in range((q.shape[2] - 7) // 7)):.2e} mm")
print("latched same", (A["lat"][:n - 1] == B["lat"][:n - 1]).mean())
