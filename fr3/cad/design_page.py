"""Fill fr3/cad/design_page.html with the CAD meshes: python -m fr3.cad.design_page  -> fr3/cad/out/design_page.html"""
import base64, json, sys, tempfile
from pathlib import Path
import numpy as np
from . import racket_holder as R


def mesh(solid):
    from build123d import export_stl
    sys.path.insert(0, str(R.ROOT / "cad"))
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "a.stl"
        export_stl(solid, str(f), tolerance=.12, angular_tolerance=.35)
        raw = f.read_bytes()
    n = int(np.frombuffer(raw[80:84], "<u4")[0])
    tri = np.frombuffer(raw[84:84 + 50 * n], np.uint8).reshape(n, 50)[:, 12:48].copy().view("<f4")
    return base64.b64encode(np.round(tri * 100).astype("<i2").tobytes()).decode()


def tag_png(tag_id=R.TAG_ID, tag=R.TAG):
    import cv2
    px, size = 8, tag * 90 / 70
    n = int(size * px)
    img = np.full((n, n), 30, np.uint8)
    f = lambda p: np.round(p * [px, -px] + n / 2).astype(np.int32)
    img[px:-px, px:-px] = 245
    for o, hs in sorted(R.tag_polys(tag_id, tag, 0.0), key=lambda p: -cv2.contourArea(p[0].astype(np.float32))):
        cv2.fillPoly(img, [f(o)], 20, cv2.LINE_AA)
        for h in hs:
            cv2.fillPoly(img, [f(h)], 245, cv2.LINE_AA)
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()


def main():
    body, lid = R.build_body(), R.build_lid()
    p = dict(V=R.V_DEG, SZ=R.SCREW_Z, SX=R.SCREW_X, SU=R.SUP_Z, LH=R.LID_HALF, RG=R.RIDGE, RR=R.RIDGE_R, RV=R.RELIEF_V,
             AX=R.ARCH_X, AY=R.ARCH_Y, ZB=R.Z_BUTT, YR=R.Y_REST, YF=R.Y_FLOOR, PAD=R.PAD, PX=R.PAD_X, YW=R.Y_WALL,
             CB=R.CAP_BOT, CT=R.CAP_TOP, EAR=R.EAR, WS=R.CL_WASHER, M6=R.CL_LEN, NY=R.NUT_Y[1], NT=R.CL_NUT,
             TR=R.TROUGH, WX=R.WIN_X, W1=R.WIN_Y1, WR=R.WIN_R, WY=R.WELL_Y, TM=R.TILT_MAX)
    m = json.loads((R.OUT / "holder.json").read_text())["mass"]
    t = (Path(__file__).parent / "design_page.html").read_text()
    t = t.replace("__DATA__", json.dumps(dict(p=p, body=mesh(body), lid=mesh(lid))))
    t = t.replace("__TAG__", tag_png()).replace("__TAG2__", tag_png(R.BACK_ID, R.BACK_TAG))
    t = t.replace("__BG__", f"{m['body_g']:.0f}").replace("__CG__", f"{m['lid_g']:.0f}")
    t = t.replace("__SWEEP__", (R.OUT / "sweep.txt").read_text().strip()).replace("__J5__", (R.OUT / "j5.txt").read_text().strip())
    out = R.OUT / "design_page.html"
    out.write_text(t)
    print(out, len(t) // 1024, "KB")


if __name__ == "__main__":
    main()
