"""CPU/GPU load that looks like a dashboard + training on the same machine. usage: load.py SECONDS
One MuJoCo renderer, one 4-thread torch process, four physics processes."""
import multiprocessing as mp, sys, time

XML = """<mujoco><worldbody><light pos='0 0 3'/><geom type='plane' size='2 2 .1'/>
""" + "".join(f"<body pos='{i%5*.2} {i//5*.2} {1+i*.05}'><freejoint/><geom type='capsule' size='.05 .08'/></body>" for i in range(20)) + "</worldbody></mujoco>"

def physics(end):
    import mujoco
    m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m)
    while time.time() < end: mujoco.mj_step(m, d, 50)

def render(end, q):
    import mujoco
    m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m); n = 0
    try: r = mujoco.Renderer(m, 480, 640)
    except Exception as e: q.put(f"render unavailable: {e}"); return physics(end)
    while time.time() < end:
        mujoco.mj_step(m, d); r.update_scene(d); r.render(); n += 1
    q.put(f"rendered {n} frames")

def infer(end):
    import torch
    torch.set_num_threads(4)
    net = torch.nn.Sequential(*[l for _ in range(4) for l in (torch.nn.Linear(1024, 1024), torch.nn.Tanh())])
    x = torch.randn(256, 1024)
    with torch.inference_mode():
        while time.time() < end: net(x)

if __name__ == "__main__":
    end = time.time() + float(sys.argv[1]); mp.set_start_method("spawn"); q = mp.Queue()
    ps = [mp.Process(target=physics, args=(end,)) for _ in range(4)] + [mp.Process(target=render, args=(end, q)), mp.Process(target=infer, args=(end,))]
    [p.start() for p in ps]; [p.join() for p in ps]
    print(q.get(timeout=2) if not q.empty() else "done")
