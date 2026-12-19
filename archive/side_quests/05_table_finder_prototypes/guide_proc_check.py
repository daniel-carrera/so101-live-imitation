import sys, time, cv2, numpy as np
sys.path.insert(0, '.')
from live_imitation.guide_window import GuideWindow
S = './archive/side_quests/05_table_finder_prototypes/'
if __name__ == '__main__':
    g = GuideWindow('config/layouts/cube_6_3.json', S + 'empty_640.png', headless_out=S + 'guide_live.png'); g.start()
    im = cv2.imread(S + 'cube_only_640.png')
    t = []
    for i in range(200):
        t0 = time.perf_counter(); g.show(im, 2); t.append((time.perf_counter() - t0) * 1e3)
    print('show() ms median %.3f max %.3f' % (np.median(t), max(t)))
    time.sleep(4.0); a = cv2.imread(S + 'guide_live.png'); print('picture', None if a is None else a.shape)
    cv2.imwrite(S + 'guide_live_showing.png', a)
    g.pause(); time.sleep(0.6); b = cv2.imread(S + 'guide_live.png'); print('paused brightness', round(float(a.mean()), 1), '->', round(float(b.mean()), 1))
    cv2.imwrite(S + 'guide_live_paused.png', b)
    g.show(cv2.flip(im, 1), 2); time.sleep(0.8); c = cv2.imread(S + 'guide_live.png'); cv2.imwrite(S + 'guide_live_bad.png', c); print('bad frame picture', c.shape)
    print('keys', g.poll_keys()); g.close(); print('closed')
